#!/usr/bin/env python3
"""
Step 1: DICOM → Interior Tomography Data

Reads Mayo DICOM from E: drive, simulates truncated parallel-beam sinograms,
saves .npz files for training.

Input:
    E:/Mayo_Grand_Challenge_dataset/Patient_Data/Training_Projection_Data/
      {patient}/DICOM-CT-PD_FD/*.dcm

Output:
    E:/Mayo_Grand_Challenge_dataset/processed/interior_data/
      geometry.json
      {patient}/*.npz        (ndct, sino_trunc, roi_mask)

Usage:
    # Process specific patients:
    PYTHONPATH=/root/interior python benchmark/step1_prepare_data.py --patients L067,L096,L506

    # Process all found patients:
    PYTHONPATH=/root/interior python benchmark/step1_prepare_data.py --all

    # Limit slices per patient:
    PYTHONPATH=/root/interior python benchmark/step1_prepare_data.py --patients L067 --max_slices 100
"""
import argparse, glob, json, os, sys
import numpy as np
import torch as th
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.interior_ct import InteriorRadon2D, make_fov_mask, make_roi_mask
from diffusion.edm import pix2atten

# ===========================================================================
# Config
# ===========================================================================
E_DRIVE = "/mnt/e/Mayo_Grand_Challenge_dataset"
DICOM_ROOT = os.path.join(E_DRIVE, "Patient_Data", "Training_Projection_Data")
OUTPUT_DIR = os.path.join(E_DRIVE, "processed", "interior_data")

IMAGE_SIZE = 512
NUM_VIEWS = 720
DET_COUNT = 736
ROI_RADIUS_PX = 128
DET_COUNT_ROI = 2 * ROI_RADIUS_PX   # 256
DET_SPACING = 1.0
ANGLE_MAX = 3.141592653589793

# Which patients to process. None = detect all.
DEFAULT_PATIENTS = ["L067", "L096", "L109", "L286", "L291", "L310", "L333", "L506"]
SLICE_SKIP = 1      # use every Nth slice (1=all, 5=every 5th)
MAX_PER_PATIENT = 0 # 0 = all

# ASTRA backend
ASTRA_PROJ_TYPE = "cuda"  # "cuda" or "linear"


# ===========================================================================
# Helpers
# ===========================================================================
try:
    import pydicom
except ImportError:
    print("[ERROR] pydicom not installed. Run: pip install pydicom")
    sys.exit(1)


def read_dicom(path):
    """Read a DICOM file and return HU image (512, 512). Returns None on error."""
    try:
        ds = pydicom.dcmread(path, force=True)
        slope = float(getattr(ds, "RescaleSlope", 1))
        intercept = float(getattr(ds, "RescaleIntercept", 0))
        hu = ds.pixel_array.astype(np.float32) * slope + intercept
        if hu.shape != (IMAGE_SIZE, IMAGE_SIZE):
            return None
        return hu
    except Exception:
        return None


def hu_to_pix(hu):
    """HU → [-1, 1] pixel domain."""
    return np.clip(hu.astype(np.float32) / 2000.0 * 2.0 - 1.0, -1.0, 1.0)


# ===========================================================================
# Main
# ===========================================================================
def main():
    parser = argparse.ArgumentParser(description="Step 1: DICOM → interior data")
    parser.add_argument("--patients", type=str, default=None,
                        help="Comma-separated patient IDs (default: all found)")
    parser.add_argument("--all", action="store_true",
                        help="Process all patients with DICOM data")
    parser.add_argument("--max_slices", type=int, default=MAX_PER_PATIENT,
                        help="Max slices per patient (0=all)")
    parser.add_argument("--slice_skip", type=int, default=SLICE_SKIP,
                        help="Use every Nth slice")
    parser.add_argument("--dicom_dir", type=str, default=None,
                        help="Direct DICOM root (e.g. /mnt/d/L096). Overrides E-drive default.")
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--astra", type=str, default=ASTRA_PROJ_TYPE,
                        choices=["cuda", "linear"])
    args = parser.parse_args()

    device = th.device("cuda" if th.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("[WARN] CUDA not available, using CPU (slow!)")
        args.astra = "linear"

    print(f"[step1] device={device}, astra={args.astra}")

    # Override DICOM root if --dicom_dir given
    dicom_root = DICOM_ROOT
    if args.dicom_dir:
        dicom_root = args.dicom_dir
        print(f"[step1] DICOM dir: {dicom_root}")

    # ---- Find patients ----
    if args.patients:
        patients = [p.strip() for p in args.patients.split(",") if p.strip()]
    elif args.all:
        patients = DEFAULT_PATIENTS
    elif args.dicom_dir:
        # When --dicom_dir given, detect the single patient
        # Structure: dicom_dir/DICOM-CT-PD_FD/*.dcm (flat) or
        #            dicom_dir/{patient}/DICOM-CT-PD_FD/*.dcm (nested)
        if os.path.isdir(os.path.join(dicom_root, "DICOM-CT-PD_FD")):
            # Flat: use parent dir name as patient ID
            patients = [os.path.basename(dicom_root.rstrip("/"))]
        else:
            patients = [os.path.basename(dicom_root.rstrip("/"))]
    else:
        # Auto-detect patients with DICOM under the standard Mayo tree
        patients = []
        for name in sorted(os.listdir(dicom_root)):
            pat_dir = os.path.join(dicom_root, name)
            if not os.path.isdir(pat_dir): continue
            fd_dir = os.path.join(pat_dir, "DICOM-CT-PD_FD")
            if os.path.isdir(fd_dir) and glob.glob(os.path.join(fd_dir, "*.dcm")):
                patients.append(name)
        if not patients:
            patients = DEFAULT_PATIENTS

    print(f"[step1] Patients: {patients}")

    # ---- Collect DICOM paths ----
    all_dcms = {}  # patient → list of dcm paths
    for pat in patients:
        pat_dir = os.path.join(dicom_root, pat)
        fd_dir = None

        # Try: dicom_root/patient/DICOM-CT-PD_FD/
        if os.path.isdir(os.path.join(pat_dir, "DICOM-CT-PD_FD")):
            fd_dir = os.path.join(pat_dir, "DICOM-CT-PD_FD")
        # Try: dicom_root/DICOM-CT-PD_FD/ (flat, single-patient)
        elif os.path.isdir(os.path.join(dicom_root, "DICOM-CT-PD_FD")):
            fd_dir = os.path.join(dicom_root, "DICOM-CT-PD_FD")
        # Try: dicom_root/patient/ directly
        elif os.path.isdir(pat_dir):
            fd_dir = pat_dir
        else:
            print(f"  [WARN] {pat}: directory not found at {pat_dir}")
            continue

        dcms = sorted(glob.glob(os.path.join(fd_dir, "*.dcm")))
        if not dcms:
            # Try .IMA extension
            dcms = sorted(glob.glob(os.path.join(fd_dir, "*.IMA")))

        if not dcms:
            print(f"  [WARN] {pat}: no DICOM files found")
            continue

        # Apply skip and limit
        dcms = dcms[::args.slice_skip]
        if args.max_slices > 0:
            dcms = dcms[:args.max_slices]

        all_dcms[pat] = dcms
        print(f"  {pat}: {len(dcms)} slices")

    total_slices = sum(len(v) for v in all_dcms.values())
    if total_slices == 0:
        print("[ERROR] No DICOM files found!")
        print(f"  Checked root: {DICOM_ROOT}")
        print("  Run step0_unzip_organize.sh first to extract zip files.")
        sys.exit(1)

    print(f"[step1] Total: {total_slices} slices across {len(all_dcms)} patients")

    # ---- Build operator ----
    op = InteriorRadon2D(
        image_size=IMAGE_SIZE, num_views=NUM_VIEWS,
        det_count=DET_COUNT, det_count_roi=DET_COUNT_ROI,
        det_spacing=DET_SPACING, angle_max=ANGLE_MAX,
        astra_proj_type=args.astra, device=device,
    )

    fov_mask = make_fov_mask(IMAGE_SIZE, IMAGE_SIZE // 2, device=device).to(th.float32)
    roi_mask = make_roi_mask(IMAGE_SIZE, ROI_RADIUS_PX, device=device).to(th.float32)
    roi_np = roi_mask.cpu().numpy()[0, 0].astype(np.uint8)

    # ---- Save geometry ----
    os.makedirs(args.output_dir, exist_ok=True)
    meta = {
        "image_size": IMAGE_SIZE, "num_views": NUM_VIEWS,
        "det_count": DET_COUNT, "det_count_roi": DET_COUNT_ROI,
        "roi_radius_px": ROI_RADIUS_PX, "angle_max": ANGLE_MAX,
        "det_spacing": DET_SPACING, "astra_proj_type": args.astra,
    }
    with open(os.path.join(args.output_dir, "geometry.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # ---- Process each patient ----
    processed = 0
    for pat, dcms in all_dcms.items():
        pat_out = os.path.join(args.output_dir, pat)
        os.makedirs(pat_out, exist_ok=True)

        pbar = tqdm(dcms, desc=f"  {pat}")
        for dcm_path in pbar:
            out_name = os.path.splitext(os.path.basename(dcm_path))[0] + ".npz"
            out_path = os.path.join(pat_out, out_name)
            if os.path.exists(out_path):
                continue

            hu = read_dicom(dcm_path)
            if hu is None:
                continue

            # Forward project through truncated detector
            x_pix = hu_to_pix(hu)
            x_pix_t = th.from_numpy(x_pix)[None, None].to(device)
            mu_t = pix2atten(x_pix_t) * fov_mask

            with th.no_grad():
                p_trunc = op.forward(mu_t)  # (1,1,V,DET_COUNT_ROI)

            sino_trunc = p_trunc.detach().cpu().numpy()[0, 0].astype(np.float32)

            np.savez_compressed(
                out_path,
                ndct=hu.astype(np.float32),
                sino_trunc=sino_trunc,
                roi_mask=roi_np,
            )
            processed += 1

    op.clear_cache()
    print(f"\n[step1] DONE. {processed} slices saved to {args.output_dir}/")
    print(f"  geometry: {args.output_dir}/geometry.json")
    for pat in all_dcms:
        n = len(glob.glob(os.path.join(args.output_dir, pat, "*.npz")))
        print(f"  {pat}: {n} .npz files")


if __name__ == "__main__":
    main()
