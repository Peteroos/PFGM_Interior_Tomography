#!/usr/bin/env python3
"""
Step 1 — Prepare interior tomography data from Mayo DICOM.

Pipeline:
  1. Read DICOM (.IMA / .dcm) from L067 → save as .npy (HU, float32).
  2. For each .npy slice, simulate a truncated parallel-beam sinogram:
       HU → [-1, 1] pixel domain → linear attenuation → forward projection
       (central `det_count_roi` bins only → interior tomography).
  3. Save per-slice .npz:
       ndct        : (H, W) float32 HU — ground truth
       sino_trunc  : (V, det_count_roi) float32 — truncated sinogram
       roi_mask    : (H, W) uint8 — circular ROI mask

  4. Save geometry.json so downstream scripts can reconstruct the operator.

Usage:
    python prepare_data.py
"""
import glob
import json
import os
import sys

import numpy as np
import torch as th
from tqdm import tqdm

# Add parent to path so we can import from the root interior package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.interior_ct import InteriorRadon2D, make_fov_mask, make_roi_mask
from diffusion.edm import pix2atten, atten2pix
from benchmark.config import (
    DICOM_INPUT_DIR,
    NPY_OUTPUT_DIR,
    INTERIOR_DATA_DIR,
    PATIENT,
    MAX_SLICES,
    IMAGE_SIZE,
    NUM_VIEWS,
    DET_COUNT,
    DET_COUNT_ROI,
    DET_SPACING,
    ANGLE_MAX,
    ROI_RADIUS_PX,
    ASTRA_PROJ_TYPE,
    PYTHON_BIN,
)


# ---------------------------------------------------------------------------
# DICOM → .npy conversion (reuses logic from convert_dicom_to_npy.py)
# ---------------------------------------------------------------------------
def dicom_to_hu(ds) -> np.ndarray:
    slope = float(getattr(ds, "RescaleSlope", 1))
    intercept = float(getattr(ds, "RescaleIntercept", 0))
    return ds.pixel_array.astype(np.float32) * slope + intercept


def convert_dicoms(input_dir: str, output_dir: str) -> list[str]:
    """Convert all DICOM files under `input_dir` to .npy (HU, 512x512).

    Returns a sorted list of output .npy paths.
    """
    import pydicom

    ima_files = sorted(
        glob.glob(os.path.join(input_dir, "**", "*.IMA"), recursive=True)
    )
    if not ima_files:
        ima_files = sorted(
            glob.glob(os.path.join(input_dir, "**", "*.dcm"), recursive=True)
        )
    if not ima_files:
        # Try finding any file without extension (Mayo DICOM often has no ext).
        all_files = sorted(glob.glob(os.path.join(input_dir, "**", "*"), recursive=True))
        ima_files = [f for f in all_files
                     if os.path.isfile(f) and not f.endswith((".txt", ".csv", ".json", ".xml", ".pdf"))]
        # Quick filter: DICOM files have "DICM" at offset 128 in the preamble.
        def _is_dicom(path: str) -> bool:
            if path.endswith((".IMA", ".dcm", ".DCM")):
                return True
            try:
                with open(path, "rb") as fh:
                    fh.seek(128)
                    return fh.read(4) == b"DICM"
            except Exception:
                return False

        ima_files = [f for f in ima_files if _is_dicom(f)]

    if not ima_files:
        raise RuntimeError(
            f"No DICOM files found under {input_dir}\n"
            "Please check DICOM_INPUT_DIR in config.py"
        )

    print(f"[prepare_data] Found {len(ima_files)} DICOM files")

    os.makedirs(output_dir, exist_ok=True)

    npy_paths = []
    for fpath in tqdm(ima_files, desc="DICOM→npy"):
        try:
            ds = pydicom.dcmread(fpath, force=True)
            hu = dicom_to_hu(ds)
        except Exception as e:
            print(f"  [WARN] skip {os.path.basename(fpath)}: {e}")
            continue

        if hu.shape != (IMAGE_SIZE, IMAGE_SIZE):
            # Try to resize if not 512x512 (e.g. some Mayo sets are 512×512+)
            if hu.shape[0] == IMAGE_SIZE and hu.shape[1] == IMAGE_SIZE:
                pass
            else:
                print(f"  [WARN] skip {os.path.basename(fpath)}: shape={hu.shape}")
                continue

        out_name = os.path.splitext(os.path.basename(fpath))[0] + ".npy"
        out_path = os.path.join(output_dir, out_name)
        np.save(out_path, hu.astype(np.float32))
        npy_paths.append(out_path)

    print(f"[prepare_data] Saved {len(npy_paths)} .npy files → {output_dir}")
    return sorted(npy_paths)


# ---------------------------------------------------------------------------
# Simulate interior tomography from .npy files
# ---------------------------------------------------------------------------
def hu_to_pix(hu: np.ndarray) -> np.ndarray:
    """HU → [-1, 1] pixel domain (matches dataset/mayo.py convention)."""
    return np.clip(hu.astype(np.float32) / 2000.0 * 2.0 - 1.0, -1.0, 1.0)


def simulate_interior(npy_paths: list[str], output_dir: str, device: th.device):
    """For each .npy slice, simulate truncated sinogram and save .npz."""
    op = InteriorRadon2D(
        image_size=IMAGE_SIZE,
        num_views=NUM_VIEWS,
        det_count=DET_COUNT,
        det_count_roi=DET_COUNT_ROI,
        det_spacing=DET_SPACING,
        angle_max=ANGLE_MAX,
        astra_proj_type=ASTRA_PROJ_TYPE,
        device=device,
    )

    fov_mask = make_fov_mask(IMAGE_SIZE, IMAGE_SIZE // 2, device=device).to(th.float32)
    roi_mask = make_roi_mask(IMAGE_SIZE, ROI_RADIUS_PX, device=device).to(th.float32)

    meta = {
        "image_size": IMAGE_SIZE,
        "num_views": NUM_VIEWS,
        "det_count": DET_COUNT,
        "det_count_roi": DET_COUNT_ROI,
        "roi_radius_px": ROI_RADIUS_PX,
        "angle_max": ANGLE_MAX,
        "det_spacing": DET_SPACING,
        "astra_proj_type": ASTRA_PROJ_TYPE,
    }
    with open(os.path.join(output_dir, "geometry.json"), "w") as f:
        json.dump(meta, f, indent=2)

    patient_dir = os.path.join(output_dir, PATIENT)
    os.makedirs(patient_dir, exist_ok=True)

    if MAX_SLICES > 0:
        npy_paths = npy_paths[:MAX_SLICES]

    for fpath in tqdm(npy_paths, desc="sim interior"):
        out_name = os.path.splitext(os.path.basename(fpath))[0] + ".npz"
        out_path = os.path.join(patient_dir, out_name)
        if os.path.exists(out_path):
            continue

        hu = np.load(fpath).astype(np.float32)
        x_pix = hu_to_pix(hu)
        x_pix_t = th.from_numpy(x_pix)[None, None].to(device)
        mu_t = pix2atten(x_pix_t) * fov_mask  # restrict to scanner FoV

        # Simulate truncated sinogram (clean, no noise).
        with th.no_grad():
            p_trunc = op.forward(mu_t)

        roi_np = roi_mask.cpu().numpy()[0, 0]

        np.savez_compressed(
            out_path,
            ndct=hu.astype(np.float32),
            sino_trunc=p_trunc.detach().cpu().numpy()[0, 0].astype(np.float32),
            roi_mask=roi_np.astype(np.uint8),
        )

    op.clear_cache()
    print(f"[prepare_data] Saved {len(npy_paths)} .npz files → {patient_dir}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    device = th.device("cuda" if th.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("[prepare_data] WARN: CUDA not available, ASTRA projector may be slow")
        # Override to 'linear' for CPU
        import benchmark.config as cfg
        cfg.ASTRA_PROJ_TYPE = "linear"

    print(f"[prepare_data] device={device}, DICOM dir={DICOM_INPUT_DIR}")

    # Step A: DICOM → .npy
    npy_paths = convert_dicoms(DICOM_INPUT_DIR, NPY_OUTPUT_DIR)

    # Step B: simulate interior tomography
    simulate_interior(npy_paths, INTERIOR_DATA_DIR, device)

    print("[prepare_data] DONE")


if __name__ == "__main__":
    main()
