#!/usr/bin/env python3
"""Prepare interior tomography test data from Mayo 3mm CT slices.

For every input CT slice (.npy in HU), this script:
  1. Maps HU -> [-1, 1] using the *same* normalisation as ``dataset/mayo.py``
     (i.e. ``hu / 2000.0 * 2.0 - 1.0`` clipped to ``[-1, 1]``).
  2. Converts the [-1, 1] image to linear attenuation using exactly
     ``diffusion.edm.pix2atten`` (this is the calibration the FORCE
     conditioning loop assumes internally).
  3. Simulates a truncated parallel-beam sinogram with ASTRA -- this is the
     "interior tomography" measurement (clean projections, narrow detector).
  4. Runs OS-SART for a few iterations inside the ROI mask to obtain a quick
     initial reconstruction (``x_init``), used as the FORCE starting image.
  5. Saves an .npz per slice:
        ndct        : (H, W) float32, HU image (ground truth).
        sino_trunc  : (V, det_count_roi) float32, attenuation-domain sinogram
                      (the FORCE conditioning consumes exactly this domain).
        x_init_pix  : (H, W) float32, FORCE-ready ROI SART recon in [-1, 1].
                      Outside the ROI mask the value is -1 (air baseline).
        x_init_hu   : (H, W) float32, HU view of x_init_pix (for plots).
        roi_mask    : (H, W) uint8, circular ROI mask.

Sibling ``geometry.json`` records the projection geometry so test scripts can
rebuild the operator without having to re-pass all flags.

Example:
    python prepare_interior_data.py \
        --input_dir ./data/mayo_npy_3mm \
        --output_dir ./data/interior_3mm \
        --patients L333,L506 \
        --image_size 512 --num_views 720 \
        --det_count 736 --roi_radius_px 128 \
        --sart_iter 5 --sart_subsets 16 \
        --astra_proj_type cuda
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch as th
from tqdm import tqdm

from diffusion.edm import pix2atten, atten2pix
from utils.interior_ct import InteriorRadon2D, make_fov_mask, make_roi_mask


def hu_to_pix(hu: np.ndarray) -> np.ndarray:
    """HU -> [-1, 1] pixel domain (matches `dataset/mayo.py`)."""
    return np.clip(hu.astype(np.float32) / 2000.0 * 2.0 - 1.0, -1.0, 1.0)


def pix_to_hu(pix: np.ndarray) -> np.ndarray:
    """[-1, 1] pixel domain -> HU."""
    return (np.clip(pix.astype(np.float32), -1.0, 1.0) + 1.0) / 2.0 * 2000.0


def os_sart_pix(operator: InteriorRadon2D,
                p: th.Tensor,
                x_pix0: th.Tensor,
                n_iter: int,
                n_subsets: int,
                mask: th.Tensor,
                p_ones: th.Tensor,
                u_ones_per_subset: th.Tensor) -> th.Tensor:
    """OS-SART operating in pixel domain (uses pix2atten/atten2pix internally).

    The update rule is the standard SART update, but applied to attenuation:
        mu <- mu + w * H^T( (p - H(mu)) / p_ones ) / u_ones
    then converted back to pixel domain.  ``mask`` (in pixel domain) gates the
    update so updates only happen inside the ROI.
    """
    eps = th.finfo(x_pix0.dtype).eps
    num_views = operator.num_views
    views_all = th.arange(num_views)

    mu = pix2atten(x_pix0).clone()
    mask_dtype = mu.dtype
    mask_a = mask.to(mask_dtype)

    p_ones = p_ones.clamp_min(eps)
    u_ones_per_subset = u_ones_per_subset.clamp_min(eps)

    for _ in range(n_iter):
        for s in range(n_subsets):
            view_ids = views_all[s::n_subsets]
            p_subset = p[:, :, s::n_subsets].contiguous()
            p_proj = operator.forward(mu, view_ids)
            resid = (p_subset - p_proj) / p_ones[:, :, s::n_subsets]
            back = operator.backward(resid, view_ids) / u_ones_per_subset
            mu = mu + back * mask_a
    return atten2pix(mu)


def main():
    args = parse_args()
    if args.device == "cuda" and not th.cuda.is_available():
        print("  [WARN] CUDA not available -> using CPU + astra 'linear'", file=sys.stderr)
        args.device = "cpu"
        args.astra_proj_type = "linear"
    device = th.device(args.device)
    print(f"[prepare_interior_data] device = {device}, astra = {args.astra_proj_type}")

    os.makedirs(args.output_dir, exist_ok=True)

    # Geometry --------------------------------------------------------------
    det_count_roi = 2 * args.roi_radius_px  # exactly captures rays through ROI
    op = InteriorRadon2D(
        image_size=args.image_size,
        num_views=args.num_views,
        det_count=args.det_count,
        det_count_roi=det_count_roi,
        det_spacing=1.0,
        angle_max=np.pi,
        astra_proj_type=args.astra_proj_type,
        device=device,
    )

    fov_mask = make_fov_mask(args.image_size, args.image_size // 2,
                             device=device).to(th.float32)
    roi_mask = make_roi_mask(args.image_size, args.roi_radius_px,
                             device=device).to(th.float32)

    meta = dict(
        image_size=args.image_size,
        num_views=args.num_views,
        det_count=args.det_count,
        det_count_roi=det_count_roi,
        roi_radius_px=args.roi_radius_px,
        angle_max=float(np.pi),
        det_spacing=1.0,
        astra_proj_type=args.astra_proj_type,
    )
    with open(os.path.join(args.output_dir, "geometry.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  geometry saved -> {os.path.join(args.output_dir, 'geometry.json')}")

    # Pre-compute OS-SART normalisation factors once.
    views_all = th.arange(args.num_views)
    ones_img = th.ones(1, 1, args.image_size, args.image_size,
                       device=device, dtype=th.float32)
    p_ones = op.forward(ones_img, views_all)
    ones_p = th.ones_like(p_ones)
    u_ones_full = op.backward(ones_p, views_all)
    u_ones_per_subset = (u_ones_full / args.sart_subsets)

    # Patient selection -----------------------------------------------------
    patients = [p.strip() for p in args.patients.split(",") if p.strip()]
    print(f"  patients = {patients}")

    file_list = []
    for pat in patients:
        pat_dir = os.path.join(args.input_dir, pat)
        if not os.path.isdir(pat_dir):
            print(f"  [WARN] missing patient dir: {pat_dir}", file=sys.stderr)
            continue
        files = sorted(glob.glob(os.path.join(pat_dir, "*.npy")))
        if args.max_per_patient > 0 and len(files) > args.max_per_patient:
            step = max(1, len(files) // args.max_per_patient)
            files = files[::step][: args.max_per_patient]
        for f in files:
            file_list.append((pat, f))

    if not file_list:
        raise RuntimeError(f"No slices found under {args.input_dir} for {patients}")

    print(f"  total slices = {len(file_list)}")

    # Loop ------------------------------------------------------------------
    for pat, fpath in tqdm(file_list, desc="prepare"):
        out_pat_dir = os.path.join(args.output_dir, pat)
        os.makedirs(out_pat_dir, exist_ok=True)
        out_name = os.path.splitext(os.path.basename(fpath))[0] + ".npz"
        out_path = os.path.join(out_pat_dir, out_name)
        if os.path.exists(out_path) and not args.overwrite:
            continue

        hu = np.load(fpath).astype(np.float32)
        if hu.shape != (args.image_size, args.image_size):
            print(f"  [SKIP] {fpath}: unexpected shape {hu.shape}", file=sys.stderr)
            continue

        x_pix = hu_to_pix(hu)
        x_pix_t = th.from_numpy(x_pix)[None, None].to(device)
        mu_t = pix2atten(x_pix_t) * fov_mask    # restrict to scanner FoV

        # 1. simulate truncated sinogram (clean: no noise)
        with th.no_grad():
            p_trunc = op.forward(mu_t)          # (1,1,V,det_count_roi)

        # 2. ROI-masked OS-SART initial reconstruction in pixel domain
        x_init_pix_t = th.full_like(x_pix_t, -1.0)  # outside ROI = air baseline
        with th.no_grad():
            x_init_pix_t = os_sart_pix(
                op, p_trunc, x_init_pix_t,
                n_iter=args.sart_iter, n_subsets=args.sart_subsets,
                mask=roi_mask, p_ones=p_ones, u_ones_per_subset=u_ones_per_subset,
            )
        x_init_pix = x_init_pix_t.detach().cpu().numpy()[0, 0]
        # Reset outside-ROI to -1 (the FORCE prior fills it during sampling).
        roi_np = roi_mask.cpu().numpy()[0, 0]
        x_init_pix = np.where(roi_np > 0, x_init_pix, -1.0).astype(np.float32)
        x_init_hu = pix_to_hu(x_init_pix)

        np.savez_compressed(
            out_path,
            ndct=hu.astype(np.float32),
            sino_trunc=p_trunc.detach().cpu().numpy()[0, 0].astype(np.float32),
            x_init_pix=x_init_pix,
            x_init_hu=x_init_hu.astype(np.float32),
            roi_mask=roi_np.astype(np.uint8),
        )

    op.clear_cache()
    print("[prepare_interior_data] DONE")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", default="./data/mayo_npy_3mm")
    p.add_argument("--output_dir", default="./data/interior_3mm")
    p.add_argument("--patients", default="L333,L506",
                   help="comma-separated list of patient folders to process")
    p.add_argument("--image_size", type=int, default=512)
    p.add_argument("--num_views", type=int, default=720)
    p.add_argument("--det_count", type=int, default=736)
    p.add_argument("--roi_radius_px", type=int, default=128)
    p.add_argument("--sart_iter", type=int, default=5)
    p.add_argument("--sart_subsets", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--astra_proj_type", default="cuda",
                   choices=["cuda", "linear"])
    p.add_argument("--max_per_patient", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    main()
