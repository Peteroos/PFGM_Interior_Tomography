#!/usr/bin/env python3
"""Simulate interior-tomography measurements from full-dose CT slices.

For every ground-truth slice one ``.npz`` is written with everything
``test_interior_force.py`` needs:

    ndct        (512, 512) float32   ground-truth image, HU
    sino_trunc  (V, 2R)    float32   ROI-truncated parallel-beam sinogram (ASTRA);
                                     used by the per-step data consistency
    roi_mask    (512, 512) uint8     interior ROI disk (radius R)
    x_init_hu   (512, 512) float32   full-FOV OS-SART reconstruction (TIGRE), HU;
                                     the FORCE-Interior warm start
    x_init_pix  (512, 512) float32   the same image in the prior's [-1, 1] domain

The warm start is reconstructed on the whole 512 x 512 grid, not only inside
the ROI: restricting the update to the ROI pushes the attenuation of tissue
outside the ROI into the ROI and biases it. A ``geometry.json`` describing the
acquisition is written next to the patient folders; the inference script reads
the geometry from it.

Input layout (HU values):
    <src>/<patient>/<slice>.npy      raw HU array, or
    <src>/<patient>/<slice>.npz      with an 'ndct' key

Examples
--------
    # paper setting: ROI radius 128 px, I0 = 1e6 photons per detector bin
    python prepare_interior_data.py --src data/mayo_npy --dst data/interior_r128_1e6

    # other radii / noiseless
    python prepare_interior_data.py --src data/mayo_npy --dst data/interior_r096_1e6 --radius 96
    python prepare_interior_data.py --src data/mayo_npy --dst data/interior_r128 --I0 0
"""
import argparse
import glob
import json
import os

import numpy as np
import torch as th

from config import (IMAGE_SIZE, NUM_VIEWS, DET_COUNT, DET_SPACING, ANGLE_MAX,
                    ROI_RADIUS_PX, I0, ASTRA_PROJ_TYPE, MU_WATER, SART_ITER,
                    SART_BLOCK, PRIOR_HU_MIN, PRIOR_HU_MAX)
from utils.imio import save_png
from utils.interior_ct import InteriorRadon2D, make_fov_mask


def hu_to_mu(hu):
    return hu / 1000.0 * MU_WATER + MU_WATER


def mu_to_hu(mu):
    return (mu - MU_WATER) / MU_WATER * 1000.0


def hu_to_pix(hu):
    """HU -> the prior's [-1, 1] domain."""
    return np.clip((hu.astype(np.float32) - PRIOR_HU_MIN) /
                   (PRIOR_HU_MAX - PRIOR_HU_MIN) * 2.0 - 1.0, -1.0, 1.0).astype(np.float32)


def poisson_sino(p, i0, rng):
    """Photon-counting noise on a line-integral sinogram."""
    counts = np.maximum(rng.poisson(np.maximum(i0 * np.exp(-p), 1e-3)), 1.0)
    return (-np.log(counts / i0)).astype(np.float32)


def load_gt(path):
    if path.endswith(".npy"):
        return np.load(path).astype(np.float32)
    return np.load(path)["ndct"].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="dir of <patient>/<slice>.npy|.npz (HU)")
    ap.add_argument("--dst", required=True, help="output dataset dir")
    ap.add_argument("--radius", type=int, default=ROI_RADIUS_PX, help="ROI radius in pixels")
    ap.add_argument("--I0", type=float, default=I0,
                    help="photons per detector bin; 0 = noiseless")
    ap.add_argument("--patients", default="",
                    help="comma-separated patient folders to use (default: all)")
    ap.add_argument("--num_slices", type=int, default=0, help="0 = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no_png", action="store_true", help="skip the ground-truth PNGs")
    ap.add_argument("--view", choices=["roi", "full"], default="roi")
    args = ap.parse_args()

    import tigre
    import tigre.algorithms as algs

    R = args.radius
    det_roi = 2 * R
    dev = th.device(args.device if th.cuda.is_available() else "cpu")
    proj_type = ASTRA_PROJ_TYPE if dev.type == "cuda" else "linear"
    rng = np.random.default_rng(args.seed)
    angles = np.linspace(0.0, ANGLE_MAX, NUM_VIEWS, endpoint=False).astype(np.float32)

    # ASTRA operator: simulates the truncated measurement used for data consistency
    op = InteriorRadon2D(IMAGE_SIZE, NUM_VIEWS, DET_COUNT, det_roi, DET_SPACING,
                         ANGLE_MAX, proj_type, dev)
    fov_mask = make_fov_mask(IMAGE_SIZE, IMAGE_SIZE // 2, device=dev).to(th.float32)

    # TIGRE geometry: full-FOV OS-SART from the truncated (central 2R bins) data
    g = tigre.geometry(mode="parallel", nVoxel=np.array([1, IMAGE_SIZE, IMAGE_SIZE]))
    g.nDetector = np.array([1, det_roi])
    g.dDetector = np.array([1.0, 1.0])
    g.sDetector = g.nDetector * g.dDetector

    yy, xx = np.mgrid[0:IMAGE_SIZE, 0:IMAGE_SIZE]
    c = (IMAGE_SIZE - 1) / 2.0
    roi = (np.sqrt((yy - c) ** 2 + (xx - c) ** 2) <= R).astype(np.uint8)

    os.makedirs(args.dst, exist_ok=True)
    with open(os.path.join(args.dst, "geometry.json"), "w") as f:
        json.dump(dict(image_size=IMAGE_SIZE, num_views=NUM_VIEWS, det_count=DET_COUNT,
                       det_count_roi=det_roi, roi_radius_px=R, angle_max=ANGLE_MAX,
                       det_spacing=DET_SPACING, I0=args.I0,
                       sart_iter=SART_ITER, sart_block=SART_BLOCK), f, indent=2)

    files = sorted(glob.glob(os.path.join(args.src, "*", "*.np[yz]")))
    if args.patients:
        keep = {p.strip() for p in args.patients.split(",")}
        files = [f for f in files if os.path.basename(os.path.dirname(f)) in keep]
    if not files:
        raise SystemExit(f"no slices found under {args.src}/<patient>/*.npy|.npz")
    if args.num_slices > 0:
        files = files[:args.num_slices]
    dose = f"I0={args.I0:.0e}" if args.I0 > 0 else "noiseless"
    print(f"[prepare] {len(files)} slices | radius={R}px (measured bins={det_roi}) | {dose}")

    for i, f in enumerate(files):
        gt = load_gt(f)

        # (1) truncated sinogram for the per-step data consistency
        mu_t = th.from_numpy(hu_to_mu(gt))[None, None].to(dev).float() * fov_mask
        sino = op.forward(mu_t, th.arange(NUM_VIEWS)).cpu().numpy()[0, 0].astype(np.float32)

        # (2) full-FOV OS-SART warm start (30 iterations, 16 ordered subsets)
        mu_vol = np.clip(hu_to_mu(gt), 0.0, None)[None]
        sino_tigre = tigre.Ax(mu_vol, g, angles)
        if args.I0 > 0:
            sino = poisson_sino(sino, args.I0, rng)
            sino_tigre = poisson_sino(sino_tigre, args.I0, rng)
        rec = algs.ossart(sino_tigre, g, angles, SART_ITER,
                          blocksize=SART_BLOCK, verbose=False)[0]
        x_init_hu = np.clip(mu_to_hu(rec), PRIOR_HU_MIN, PRIOR_HU_MAX).astype(np.float32)

        pat = os.path.basename(os.path.dirname(f))
        os.makedirs(os.path.join(args.dst, pat), exist_ok=True)
        out = os.path.join(args.dst, pat, os.path.splitext(os.path.basename(f))[0] + ".npz")
        np.savez(out, ndct=gt, sino_trunc=sino, roi_mask=roi,
                 x_init_hu=x_init_hu, x_init_pix=hu_to_pix(x_init_hu))
        if not args.no_png:
            save_png(out[:-4] + "_gt.png", gt, roi, view=args.view)
        if (i + 1) % 10 == 0 or i == 0:
            print(f"  [{i + 1}/{len(files)}] {pat}/{os.path.basename(out)}", flush=True)

    op.clear_cache()
    print(f"[prepare] done -> {args.dst}")


if __name__ == "__main__":
    main()
