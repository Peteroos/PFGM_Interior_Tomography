#!/usr/bin/env python3
"""Preliminary baseline comparison for interior tomography on AAPM-Mayo (3 mm).

Baselines compared:
    1. NDCT             -- ground-truth full-dose image
    2. Truncated FBP    -- analytical recon from the truncated sinogram
    3. BM3D             -- BM3D denoising of the truncated FBP
    4. FORCE (ours)     -- FBP-init + strong-DC + no-TV configuration

Metrics (computed on N = 20 slices, L333 + L506):
    * PSNR(ROI), PSNR(full)   -- HU clipped to [0, 2000] (the prior's training range)
    * SSIM(ROI)               -- bbox around ROI, grayscale, data_range=1
    * FID(method, NDCT)       -- InceptionV3 features, 8-bit PNG with [-160, 240] HU window

Outputs (`results/baseline_comparison/`):
    * `metrics.csv`            -- per-slice PSNR/SSIM
    * `summary.md`             -- aggregate mean +- std, FID
    * `comparison.png`         -- 4 columns × N_rows, no text overlay
    * `png_<method>/*.png`     -- 8-bit PNG dumps used for FID
"""
import argparse
import glob
import json
import os
import shutil
import tempfile
from typing import Dict, List, Tuple

import bm3d
import matplotlib.pyplot as plt
import numpy as np
import torch as th
from PIL import Image
from matplotlib.patches import Circle
from pytorch_fid.fid_score import calculate_fid_given_paths
from skimage.metrics import structural_similarity as ssim

from utils.interior_ct import InteriorRadon2D


# ---- helpers --------------------------------------------------------------

HU_RANGE = 2000.0
MODEL_LO, MODEL_HI = 0.0, 2000.0
WINDOW = (-160.0, 240.0)


def clip_model(hu):
    return np.clip(hu.astype(np.float32), MODEL_LO, MODEL_HI)


def psnr_roi(pred_hu, gt_hu, mask):
    gt = clip_model(gt_hu)
    diff = (pred_hu - gt) * mask
    mse = (diff ** 2).sum() / max(1.0, mask.sum())
    if mse <= 0:
        return float("inf")
    return 10.0 * np.log10(HU_RANGE ** 2 / mse)


def psnr_full(pred_hu, gt_hu):
    gt = clip_model(gt_hu)
    diff = pred_hu - gt
    mse = (diff ** 2).mean()
    if mse <= 0:
        return float("inf")
    return 10.0 * np.log10(HU_RANGE ** 2 / mse)


def ssim_roi(pred_hu, gt_hu, mask):
    pred = np.clip(pred_hu, MODEL_LO, MODEL_HI) / HU_RANGE
    gt = clip_model(gt_hu) / HU_RANGE
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return float("nan")
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return float(ssim(gt[y0:y1, x0:x1], pred[y0:y1, x0:x1], data_range=1.0))


def hu_to_png_byte(hu: np.ndarray, lo: float = WINDOW[0], hi: float = WINDOW[1]) -> np.ndarray:
    """HU -> [0, 255] uint8 in the clinical window [lo, hi]."""
    x = (hu.astype(np.float32) - lo) / (hi - lo)
    x = np.clip(x, 0.0, 1.0)
    return (x * 255.0 + 0.5).astype(np.uint8)


def save_png(arr_uint8: np.ndarray, path: str) -> None:
    Image.fromarray(arr_uint8, mode="L").save(path)


def fbp_recon(op: InteriorRadon2D, sino_trunc_np: np.ndarray,
              device: th.device) -> np.ndarray:
    sino_t = th.from_numpy(sino_trunc_np)[None, None].to(device).to(th.float32)
    with th.no_grad():
        fbp_mu = op.fbp(sino_t).detach().cpu().numpy()[0, 0]
    fbp_hu = (fbp_mu - 0.0192) / 0.0192 * 1000.0 + 1024.0
    return fbp_hu.astype(np.float32)


def bm3d_denoise(hu_img: np.ndarray, sigma_hu: float = 60.0) -> np.ndarray:
    """BM3D in HU domain (mapped to [0, 1] over the model HU range)."""
    x = clip_model(hu_img) / HU_RANGE                 # [0, 1]
    sigma = sigma_hu / HU_RANGE
    den = bm3d.bm3d(x, sigma_psd=sigma,
                    stage_arg=bm3d.BM3DStages.ALL_STAGES)
    den_hu = (np.clip(den, 0.0, 1.0) * HU_RANGE).astype(np.float32)
    return den_hu


# ---- main -----------------------------------------------------------------


def main():
    args = parse_args()
    device = th.device("cuda" if th.cuda.is_available() else "cpu")
    print(f"[baseline] device = {device}")

    geom = json.load(open(os.path.join(args.interior_dir, "geometry.json")))
    op = InteriorRadon2D(
        image_size=geom["image_size"],
        num_views=geom["num_views"],
        det_count=geom["det_count"],
        det_count_roi=geom["det_count_roi"],
        det_spacing=geom["det_spacing"],
        angle_max=geom["angle_max"],
        astra_proj_type=geom["astra_proj_type"],
        device=device,
    )

    force_files = sorted(glob.glob(os.path.join(args.force_dir, "*.npz")))
    if not force_files:
        raise RuntimeError(f"No FORCE recons under {args.force_dir}")

    os.makedirs(args.out_dir, exist_ok=True)
    png_dirs = {m: os.path.join(args.out_dir, f"png_{m}") for m in
                ["ndct", "fbp", "bm3d", "force"]}
    for d in png_dirs.values():
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)

    per_slice: Dict[str, Dict[str, List[float]]] = {
        m: dict(psnr_roi=[], psnr_full=[], ssim=[]) for m in ["fbp", "bm3d", "force"]
    }

    print(f"[baseline] processing {len(force_files)} slices...")

    figure_panels: List[dict] = []
    chosen_idx = set(args.indices) if args.indices else set(
        range(min(args.n_figure, len(force_files))))

    for idx, force_path in enumerate(force_files):
        force = np.load(force_path)
        ndct_hu = force["ndct"].astype(np.float32)
        roi = force["roi"].astype(np.float32)
        recon_force = force["recon"].astype(np.float32)

        base = os.path.basename(force_path)
        pat = base.split("_")[0]
        orig_name = base[len(pat) + 1:]
        prep = np.load(os.path.join(args.interior_dir, pat, orig_name))
        sino_trunc = prep["sino_trunc"]

        recon_fbp = fbp_recon(op, sino_trunc, device)
        recon_bm3d = bm3d_denoise(recon_fbp, sigma_hu=args.bm3d_sigma)

        recons = dict(fbp=recon_fbp, bm3d=recon_bm3d, force=recon_force)

        for m, hu in recons.items():
            per_slice[m]["psnr_roi"].append(psnr_roi(np.clip(hu, MODEL_LO, MODEL_HI),
                                                     ndct_hu, roi))
            per_slice[m]["psnr_full"].append(psnr_full(np.clip(hu, MODEL_LO, MODEL_HI),
                                                       ndct_hu))
            per_slice[m]["ssim"].append(ssim_roi(np.clip(hu, MODEL_LO, MODEL_HI),
                                                 ndct_hu, roi))

        save_png(hu_to_png_byte(ndct_hu),  os.path.join(png_dirs["ndct"],  f"{idx:03d}.png"))
        save_png(hu_to_png_byte(recon_fbp), os.path.join(png_dirs["fbp"],   f"{idx:03d}.png"))
        save_png(hu_to_png_byte(recon_bm3d), os.path.join(png_dirs["bm3d"], f"{idx:03d}.png"))
        save_png(hu_to_png_byte(recon_force), os.path.join(png_dirs["force"], f"{idx:03d}.png"))

        if idx in chosen_idx:
            figure_panels.append(dict(
                idx=idx,
                label=f"{pat} / #{idx}",
                ndct=ndct_hu, fbp=recon_fbp, bm3d=recon_bm3d, force=recon_force,
                roi=roi,
            ))

        print(f"  [{idx + 1:2d}/{len(force_files)}] {pat} | "
              f"PSNR(ROI) FBP={per_slice['fbp']['psnr_roi'][-1]:.2f} "
              f"BM3D={per_slice['bm3d']['psnr_roi'][-1]:.2f} "
              f"FORCE={per_slice['force']['psnr_roi'][-1]:.2f} dB")

    op.clear_cache()

    # ---- FID ----------------------------------------------------------------
    print("\n[baseline] computing FID (vs NDCT)...")
    fid_vals: Dict[str, float] = {}
    for m in ["fbp", "bm3d", "force"]:
        try:
            fid = calculate_fid_given_paths(
                [png_dirs["ndct"], png_dirs[m]],
                batch_size=min(20, len(force_files)),
                device=device,
                dims=2048,
                num_workers=0,
            )
            fid_vals[m] = float(fid)
            print(f"  FID({m}, NDCT) = {fid:.3f}")
        except Exception as e:
            fid_vals[m] = float("nan")
            print(f"  FID({m}, NDCT) failed: {e}")

    # ---- CSV ----------------------------------------------------------------
    csv_path = os.path.join(args.out_dir, "metrics.csv")
    with open(csv_path, "w") as f:
        f.write("slice_idx,patient,method,psnr_roi,psnr_full,ssim_roi\n")
        for idx, force_path in enumerate(force_files):
            base = os.path.basename(force_path)
            pat = base.split("_")[0]
            for m in ["fbp", "bm3d", "force"]:
                f.write(f"{idx},{pat},{m},"
                        f"{per_slice[m]['psnr_roi'][idx]:.4f},"
                        f"{per_slice[m]['psnr_full'][idx]:.4f},"
                        f"{per_slice[m]['ssim'][idx]:.6f}\n")
    print(f"  per-slice CSV -> {csv_path}")

    # ---- summary table -----------------------------------------------------
    def _stats(arr: List[float]) -> Tuple[float, float]:
        a = np.array(arr, dtype=np.float64)
        a = a[np.isfinite(a)]
        return float(a.mean()), float(a.std())

    methods = [("ndct", "NDCT (ground truth)"),
               ("fbp",  "Truncated FBP"),
               ("bm3d", "BM3D (sigma=%.0f HU)" % args.bm3d_sigma),
               ("force", "FORCE (ours)")]

    rows = []
    for key, name in methods:
        if key == "ndct":
            rows.append((name, float("inf"), 0.0, float("inf"), 0.0, 1.0, 0.0, 0.0))
            continue
        p_roi_m, p_roi_s = _stats(per_slice[key]["psnr_roi"])
        p_full_m, p_full_s = _stats(per_slice[key]["psnr_full"])
        s_m, s_s = _stats(per_slice[key]["ssim"])
        rows.append((name, p_roi_m, p_roi_s, p_full_m, p_full_s, s_m, s_s,
                     fid_vals.get(key, float("nan"))))

    md_path = os.path.join(args.out_dir, "summary.md")
    with open(md_path, "w") as f:
        f.write("# Interior Tomography Baseline Comparison\n\n")
        f.write(f"- Dataset: AAPM-Mayo (3 mm), patients {args.patients}, "
                f"N = {len(force_files)} slices\n")
        f.write(f"- Geometry: {geom['num_views']} views, "
                f"truncated detector {geom['det_count_roi']} bins, "
                f"ROI radius {geom['roi_radius_px']} px\n")
        f.write(f"- BM3D sigma = {args.bm3d_sigma} HU\n")
        f.write(f"- FORCE config: FBP-init, strong-DC (iter=3, group=16), no TV, "
                f"t_start=0.3, 50 steps Heun\n")
        f.write(f"- PSNR/SSIM evaluation domain: HU clipped to "
                f"[{int(MODEL_LO)}, {int(MODEL_HI)}] (prior's training range)\n")
        f.write(f"- FID computed on 8-bit PNGs windowed at [{int(WINDOW[0])}, "
                f"{int(WINDOW[1])}] HU via InceptionV3 features (2048 dim)\n\n")

        f.write("## Aggregate metrics (mean +/- std)\n\n")
        f.write("| Method | PSNR(ROI) [dB] | PSNR(full) [dB] | SSIM(ROI) | FID vs NDCT |\n")
        f.write("|---|---|---|---|---|\n")
        for name, pr_m, pr_s, pf_m, pf_s, s_m, s_s, fid in rows:
            if name.startswith("NDCT"):
                f.write(f"| {name} | -- | -- | 1.000 | 0.00 |\n")
            else:
                f.write(f"| {name} | "
                        f"{pr_m:.2f} +/- {pr_s:.2f} | "
                        f"{pf_m:.2f} +/- {pf_s:.2f} | "
                        f"{s_m:.3f} +/- {s_s:.3f} | "
                        f"{fid:.2f} |\n")
        f.write("\n*Lower FID is better.*\n")
    print(f"  summary markdown -> {md_path}")

    # ---- figure (no text overlay) ------------------------------------------
    n_rows = len(figure_panels)
    if n_rows == 0:
        print("[baseline] no figure panels chosen; skipping figure.")
        return

    n_cols = 4
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3.6 * n_cols, 3.6 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    col_titles = ["NDCT", "Truncated FBP", "BM3D",
                  f"FORCE (ours)"]
    roi_cx = roi_cy = geom["image_size"] / 2.0
    roi_r = geom["roi_radius_px"]

    for r, p in enumerate(figure_panels):
        imgs = [p["ndct"], p["fbp"], p["bm3d"], p["force"]]

        for c in range(n_cols):
            ax = axes[r, c]
            ax.imshow(imgs[c], cmap="gray",
                      vmin=WINDOW[0], vmax=WINDOW[1])
            ax.axis("off")
            if r == 0:
                ax.set_title(col_titles[c], fontsize=14)
            if c == 0:
                ax.text(-12, geom["image_size"] / 2.0, p["label"],
                        rotation=90, va="center", ha="right", fontsize=11)
            ax.add_patch(Circle((roi_cx, roi_cy), roi_r,
                                fill=False, edgecolor="yellow",
                                lw=1.0, ls="--"))

    plt.tight_layout()
    fig_path = os.path.join(args.out_dir, "comparison.png")
    plt.savefig(fig_path, dpi=args.dpi, bbox_inches="tight")
    plt.close()
    print(f"  figure -> {fig_path}")

    # also drop a copy of the aggregate stats next to the figure as plain CSV
    agg_csv = os.path.join(args.out_dir, "metrics_summary.csv")
    with open(agg_csv, "w") as f:
        f.write("method,psnr_roi_mean,psnr_roi_std,psnr_full_mean,psnr_full_std,"
                "ssim_roi_mean,ssim_roi_std,fid_vs_ndct\n")
        for name, pr_m, pr_s, pf_m, pf_s, s_m, s_s, fid in rows:
            if name.startswith("NDCT"):
                f.write(f"{name},inf,0,inf,0,1.0,0,0.0\n")
            else:
                f.write(f"{name},{pr_m:.4f},{pr_s:.4f},"
                        f"{pf_m:.4f},{pf_s:.4f},"
                        f"{s_m:.6f},{s_s:.6f},{fid:.4f}\n")
    print(f"  aggregate CSV -> {agg_csv}")

    print("\n[baseline] DONE")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--interior_dir", default="./data/interior_3mm")
    p.add_argument("--force_dir", default="./results/interior_force_strongdc")
    p.add_argument("--out_dir", default="./results/baseline_comparison")
    p.add_argument("--patients", default="L333,L506")
    p.add_argument("--bm3d_sigma", type=float, default=60.0,
                   help="BM3D PSD sigma in HU units (default 60).")
    p.add_argument("--n_figure", type=int, default=6,
                   help="Number of slices to show in the figure.")
    p.add_argument("--indices", type=int, nargs="*", default=None)
    p.add_argument("--dpi", type=int, default=130)
    return p.parse_args()


if __name__ == "__main__":
    main()
