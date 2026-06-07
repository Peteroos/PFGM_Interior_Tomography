#!/usr/bin/env python3
"""
Unified comparison: iterative methods + FORCE on interior tomography.

Combines:
  - Iterative results from benchmark_iterative_v1/
  - FORCE results from interior_force_strongdc/ (baseline comparison config)

Outputs a 5-column figure and unified metrics CSV/summary.

Usage:
    PYTHONPATH=/root/interior python benchmark/make_unified_comparison.py
"""
import glob
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark.config import IMAGE_SIZE, ROI_RADIUS_PX

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ITER_RESULTS_DIR = "/root/interior/results/benchmark_iterative_v1"
FORCE_RESULTS_DIR = "/root/interior/results/interior_force_strongdc"
OUT_DIR = "/root/interior/results/unified_comparison"

# Display window (same as baseline_comparison: clinical abdomen window).
WINDOW_LO, WINDOW_HI = -160.0, 240.0

# HU clipping for metrics (same as FORCE pipeline).
MODEL_LO, MODEL_HI = 0.0, 2000.0

# Figure settings.
N_FIGURE_SLICES = 8
FIGURE_DPI = 150

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def clip_model(hu):
    return np.clip(hu.astype(np.float32), MODEL_LO, MODEL_HI)


def compute_psnr(pred_hu, gt_hu, mask=None, hu_range=2000.0):
    gt = clip_model(gt_hu)
    diff = pred_hu - gt
    if mask is not None:
        diff = diff * mask
        denom = max(1.0, mask.sum())
    else:
        denom = float(diff.size)
    mse = (diff ** 2).sum() / denom
    if mse <= 0:
        return float("inf")
    return 10.0 * np.log10(hu_range ** 2 / mse)


def compute_ssim(pred_hu, gt_hu, mask=None):
    from skimage.metrics import structural_similarity as ssim
    pred = np.clip(pred_hu, MODEL_LO, MODEL_HI) / 2000.0
    gt = clip_model(gt_hu) / 2000.0
    if mask is not None:
        ys, xs = np.where(mask > 0)
        if ys.size == 0:
            return float("nan")
        y0, y1 = ys.min(), ys.max() + 1
        x0, x1 = xs.min(), xs.max() + 1
        return float(ssim(gt[y0:y1, x0:x1], pred[y0:y1, x0:x1], data_range=1.0))
    return float(ssim(gt, pred, data_range=1.0))


def _stats(arr):
    a = np.array(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(a.mean()), float(a.std())


# =========================================================================
# Main
# =========================================================================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # ---- Load iterative results --------------------------------------------
    iter_files = sorted(glob.glob(os.path.join(ITER_RESULTS_DIR, "*_bench.npz")))
    print(f"[unified] {len(iter_files)} iterative result files")

    # ---- Load FORCE results ------------------------------------------------
    force_files = sorted(glob.glob(os.path.join(FORCE_RESULTS_DIR, "*.npz")))
    print(f"[unified] {len(force_files)} FORCE result files")

    # ---- Match by slice name ----------------------------------------------
    # Build lookup: basename → iterative result path
    iter_lookup = {}
    for f in iter_files:
        base = os.path.basename(f).replace("_bench.npz", "")
        iter_lookup[base] = f

    # Build lookup: basename → FORCE result path
    force_lookup = {}
    for f in force_files:
        base = os.path.basename(f).replace(".npz", "")
        force_lookup[base] = f

    # Find common slices
    common = sorted(set(iter_lookup.keys()) & set(force_lookup.keys()))
    print(f"[unified] {len(common)} common slices")

    if not common:
        # Try matching by shorter keys
        print("[unified] trying fuzzy match...")
        # All files share the same structure — just use all files from iter
        # and match by index
        iter_bases = sorted([os.path.basename(f).replace("_bench.npz", "")
                             for f in iter_files])
        force_bases = sorted([os.path.basename(f).replace(".npz", "")
                              for f in force_files])
        # Assume same ordering
        common = [ib for ib in iter_bases if ib in force_bases]
        if not common:
            # Fall back: use all iterative files, skip FORCE for unmatched
            common = iter_bases
            print(f"[unified] WARN: no common slices, using iterative only")

    # ---- Compute metrics for all methods ----------------------------------
    methods = ["os_sart", "os_sart_tv", "bm3d", "force"]
    method_labels = {
        "os_sart": "OS-SART",
        "os_sart_tv": "OS-SART + TV",
        "bm3d": "BM3D (OS-SART)",
        "force": "FORCE (diffusion)",
    }
    metrics = {m: {"psnr_roi": [], "psnr_full": [], "ssim_roi": []} for m in methods}

    figure_panels = []

    for idx, base in enumerate(common):
        # --- Load iterative result ---
        iter_path = iter_lookup.get(base)
        if iter_path and os.path.exists(iter_path):
            iter_data = np.load(iter_path)
            ndct = iter_data["ndct"].astype(np.float32)
            roi = iter_data["roi"].astype(np.float32)
            os_sart_hu = iter_data["os_sart"]
            os_sart_tv_hu = iter_data["os_sart_tv"]
            bm3d_hu = iter_data["bm3d"]
        else:
            print(f"  [WARN] missing iterative result for {base}")
            continue

        # --- Load FORCE result ---
        force_path = force_lookup.get(base)
        if force_path and os.path.exists(force_path):
            force_data = np.load(force_path)
            force_hu = force_data["recon"].astype(np.float32)
            # Use ndct/roi from FORCE file if available (should be same)
            if "ndct" in force_data.files:
                ndct = force_data["ndct"].astype(np.float32)
            if "roi" in force_data.files:
                roi = force_data["roi"].astype(np.float32)
        else:
            force_hu = np.zeros_like(ndct, dtype=np.float32)

        recons = {
            "os_sart": os_sart_hu,
            "os_sart_tv": os_sart_tv_hu,
            "bm3d": bm3d_hu,
            "force": force_hu,
        }

        for m, hu in recons.items():
            metrics[m]["psnr_roi"].append(compute_psnr(hu, ndct, roi))
            metrics[m]["psnr_full"].append(compute_psnr(hu, ndct))
            metrics[m]["ssim_roi"].append(compute_ssim(hu, ndct, roi))

        if (idx + 1) % max(1, len(common) // 10) == 0 or idx < 3:
            ps = {m: metrics[m]["psnr_roi"][-1] for m in methods}
            print(f"  [{idx+1:3d}/{len(common)}] {base[:45]} | "
                  f"SART={ps['os_sart']:.1f} TV={ps['os_sart_tv']:.1f} "
                  f"BM3D={ps['bm3d']:.1f} FORCE={ps['force']:.1f} dB")

        figure_panels.append({
            "label": base[:30],
            "ndct": ndct, "roi": roi,
            "os_sart": os_sart_hu,
            "os_sart_tv": os_sart_tv_hu,
            "bm3d": bm3d_hu,
            "force": force_hu,
        })

    # ---- Print aggregate ---------------------------------------------------
    print(f"\n{'='*85}")
    print(f"  Unified Aggregate Metrics (N={len(common)} slices)")
    print(f"{'='*85}")
    print(f"{'Method':<22s} {'PSNR(ROI)':>16s} {'PSNR(full)':>16s} {'SSIM(ROI)':>12s}")
    print("-" * 68)
    for m in methods:
        pr_m, pr_s = _stats(metrics[m]["psnr_roi"])
        pf_m, pf_s = _stats(metrics[m]["psnr_full"])
        sr_m, sr_s = _stats(metrics[m]["ssim_roi"])
        print(f"{method_labels[m]:<22s} {pr_m:6.2f} ± {pr_s:5.2f} dB  "
              f"{pf_m:6.2f} ± {pf_s:5.2f} dB  "
              f"{sr_m:5.3f} ± {sr_s:5.3f}")

    # ---- Save metrics CSV --------------------------------------------------
    agg_csv = os.path.join(OUT_DIR, "metrics_summary.csv")
    with open(agg_csv, "w") as f:
        f.write("method,psnr_roi_mean,psnr_roi_std,psnr_full_mean,psnr_full_std,"
                "ssim_roi_mean,ssim_roi_std\n")
        for m in methods:
            pr_m, pr_s = _stats(metrics[m]["psnr_roi"])
            pf_m, pf_s = _stats(metrics[m]["psnr_full"])
            sr_m, sr_s = _stats(metrics[m]["ssim_roi"])
            f.write(f"{method_labels[m]},{pr_m:.4f},{pr_s:.4f},"
                    f"{pf_m:.4f},{pf_s:.4f},{sr_m:.6f},{sr_s:.6f}\n")

    per_csv = os.path.join(OUT_DIR, "metrics.csv")
    with open(per_csv, "w") as f:
        f.write("slice_idx,method,psnr_roi,psnr_full,ssim_roi\n")
        for idx in range(len(common)):
            for m in methods:
                f.write(f"{idx},{method_labels[m]},"
                        f"{metrics[m]['psnr_roi'][idx]:.4f},"
                        f"{metrics[m]['psnr_full'][idx]:.4f},"
                        f"{metrics[m]['ssim_roi'][idx]:.6f}\n")
    print(f"\n  CSVs → {OUT_DIR}/")

    # ---- Summary markdown --------------------------------------------------
    md_path = os.path.join(OUT_DIR, "summary.md")
    with open(md_path, "w") as f:
        f.write("# Interior Tomography — Unified Benchmark\n\n")
        f.write(f"- Slices: {len(common)} (L333/L506 Mayo 3mm)\n")
        f.write(f"- Display window: [{int(WINDOW_LO)}, {int(WINDOW_HI)}] HU "
                f"(clinical abdomen)\n")
        f.write(f"- PSNR/SSIM: HU clipped to [{int(MODEL_LO)}, {int(MODEL_HI)}]\n\n")
        f.write(f"- **OS-SART**: 30 iterations, 16 subsets, zero-init\n")
        f.write(f"- **OS-SART+TV**: λ=0.003, 20 CP iters every 5 SART iters\n")
        f.write(f"- **BM3D (OS-SART)**: σ=60 HU on OS-SART output\n")
        f.write(f"- **FORCE**: PFGM++ diffusion prior, FBP-init, strong-DC "
                f"(iter=3, group=16), no TV, t_start=0.3, 50 steps Heun\n\n")
        f.write("## Aggregate Metrics\n\n")
        f.write("| Method | PSNR(ROI) [dB] | PSNR(full) [dB] | SSIM(ROI) |\n")
        f.write("|---|---|---|---|\n")
        f.write("| NDCT (ground truth) | — | — | 1.000 |\n")
        for m in methods:
            pr_m, pr_s = _stats(metrics[m]["psnr_roi"])
            pf_m, pf_s = _stats(metrics[m]["psnr_full"])
            sr_m, sr_s = _stats(metrics[m]["ssim_roi"])
            f.write(f"| {method_labels[m]} | "
                    f"{pr_m:.2f} ± {pr_s:.2f} | "
                    f"{pf_m:.2f} ± {pf_s:.2f} | "
                    f"{sr_m:.3f} ± {sr_s:.3f} |\n")

    # ---- Figure ------------------------------------------------------------
    n_rows = min(N_FIGURE_SLICES, len(figure_panels))
    step = max(1, len(figure_panels) // n_rows)
    panels = figure_panels[::step][:n_rows]
    n_rows = len(panels)

    n_cols = 5  # NDCT, OS-SART, OS-SART+TV, BM3D, FORCE
    col_titles = ["NDCT (GT)", "OS-SART", "OS-SART + TV", "BM3D (OS-SART)", "FORCE"]
    keys = ["ndct", "os_sart", "os_sart_tv", "bm3d", "force"]

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3.2 * n_cols, 3.2 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    roi_cx = roi_cy = IMAGE_SIZE / 2.0
    roi_r = ROI_RADIUS_PX

    for r, panel in enumerate(panels):
        for c in range(n_cols):
            ax = axes[r, c]
            img = panel[keys[c]]
            ax.imshow(img, cmap="gray", vmin=WINDOW_LO, vmax=WINDOW_HI)
            ax.axis("off")
            if r == 0:
                ax.set_title(col_titles[c], fontsize=11, fontweight="bold")
            if c == 0:
                ax.text(-10, IMAGE_SIZE / 2.0, panel["label"],
                        rotation=90, va="center", ha="right", fontsize=7)
            ax.add_patch(Circle((roi_cx, roi_cy), roi_r,
                                fill=False, edgecolor="yellow",
                                lw=1.0, ls="--"))

    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "comparison.png")
    plt.savefig(fig_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()
    print(f"  figure → {fig_path}")

    # ---- Also generate a wider-window figure for comparison ---------------
    # Some methods clip to [0, 2000], making air regions appear gray.
    # A wider window shows full dynamic range.
    wide_lo, wide_hi = -200.0, 600.0
    fig2, axes2 = plt.subplots(n_rows, n_cols,
                               figsize=(3.2 * n_cols, 3.2 * n_rows))
    if n_rows == 1:
        axes2 = axes2[None, :]

    for r, panel in enumerate(panels):
        for c in range(n_cols):
            ax = axes2[r, c]
            img = panel[keys[c]]
            ax.imshow(img, cmap="gray", vmin=wide_lo, vmax=wide_hi)
            ax.axis("off")
            if r == 0:
                ax.set_title(col_titles[c], fontsize=11, fontweight="bold")
            if c == 0:
                ax.text(-10, IMAGE_SIZE / 2.0, panel["label"],
                        rotation=90, va="center", ha="right", fontsize=7)
            ax.add_patch(Circle((roi_cx, roi_cy), roi_r,
                                fill=False, edgecolor="yellow",
                                lw=1.0, ls="--"))

    plt.tight_layout()
    fig_path2 = os.path.join(OUT_DIR, "comparison_wide.png")
    plt.savefig(fig_path2, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()
    print(f"  figure (wide) → {fig_path2}")

    print(f"\n[unified] DONE ✓")
    print(f"  → {OUT_DIR}/comparison.png      (window [{int(WINDOW_LO)},{int(WINDOW_HI)}] HU)")
    print(f"  → {OUT_DIR}/comparison_wide.png (window [{int(wide_lo)},{int(wide_hi)}] HU)")
    print(f"  → {OUT_DIR}/summary.md")
    print(f"  → {OUT_DIR}/metrics_summary.csv")


if __name__ == "__main__":
    main()
