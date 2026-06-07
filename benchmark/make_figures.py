#!/usr/bin/env python3
"""
Generate comparison figures and summary table for the interior tomography benchmark.

Reads the per-slice .npz files produced by `run_benchmark.py` and creates:
  1. `comparison.png` — grid figure: rows = slices, cols = methods
  2. `summary.md`    — markdown table with aggregate metrics

Usage:
    python make_figures.py

If you only want the summary (no figure):
    python make_figures.py --no-figure
"""
import argparse
import glob
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark.config import (
    RESULTS_DIR, IMAGE_SIZE, ROI_RADIUS_PX, DISPLAY_WINDOW, FIGURE_DPI,
)


def main():
    args = parse_args()

    npz_files = sorted(glob.glob(os.path.join(RESULTS_DIR, "*_benchmark.npz")))
    if not npz_files:
        raise RuntimeError(
            f"No *_benchmark.npz files found in {RESULTS_DIR}. "
            "Run `run_benchmark.py` first."
        )

    # Limit slices for figure
    if args.n_figure > 0:
        step = max(1, len(npz_files) // args.n_figure)
        figure_files = npz_files[::step][:args.n_figure]
    else:
        figure_files = npz_files

    # ---- Read metrics CSV (produced by run_benchmark.py) ------------------
    per_csv = os.path.join(RESULTS_DIR, "metrics.csv")
    if os.path.exists(per_csv):
        metrics_data = {}
        with open(per_csv) as f:
            header = f.readline().strip().split(",")
            for line in f:
                parts = line.strip().split(",")
                idx = int(parts[0])
                method = parts[1]
                psnr_r = float(parts[2])
                psnr_f = float(parts[3])
                ssim_r = float(parts[4])
                if method not in metrics_data:
                    metrics_data[method] = {"psnr_roi": [], "psnr_full": [], "ssim_roi": []}
                metrics_data[method]["psnr_roi"].append(psnr_r)
                metrics_data[method]["psnr_full"].append(psnr_f)
                metrics_data[method]["ssim_roi"].append(ssim_r)

        # Write summary.md
        md_path = os.path.join(RESULTS_DIR, "summary.md")
        with open(md_path, "w") as f:
            f.write("# Interior Tomography Benchmark Summary\n\n")
            f.write(f"- Slices evaluated: {len(npz_files)}\n")
            f.write(f"- ROI radius: {ROI_RADIUS_PX} px\n")
            f.write(f"- PSNR/SSIM evaluation domain: HU clipped to [0, 2000]\n")
            f.write(f"- Display window: [{int(DISPLAY_WINDOW[0])}, {int(DISPLAY_WINDOW[1])}] HU\n\n")

            f.write("## Aggregate Metrics (mean ± std)\n\n")
            f.write("| Method | PSNR(ROI) [dB] | PSNR(full) [dB] | SSIM(ROI) |\n")
            f.write("|---|---|---|---|\n")
            for method in ["OS-SART", "OS-SART + TV", "OS-SART + U-Net"]:
                if method in metrics_data:
                    d = metrics_data[method]
                    pr = np.array(d["psnr_roi"]); pr = pr[np.isfinite(pr)]
                    pf = np.array(d["psnr_full"]); pf = pf[np.isfinite(pf)]
                    sr = np.array(d["ssim_roi"]); sr = sr[np.isfinite(sr)]
                    f.write(f"| {method} | "
                            f"{pr.mean():.2f} ± {pr.std():.2f} | "
                            f"{pf.mean():.2f} ± {pf.std():.2f} | "
                            f"{sr.mean():.3f} ± {sr.std():.3f} |\n")
            f.write("\n")
        print(f"[make_figures] summary → {md_path}")

    # ---- Figure ------------------------------------------------------------
    if args.no_figure:
        print("[make_figures] skipping figure generation (--no-figure)")
        return

    n_rows = len(figure_files)
    n_cols = 4  # NDCT, OS-SART, OS-SART+TV, OS-SART+U-Net
    col_titles = ["NDCT (GT)", "OS-SART", "OS-SART + TV", "BM3D (OS-SART)"]
    keys = ["ndct", "os_sart", "os_sart_tv", "bm3d"]

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3.6 * n_cols, 3.6 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    roi_cx = roi_cy = IMAGE_SIZE / 2.0
    roi_r = ROI_RADIUS_PX

    for r, fpath in enumerate(figure_files):
        data = np.load(fpath)
        base = os.path.basename(fpath).replace("_benchmark.npz", "")

        for c in range(n_cols):
            ax = axes[r, c]
            key = keys[c]
            if key in data.files:
                img = data[key]
            elif key == "ndct":
                # ndct might not be in the file but in the original .npz
                img = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
            else:
                img = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)

            ax.imshow(img, cmap="gray", vmin=DISPLAY_WINDOW[0], vmax=DISPLAY_WINDOW[1])
            ax.axis("off")

            if r == 0:
                ax.set_title(col_titles[c], fontsize=13, fontweight="bold")

            if c == 0:
                ax.text(-14, IMAGE_SIZE / 2.0, base[:25],
                        rotation=90, va="center", ha="right", fontsize=9)

            # Draw ROI circle
            ax.add_patch(Circle((roi_cx, roi_cy), roi_r,
                                fill=False, edgecolor="yellow",
                                lw=1.0, ls="--"))

    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "comparison.png")
    plt.savefig(fig_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()
    print(f"[make_figures] comparison figure → {fig_path}")

    print("[make_figures] DONE")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--no-figure", action="store_true", help="Skip figure generation.")
    p.add_argument("--n-figure", type=int, default=8,
                   help="Number of slices shown in the figure (0=all).")
    return p.parse_args()


if __name__ == "__main__":
    main()
