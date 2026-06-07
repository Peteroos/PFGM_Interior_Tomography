#!/usr/bin/env python3
"""Compare FORCE reconstructions initialised with OS-SART vs Truncated FBP.

For every chosen test slice we plot:
    [NDCT (GT)] [Truncated FBP] [FORCE (SART-init)] [FORCE (FBP-init)] [|FORCE(FBP)-GT|]

PSNR(ROI), PSNR(full) and SSIM(ROI) are annotated for the three reconstructions.
"""
import argparse
import glob
import json
import os

import numpy as np
import torch as th
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from skimage.metrics import structural_similarity as ssim

from utils.interior_ct import InteriorRadon2D


def clip_model(hu):
    return np.clip(hu.astype(np.float32), 0.0, 2000.0)


def psnr_roi(pred_hu, gt_hu, mask, hu_range=2000.0):
    gt = clip_model(gt_hu)
    diff = (pred_hu - gt) * mask
    mse = (diff ** 2).sum() / max(1.0, mask.sum())
    if mse <= 0:
        return float("inf")
    return 10.0 * np.log10(hu_range ** 2 / mse)


def psnr_full(pred_hu, gt_hu, hu_range=2000.0):
    gt = clip_model(gt_hu)
    diff = pred_hu - gt
    mse = (diff ** 2).mean()
    if mse <= 0:
        return float("inf")
    return 10.0 * np.log10(hu_range ** 2 / mse)


def ssim_roi(pred_hu, gt_hu, mask):
    pred = np.clip(pred_hu, 0.0, 2000.0) / 2000.0
    gt = clip_model(gt_hu) / 2000.0
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return float("nan")
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return float(ssim(gt[y0:y1, x0:x1], pred[y0:y1, x0:x1], data_range=1.0))


def main():
    args = parse_args()
    device = th.device("cuda" if th.cuda.is_available() else "cpu")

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

    sart_files = sorted(glob.glob(os.path.join(args.sart_dir, "*.npz")))
    fbp_files = sorted(glob.glob(os.path.join(args.fbp_dir, "*.npz")))
    assert len(sart_files) == len(fbp_files), "result counts differ"

    chosen = args.indices if args.indices else list(range(min(args.n, len(sart_files))))
    print(f"  picking slices {chosen} out of {len(sart_files)}")

    panels = []
    for idx in chosen:
        s_path = sart_files[idx]
        f_path = fbp_files[idx]
        assert os.path.basename(s_path) == os.path.basename(f_path), (s_path, f_path)
        s = np.load(s_path)
        f = np.load(f_path)
        gt_hu = s["ndct"]
        roi = s["roi"].astype(np.float32)
        force_sart = s["recon"]
        force_fbp = f["recon"]

        base = os.path.basename(s_path)
        pat = base.split("_")[0]
        orig_name = base[len(pat) + 1:]
        prep = np.load(os.path.join(args.interior_dir, pat, orig_name))
        sino_trunc = prep["sino_trunc"]

        sino_t = th.from_numpy(sino_trunc)[None, None].to(device).to(th.float32)
        with th.no_grad():
            fbp_mu = op.fbp(sino_t).detach().cpu().numpy()[0, 0]
        fbp_hu = (fbp_mu - 0.0192) / 0.0192 * 1000.0 + 1024.0
        fbp_hu = np.clip(fbp_hu, -1000.0, 3000.0).astype(np.float32)

        m = dict(
            gt=gt_hu, fbp=fbp_hu,
            force_sart=force_sart, force_fbp=force_fbp,
            roi=roi,
            psnr_roi=dict(
                fbp=psnr_roi(np.clip(fbp_hu, 0, 2000), gt_hu, roi),
                force_sart=psnr_roi(force_sart, gt_hu, roi),
                force_fbp=psnr_roi(force_fbp, gt_hu, roi),
            ),
            psnr_full=dict(
                fbp=psnr_full(np.clip(fbp_hu, 0, 2000), gt_hu),
                force_sart=psnr_full(force_sart, gt_hu),
                force_fbp=psnr_full(force_fbp, gt_hu),
            ),
            ssim=dict(
                fbp=ssim_roi(np.clip(fbp_hu, 0, 2000), gt_hu, roi),
                force_sart=ssim_roi(force_sart, gt_hu, roi),
                force_fbp=ssim_roi(force_fbp, gt_hu, roi),
            ),
            label=f"{pat} / #{idx}",
        )
        panels.append(m)
        print(f"  [{idx}] {m['label']}: "
              f"FBP ROI={m['psnr_roi']['fbp']:.1f}dB | "
              f"FORCE(SART) ROI={m['psnr_roi']['force_sart']:.1f}dB | "
              f"FORCE(FBP) ROI={m['psnr_roi']['force_fbp']:.1f}dB")

    op.clear_cache()

    n_rows = len(panels)
    n_cols = 5
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.0 * n_cols, 4.0 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    col_titles = [
        "NDCT (ground truth)",
        "Truncated FBP",
        args.sart_label,
        args.fbp_label,
        f"|{args.fbp_label.split(chr(10))[0].strip()} - GT|",
    ]
    W = (-160, 240)
    EW = 200.0

    for r, m in enumerate(panels):
        gt_clip = clip_model(m["gt"])
        err = np.abs(m["force_fbp"] - gt_clip) * m["roi"]

        roi_cx = roi_cy = geom["image_size"] / 2.0
        roi_r = geom["roi_radius_px"]

        imgs = [gt_clip, m["fbp"], m["force_sart"], m["force_fbp"], err]
        keys = [None, "fbp", "force_sart", "force_fbp", None]

        for c in range(n_cols):
            ax = axes[r, c]
            if c == n_cols - 1:
                ax.imshow(imgs[c], cmap="hot", vmin=0, vmax=EW)
            else:
                ax.imshow(imgs[c], cmap="gray", vmin=W[0], vmax=W[1])
            ax.axis("off")

            if r == 0:
                ax.set_title(col_titles[c], fontsize=14)

            if keys[c] is not None:
                k = keys[c]
                txt = (f"PSNR(ROI)={m['psnr_roi'][k]:.2f}dB\n"
                       f"PSNR(full)={m['psnr_full'][k]:.2f}dB\n"
                       f"SSIM(ROI)={m['ssim'][k]:.3f}")
                ax.text(8, 30, txt, color="yellow", fontsize=9.5,
                        va="top", ha="left",
                        bbox=dict(facecolor="black", alpha=0.55, pad=2, lw=0))

            edge = "red" if c == n_cols - 1 else "yellow"
            ax.add_patch(Circle((roi_cx, roi_cy), roi_r, fill=False,
                                edgecolor=edge, lw=1.2, ls="--"))

            if c == 0:
                ax.text(-12, geom["image_size"] / 2.0, m["label"], rotation=90,
                        va="center", ha="right", fontsize=12)

    def _stats(field, sub):
        vals = np.array([p[field][sub] for p in panels])
        vals = vals[np.isfinite(vals)]
        return vals.mean(), vals.std()

    summary_lines = [
        "Average over the panels above (mean +/- std):",
        ("  PSNR(ROI)  | FBP {:.2f}+-{:.2f} dB | FORCE(SART-init) {:.2f}+-{:.2f} dB | FORCE(FBP-init) {:.2f}+-{:.2f} dB"
         .format(*_stats("psnr_roi", "fbp"),
                 *_stats("psnr_roi", "force_sart"),
                 *_stats("psnr_roi", "force_fbp"))),
        ("  PSNR(full) | FBP {:.2f}+-{:.2f} dB | FORCE(SART-init) {:.2f}+-{:.2f} dB | FORCE(FBP-init) {:.2f}+-{:.2f} dB"
         .format(*_stats("psnr_full", "fbp"),
                 *_stats("psnr_full", "force_sart"),
                 *_stats("psnr_full", "force_fbp"))),
        ("  SSIM(ROI)  | FBP {:.3f}+-{:.3f} | FORCE(SART-init) {:.3f}+-{:.3f} | FORCE(FBP-init) {:.3f}+-{:.3f}"
         .format(*_stats("ssim", "fbp"),
                 *_stats("ssim", "force_sart"),
                 *_stats("ssim", "force_fbp"))),
    ]

    fig.suptitle(
        f"{args.title}\n"
        f"Geometry: parallel-beam, {geom['num_views']} views, "
        f"truncated detector {geom['det_count_roi']} bins, "
        f"ROI radius {geom['roi_radius_px']} px. "
        f"Anatomy window [{W[0]}, {W[1]}] HU, error window [0, {int(EW)}] HU.\n"
        + "\n".join(summary_lines),
        fontsize=12, y=0.998,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
    plt.close()
    print(f"\nFigure saved -> {args.out}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--interior_dir", default="./data/interior_3mm")
    p.add_argument("--sart_dir", default="./results/interior_force")
    p.add_argument("--fbp_dir", default="./results/interior_force_fbpinit")
    p.add_argument("--out", default="./results/interior_force_fbpinit/init_comparison.png")
    p.add_argument("--indices", type=int, nargs="*", default=None)
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--dpi", type=int, default=130)
    p.add_argument("--sart_label", default="FORCE  init: OS-SART")
    p.add_argument("--fbp_label", default="FORCE  init: Truncated FBP")
    p.add_argument("--title", default="FORCE Interior Tomography -- Effect of Initialisation (OS-SART vs Truncated FBP)")
    return p.parse_args()


if __name__ == "__main__":
    main()
