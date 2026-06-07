#!/usr/bin/env python3
"""
Interior Tomography Benchmark

Compares: OS-SART, OS-SART+TV, BM3D(OS-SART), FBPConvNet(truncated FBP).

Usage:
    PYTHONPATH=/root/interior python benchmark/run_benchmark.py \
        --npz_dir /path/to/processed/interior_data \
        --model /path/to/fbpconvnet_best.pth \
        --out_dir /path/to/results
"""
import argparse, glob, json, os, sys, time
import numpy as np
import torch as th
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.interior_ct import InteriorRadon2D, make_roi_mask
from diffusion.edm import pix2atten
from benchmark.config import (
    IMAGE_SIZE, NUM_VIEWS, DET_COUNT, DET_COUNT_ROI,
    ROI_RADIUS_PX, ASTRA_PROJ_TYPE,
    SART_ITER, SART_SUBSETS,
    TV_APPLY_EVERY, TV_LAMBDA, TV_INNER_ITER,
    MODEL_HU_LO, MODEL_HU_HI, DISPLAY_WINDOW, FIGURE_DPI,
)
from benchmark.methods.os_sart import reconstruct_os_sart
from benchmark.methods.os_sart_tv import reconstruct_os_sart_tv
from benchmark.methods.bm3d_denoise import reconstruct_bm3d
from benchmark.methods.fbpconvnet import FBPConvNet

# =====================================================================
# Helpers
# =====================================================================
def clip_model(hu): return np.clip(hu.astype(np.float32), MODEL_HU_LO, MODEL_HU_HI)

def psnr_roi(pred, gt, mask, r=2000.0):
    d = (pred - clip_model(gt)) * mask
    mse = (d**2).sum() / max(1.0, mask.sum())
    return float("inf") if mse<=0 else 10*np.log10(r**2/mse)

def ssim_roi(pred, gt, mask):
    from skimage.metrics import structural_similarity as ssim
    p = np.clip(pred, MODEL_HU_LO, MODEL_HU_HI) / 2000.0
    g = clip_model(gt) / 2000.0
    ys,xs = np.where(mask>0)
    if ys.size==0: return float("nan")
    y0,y1,x0,x1 = ys.min(),ys.max()+1,xs.min(),xs.max()+1
    return float(ssim(g[y0:y1,x0:x1], p[y0:y1,x0:x1], data_range=1.0))

def hu_to_pix(hu): return np.clip(hu/2000.0*2.0-1.0, -1.0, 1.0)
def hu_to_mu(hu): return (hu-1024.0)/1000.0*0.0192+0.0192
def mu_to_hu(mu): return ((mu-0.0192)/0.0192*1000.0+1024.0).astype(np.float32)

def load_fbpconvnet(path, device):
    ckpt = th.load(path, map_location=device)
    model = FBPConvNet(in_channels=1, out_channels=1).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model

def fbpconvnet_predict(model, fbp_hu, device):
    x = th.from_numpy(fbp_hu)[None,None].float().to(device)
    with th.no_grad():
        return model(x).cpu().numpy()[0,0]

def _stats(arr):
    a = np.array(arr, dtype=np.float64); a=a[np.isfinite(a)]
    return float(a.mean()), float(a.std())

# =====================================================================
# Main
# =====================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz_dir", required=True, help="Path to interior .npz files")
    parser.add_argument("--model", default=None, help="FBPConvNet checkpoint")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--n_test", type=int, default=0, help="0=use all")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = th.device(args.device if th.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load .npz files
    npz_files = sorted(glob.glob(os.path.join(args.npz_dir, "*.npz")))
    if not npz_files:
        npz_files = sorted(glob.glob(os.path.join(args.npz_dir, "*", "*.npz")))
    if not npz_files:
        print(f"[FATAL] No .npz found in {args.npz_dir}"); sys.exit(1)
    if args.n_test > 0: npz_files = npz_files[:args.n_test]
    print(f"[Data] {len(npz_files)} slices")

    # Load model
    model = None
    if args.model and os.path.exists(args.model):
        model = load_fbpconvnet(args.model, device)
        print(f"[Model] Loaded FBPConvNet")

    # Operator
    op = InteriorRadon2D(
        image_size=IMAGE_SIZE, num_views=NUM_VIEWS,
        det_count=DET_COUNT, det_count_roi=DET_COUNT_ROI,
        det_spacing=1.0, angle_max=np.pi,
        astra_proj_type=ASTRA_PROJ_TYPE, device=device,
    )

    methods = ["os_sart", "os_sart_tv", "bm3d"]
    if model: methods.append("fbpconvnet")

    labels = {
        "os_sart": "OS-SART", "os_sart_tv": "OS-SART+TV",
        "bm3d": "BM3D(OS-SART)", "fbpconvnet": "FBPConvNet",
    }
    metrics = {m: {"psnr_roi":[], "psnr_full":[], "ssim_roi":[]} for m in methods}
    panels = []
    os.makedirs(args.out_dir, exist_ok=True)

    rng = np.random.RandomState(123)
    show_i = set(rng.choice(len(npz_files), min(8, len(npz_files)), replace=False))

    for idx, fpath in enumerate(npz_files):
        data = np.load(fpath)
        ndct = data["ndct"].astype(np.float32); roi = data["roi_mask"].astype(np.float32)

        if "sino_trunc" in data:
            sino = data["sino_trunc"]
        else:
            x_pix = hu_to_pix(ndct)
            x_pix_t = th.from_numpy(x_pix)[None,None].to(device)
            mu_t = pix2atten(x_pix_t)
            with th.no_grad(): sino = op.forward(mu_t).cpu().numpy()[0,0]

        # OS-SART
        t0=time.time(); sart_hu=reconstruct_os_sart(sino, op, device); ts=time.time()-t0
        # OS-SART+TV
        t0=time.time(); tv_hu=reconstruct_os_sart_tv(sino, op, device); tt=time.time()-t0
        # BM3D
        t0=time.time(); bm3d_hu=reconstruct_bm3d(sart_hu, 60.0); tb=time.time()-t0

        recons = {"os_sart": sart_hu, "os_sart_tv": tv_hu, "bm3d": bm3d_hu}

        if model:
            # FBPConvNet: need truncated FBP as input
            sino_t = th.from_numpy(sino)[None,None].to(device)
            with th.no_grad(): fbp_mu_t=op.fbp(sino_t)
            fbp_hu = mu_to_hu(fbp_mu_t.cpu().numpy()[0,0])
            t0=time.time(); fbpc_hu=fbpconvnet_predict(model, fbp_hu, device); tf=time.time()-t0
            recons["fbpconvnet"] = fbpc_hu

        for m, hu in recons.items():
            metrics[m]["psnr_roi"].append(psnr_roi(hu, ndct, roi))
            metrics[m]["psnr_full"].append(psnr_roi(hu, ndct, np.ones_like(roi)))
            metrics[m]["ssim_roi"].append(ssim_roi(hu, ndct, roi))

        if idx in show_i:
            panel = {"ndct": ndct, "label": os.path.basename(fpath)[:30]}
            for m, hu in recons.items(): panel[m] = hu
            panels.append(panel)

        base = os.path.basename(fpath)[:35]
        ps = {m: metrics[m]["psnr_roi"][-1] for m in methods}
        pstr = " ".join([f"{labels[m]}={ps[m]:.1f}" for m in methods])
        print(f"  [{idx+1:3d}/{len(npz_files)}] {base} | {pstr} dB")

    op.clear_cache()

    # Print aggregate
    print(f"\n{'='*70}")
    print(f"  Results (N={len(npz_files)})")
    print(f"{'='*70}")
    print(f"{'Method':<20s} {'PSNR(ROI)':>16s} {'PSNR(full)':>16s} {'SSIM(ROI)':>12s}")
    print("-"*66)
    for m in methods:
        pm,ps = _stats(metrics[m]["psnr_roi"]); fm,fs = _stats(metrics[m]["psnr_full"])
        sm,ss = _stats(metrics[m]["ssim_roi"])
        print(f"{labels[m]:<20s} {pm:6.2f} ± {ps:5.2f} dB  {fm:6.2f} ± {fs:5.2f} dB  {sm:5.3f} ± {ss:5.3f}")

    # Save CSV
    with open(os.path.join(args.out_dir,"metrics.csv"),"w") as f:
        f.write("slice,method,psnr_roi,psnr_full,ssim_roi\n")
        for i in range(len(npz_files)):
            for m in methods:
                f.write(f"{i},{labels[m]},{metrics[m]['psnr_roi'][i]:.4f},{metrics[m]['psnr_full'][i]:.4f},{metrics[m]['ssim_roi'][i]:.6f}\n")

    # Figure
    if panels:
        n_rows=len(panels); n_cols=1+len(methods)
        fig,axes=plt.subplots(n_rows,n_cols,figsize=(3.0*n_cols,3.0*n_rows))
        if n_rows==1: axes=axes[None,:]
        titles=["NDCT"]+[labels[m] for m in methods]
        keys=["ndct"]+[m for m in methods]
        wl,wh=DISPLAY_WINDOW; cx=cy=IMAGE_SIZE/2; rr=ROI_RADIUS_PX
        for r,panel in enumerate(panels):
            for c in range(n_cols):
                ax=axes[r,c]
                ax.imshow(panel[keys[c]],cmap="gray",vmin=wl,vmax=wh)
                ax.axis("off")
                if r==0: ax.set_title(titles[c],fontsize=10,fontweight="bold")
                if c==0: ax.text(-8,IMAGE_SIZE/2,panel["label"],
                                 rotation=90,va="center",ha="right",fontsize=7)
                ax.add_patch(Circle((cx,cy),rr,fill=False,edgecolor="yellow",lw=1,ls="--"))
        plt.tight_layout()
        fig_path=os.path.join(args.out_dir,"comparison.png")
        plt.savefig(fig_path,dpi=FIGURE_DPI,bbox_inches="tight"); plt.close()
        print(f"\n  Figure → {fig_path}")

    print(f"\n[DONE]")


if __name__=="__main__":
    main()
