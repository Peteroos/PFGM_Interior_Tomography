#!/usr/bin/env python3
"""FORCE sampling for interior tomography using a pre-trained PFGM++ prior.

Pipeline (follows the FORCE paper, Algorithm 2):
  1. Load the unconditional PFGM++ checkpoint trained on Mayo full-dose CT.
  2. For each test slice:
       a. Read the simulated truncated sinogram + SART initial reconstruction
          (produced by `prepare_interior_data.py`).
       b. Build the interior-tomography forward / adjoint operators (truncated
          parallel-beam) with ASTRA.
       c. Call the FORCE-style sampler `EDMSampler.sample2(...)` with:
                * conditioning = OS-SART  (clean truncated projections, same
                  rationale as sparse-view CT in the paper)
                * TV regularisation on the denoised intermediate
                * Momentum acceleration
                * Mid-noise (Phase II) initialisation: `t_start < 1.0`.

Inputs:
    - `model_*.pth` checkpoint with an `ema` parameter list.
    - `data/interior_<tag>/{patient}/*.npz` produced by `prepare_interior_data.py`
      and a sibling `geometry.json`.

Outputs:
    A reconstructed `.npy` (HU) and an optional sinogram-domain residual under
    `--result_dir`. Quantitative metrics (PSNR / SSIM if scikit-image present)
    are logged per slice.

Example:
    python test_interior_force.py \
        --weight checkpoints_pfgm/model_075.pth \
        --data_dir data/interior_3mm \
        --result_dir results/interior_force \
        --steps 50 --t_start 0.4 --solver heun \
        --condition_method sart --condition_iter 1 --condition_group 16 \
        --tv_denoise tv --lambda_tv 0.005 --tv_iter 10 --condition_end 0.0
"""
import argparse
import glob
import json
import os
import time
from contextlib import nullcontext

import numpy as np
import torch as th
from torch.cuda.amp import autocast

from diffusion.edm import EDMSampler, pix2atten, atten2pix
from utils.interior_ct import InteriorRadon2D, make_roi_mask


def fbp_init_from_sino(op: "InteriorRadon2D", sino_trunc_np: np.ndarray,
                       device: th.device) -> tuple[np.ndarray, np.ndarray]:
    """Compute truncated FBP and return both HU and pixel-domain images.

    Pixel domain follows the training convention (HU/2000 * 2 - 1, clipped to
    [-1, 1]).  The FBP cupping artifacts that extend outside [0, 2000] HU are
    therefore clipped, exactly as for any test ground-truth comparison.
    """
    sino_t = th.from_numpy(sino_trunc_np)[None, None].to(device).to(th.float32)
    with th.no_grad():
        fbp_mu = op.fbp(sino_t).detach().cpu().numpy()[0, 0]
    fbp_hu = (fbp_mu - 0.0192) / 0.0192 * 1000.0 + 1024.0
    fbp_pix = np.clip(fbp_hu / 2000.0 * 2.0 - 1.0, -1.0, 1.0).astype(np.float32)
    return fbp_hu.astype(np.float32), fbp_pix
from utils.pfgm_util import model_and_sde_defaults, create_model_and_sde
from utils.script_util import args_to_dict, add_dict_to_argparser


def hu_to_norm(hu: np.ndarray) -> np.ndarray:
    """HU image (any range) -> [-1, 1] pixel domain used by the prior."""
    return np.clip(hu.astype(np.float32) / 2000.0 * 2.0 - 1.0, -1.0, 1.0)


def norm_to_hu(x: np.ndarray) -> np.ndarray:
    """[-1, 1] pixel domain -> HU."""
    return (np.clip(x.astype(np.float32), -1.0, 1.0) + 1.0) / 2.0 * 2000.0


def _clip_to_model_domain(hu: np.ndarray) -> np.ndarray:
    """The training pipeline (`dataset/mayo.py`) maps HU to [-1, 1] via
    ``hu/2000*2-1`` then **clips** to [-1, 1].  Inverting that mapping gives
    a HU range of [0, 2000]: anything below 0 HU (air, fat, water) gets
    collapsed onto the pix=-1 floor (HU=0 after decoding).  PSNR/SSIM are
    therefore measured in this clipped domain to be consistent with what the
    prior was trained to produce.
    """
    return np.clip(hu.astype(np.float32), 0.0, 2000.0)


def compute_psnr(pred_hu: np.ndarray, gt_hu: np.ndarray,
                 mask: np.ndarray, hu_range: float = 2000.0) -> float:
    gt_clipped = _clip_to_model_domain(gt_hu)
    diff = (pred_hu - gt_clipped) * mask
    mse = (diff ** 2).sum() / max(1.0, mask.sum())
    if mse <= 0:
        return float("inf")
    return 10.0 * np.log10(hu_range ** 2 / mse)


def try_compute_ssim(pred_hu: np.ndarray, gt_hu: np.ndarray,
                     mask: np.ndarray) -> float:
    try:
        from skimage.metrics import structural_similarity as ssim
    except ImportError:
        return float("nan")
    pred_norm = np.clip(pred_hu, 0.0, 2000.0) / 2000.0
    gt_norm = _clip_to_model_domain(gt_hu) / 2000.0
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return float("nan")
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    val = ssim(gt_norm[y0:y1, x0:x1], pred_norm[y0:y1, x0:x1], data_range=1.0)
    return float(val)


def build_condition_kwargs(args, op: InteriorRadon2D, views: th.Tensor,
                           u_ones: th.Tensor, p_ones: th.Tensor) -> dict:
    """Pack the dict consumed by `EDMSampler.sample2`."""
    return dict(
        y=None,                    # will be set per-slice
        eta=args.eta,
        H=op.forward,
        H_t=op.backward,
        views=views,
        method=args.condition_method,
        max_iter=args.condition_iter,
        lr=args.condition_lr,
        preprocess=True,           # uses pix2atten/atten2pix inside conditioning()
        group=args.condition_group,
        u_ones=u_ones,
        p_ones=p_ones,
        tv_denoise=args.tv_denoise,
        lambda_tv=args.lambda_tv,
        tv_iter=args.tv_iter,
        alpha=args.tgv_alpha,
        condition_end=args.condition_end,
    )


def load_checkpoint(model: th.nn.Module, weight_path: str) -> None:
    state = th.load(weight_path, map_location="cpu")
    if "ema" in state:
        ema_params = state["ema"]
        with th.no_grad():
            for ema_p, model_p in zip(ema_params, model.parameters()):
                model_p.data.copy_(ema_p.data)
        print(f"  loaded EMA weights from {weight_path}")
    elif "model" in state:
        model.load_state_dict(state["model"])
        print(f"  loaded model state from {weight_path}")
    else:
        model.load_state_dict(state)
        print(f"  loaded raw state_dict from {weight_path}")


def main():
    args = create_argparser().parse_args()
    device = th.device("cuda" if th.cuda.is_available() else "cpu")
    if args.astra_proj_type == "cuda" and device.type == "cpu":
        print("  [WARN] CUDA not available -> falling back to astra 'linear' projector")
        args.astra_proj_type = "linear"
    print(f"[test_interior_force] device = {device}")

    # ---------- geometry ---------------------------------------------------
    geom_path = os.path.join(args.data_dir, "geometry.json")
    with open(geom_path) as f:
        geom = json.load(f)
    print(f"  geometry: {geom}")

    op = InteriorRadon2D(
        image_size=geom["image_size"],
        num_views=geom["num_views"],
        det_count=geom["det_count"],
        det_count_roi=geom["det_count_roi"],
        det_spacing=geom["det_spacing"],
        angle_max=geom["angle_max"],
        astra_proj_type=args.astra_proj_type,
        device=device,
    )

    views_all = th.arange(geom["num_views"])
    roi_mask = make_roi_mask(geom["image_size"], geom["roi_radius_px"],
                             device=device).to(th.float32)

    # ---------- model ------------------------------------------------------
    args.image_size = geom["image_size"]
    args.in_channels = 1
    args.out_channels = 1
    model, diffusion = create_model_and_sde(
        **args_to_dict(args, model_and_sde_defaults().keys())
    )
    load_checkpoint(model, args.weight)
    model = model.to(device).eval()
    sampler = EDMSampler(diffusion.sde, model)

    # Pre-compute OS-SART normalisation tensors once.
    # `sample2` runs in float64 -- keep these consistent to avoid implicit
    # casts inside the OS-SART loop.
    with th.no_grad():
        ones_img = th.ones(1, 1, geom["image_size"], geom["image_size"],
                            device=device, dtype=th.float64)
        p_ones = op.forward(ones_img, views_all)
        ones_p = th.ones_like(p_ones)
        u_ones = op.backward(ones_p, views_all)

    cond_kwargs = build_condition_kwargs(args, op, views_all, u_ones, p_ones)

    # ---------- iterate over slices ---------------------------------------
    npz_files = []
    for pat in args.patients.split(","):
        pat = pat.strip()
        if not pat:
            continue
        npz_files.extend(sorted(glob.glob(os.path.join(args.data_dir, pat, "*.npz"))))
    if args.num_samples > 0:
        npz_files = npz_files[: args.num_samples]
    if not npz_files:
        raise RuntimeError(f"No .npz found under {args.data_dir} for {args.patients}")
    print(f"  testing on {len(npz_files)} slices")

    os.makedirs(args.result_dir, exist_ok=True)
    metrics = []

    autocast_ctx = autocast if args.use_fp16 else nullcontext

    for idx, fpath in enumerate(npz_files):
        data = np.load(fpath)
        ndct_hu = data["ndct"]            # (H, W) float32 HU
        sino_trunc_np = data["sino_trunc"]  # (V, Det) attenuation*pixel
        roi_np = data["roi_mask"].astype(np.float32)

        if args.init_method == "fbp":
            x_init_hu, x_init_pix = fbp_init_from_sino(op, sino_trunc_np, device)
        else:  # 'sart'
            if "x_init_pix" in data.files:
                x_init_pix = data["x_init_pix"]
            else:
                x_init_pix = hu_to_norm(data["x_init_hu"])
            x_init_hu = (data["x_init_hu"] if "x_init_hu" in data.files
                          else norm_to_hu(x_init_pix))

        x_init = th.from_numpy(x_init_pix)[None, None].to(device).to(th.float32)

        y = th.from_numpy(sino_trunc_np)[None, None].to(device).to(th.float64)

        cond_kwargs["y"] = y

        t0 = time.time()
        with th.no_grad(), autocast_ctx() if args.use_fp16 else nullcontext():
            sample = sampler.sample2(
                (1, 1, geom["image_size"], geom["image_size"]),
                condition_kwargs=cond_kwargs,
                input=x_init,
                t_start=args.t_start,
                steps=args.steps,
                solver=args.solver,
                alpha=args.alpha,
            )
        elapsed = time.time() - t0

        recon = sample.detach().cpu().numpy()[0, 0]
        recon_hu = norm_to_hu(recon)

        # Optional ROI mask post-processing for visualisation (NOT used in
        # metrics so we can also measure outside-ROI behaviour if desired).
        psnr_roi = compute_psnr(recon_hu, ndct_hu, roi_np)
        ssim_roi = try_compute_ssim(recon_hu, ndct_hu, roi_np)

        rel = os.path.relpath(fpath, args.data_dir)
        out_name = os.path.splitext(rel.replace(os.sep, "_"))[0]
        np.savez_compressed(
            os.path.join(args.result_dir, f"{out_name}.npz"),
            recon=recon_hu.astype(np.float32),
            ndct=ndct_hu.astype(np.float32),
            x_init=x_init_hu.astype(np.float32),
            roi=roi_np.astype(np.uint8),
        )
        msg = (f"  [{idx + 1}/{len(npz_files)}] {rel} | "
               f"PSNR(ROI)={psnr_roi:.2f} dB SSIM(ROI)={ssim_roi:.3f} | "
               f"{elapsed:.1f}s")
        print(msg)
        metrics.append((rel, psnr_roi, ssim_roi))

    if metrics:
        psnrs = np.array([m[1] for m in metrics], dtype=np.float64)
        ssims = np.array([m[2] for m in metrics], dtype=np.float64)
        ssims_valid = ssims[~np.isnan(ssims)]
        print(f"\n[summary] N={len(metrics)} | "
              f"PSNR(ROI) mean={psnrs.mean():.2f} +/- {psnrs.std():.2f} dB | "
              f"SSIM(ROI) mean={ssims_valid.mean():.4f}" if ssims_valid.size else
              f"\n[summary] N={len(metrics)} | "
              f"PSNR(ROI) mean={psnrs.mean():.2f} +/- {psnrs.std():.2f} dB")
        with open(os.path.join(args.result_dir, "metrics.csv"), "w") as f:
            f.write("file,psnr_roi,ssim_roi\n")
            for r, p, s in metrics:
                f.write(f"{r},{p:.4f},{s:.6f}\n")

    op.clear_cache()
    print("[test_interior_force] DONE")


def create_argparser():
    defaults = dict(
        weight="checkpoints_pfgm/model_075.pth",
        data_dir="data/interior_3mm",
        result_dir="results/interior_force",
        patients="L333,L506",
        num_samples=0,

        # Sampling schedule
        steps=50,
        solver="heun",                  # 'euler' or 'heun'
        alpha=1.0,
        t_start=0.4,                    # Phase II initialisation (paper)
        use_fp16=False,

        # Initial reconstruction fed to the FORCE sampler at t_start
        init_method="sart",             # 'sart' (ROI-only) or 'fbp' (truncated)

        # FORCE conditioning
        condition_method="sart",        # 'sart' / 'cg' / 'gd'
        condition_iter=1,
        condition_lr=1.0,
        condition_group=16,
        condition_end=0.0,
        eta=1.0,                        # RED weight (used for cg/gd)

        # TV / TGV regularisation on the denoised estimate (per FORCE Algorithm 2)
        tv_denoise="tv",                # 'tv' | 'tgv' | 'None'
        lambda_tv=0.005,
        tv_iter=10,
        tgv_alpha=0.01,

        # ASTRA backend
        astra_proj_type="cuda",
    )
    defaults.update(model_and_sde_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    main()
