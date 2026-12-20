#!/usr/bin/env python3
"""FORCE-Interior inference: interior CT reconstruction with a PFGM++ prior.

For each slice prepared by ``prepare_interior_data.py``:
  1. take the full-FOV OS-SART reconstruction as the warm start;
  2. perturb it to the noise level at ``t_start`` and integrate the EDM/PFGM++
     probability-flow ODE backward with the Heun solver;
  3. at every step except the last, run OS-SART against the ROI-truncated
     sinogram followed by a TV proximal step; the result is the data-consistent
     estimate used by the Heun predictor (the corrector evaluation is left
     unconditioned).

All defaults are the paper's configuration (``config.py``): 50 Heun steps,
t_start = 0.6, 3 OS-SART iterations with 16 ordered subsets and omega = 1 per
step, Chambolle TV with lambda = 0.003 and 5 inner iterations, PFGM++ D = 2048,
EMA weights of the prior.

Writes per slice ``<patient>_<slice>.npz`` (``recon`` / ``ndct`` / ``x_init`` /
``roi``, float32 HU) and ``<patient>_<slice>.png`` rendered in HU [-160, 250].

Example:
    python test_interior_force.py --data_dir data/interior_r128_1e6 \
                                  --result_dir results/force_interior
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch as th

import diffusion.edm as edm_mod
from config import (FORCE_CKPT, PRIOR_HU_MIN, PRIOR_HU_MAX, PFGM_D,
                    FORCE_NUM_RES_BLOCKS, FORCE_CHANNEL_MULT, ASTRA_PROJ_TYPE,
                    STEPS, SOLVER, T_START, DC_ITER, DC_SUBSETS, LAMBDA_TV, TV_ITER)
from diffusion.edm import EDMSampler
from utils.imio import save_png
from utils.interior_ct import InteriorRadon2D
from utils.pfgm_util import model_and_sde_defaults, create_model_and_sde
from utils.script_util import args_to_dict, add_dict_to_argparser


def hu_to_pix(hu):
    return np.clip((hu.astype(np.float32) - PRIOR_HU_MIN) /
                   (PRIOR_HU_MAX - PRIOR_HU_MIN) * 2.0 - 1.0, -1.0, 1.0).astype(np.float32)


def pix_to_hu(x):
    return ((np.clip(x.astype(np.float32), -1.0, 1.0) + 1.0) / 2.0 *
            (PRIOR_HU_MAX - PRIOR_HU_MIN) + PRIOR_HU_MIN)


def load_checkpoint(model, weight_path):
    """Load the prior; sampling uses the EMA parameters."""
    state = th.load(weight_path, map_location="cpu")
    if "ema" in state:
        with th.no_grad():
            for ema_p, model_p in zip(state["ema"], model.parameters()):
                model_p.data.copy_(ema_p.data)
        print(f"  loaded EMA weights from {weight_path}")
    elif "model" in state:
        model.load_state_dict(state["model"])
    else:
        model.load_state_dict(state)


def main():
    args = create_argparser().parse_args()
    th.manual_seed(args.seed)
    np.random.seed(args.seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(args.seed)
    device = th.device("cuda" if th.cuda.is_available() else "cpu")
    if args.astra_proj_type == "cuda" and device.type == "cpu":
        args.astra_proj_type = "linear"
    print(f"[force-interior] device={device}")

    # The prior's HU <-> [-1, 1] mapping is also used inside the data-consistency step.
    edm_mod.HU_MIN, edm_mod.HU_MAX = PRIOR_HU_MIN, PRIOR_HU_MAX

    with open(os.path.join(args.data_dir, "geometry.json")) as f:
        geom = json.load(f)
    print(f"  geometry: image={geom['image_size']} views={geom['num_views']} "
          f"measured_bins={geom['det_count_roi']} roi_r={geom['roi_radius_px']}px")

    op = InteriorRadon2D(image_size=geom["image_size"], num_views=geom["num_views"],
                         det_count=geom["det_count"], det_count_roi=geom["det_count_roi"],
                         det_spacing=geom["det_spacing"], angle_max=geom["angle_max"],
                         astra_proj_type=args.astra_proj_type, device=device)
    views_all = th.arange(geom["num_views"])

    # ---- prior ------------------------------------------------------------
    args.image_size = geom["image_size"]
    args.in_channels = args.out_channels = 1
    model, diffusion = create_model_and_sde(
        **args_to_dict(args, model_and_sde_defaults().keys()))
    load_checkpoint(model, args.weight)
    model = model.to(device).eval()
    sampler = EDMSampler(diffusion.sde, model)

    # OS-SART normalisation (row / column sums of the truncated operator)
    with th.no_grad():
        ones_img = th.ones(1, 1, geom["image_size"], geom["image_size"],
                           device=device, dtype=th.float64)
        p_ones = op.forward(ones_img, views_all)
        u_ones = op.backward(th.ones_like(p_ones), views_all)

    # OS-SART uses relaxation omega = 1 (fixed in diffusion.edm.OS_SART).
    cond_kwargs = dict(
        y=None, eta=1.0, H=op.forward, H_t=op.backward, views=views_all,
        method="sart", max_iter=args.condition_iter, lr=1.0, preprocess=True,
        group=args.condition_group, u_ones=u_ones, p_ones=p_ones,
        tv_denoise=args.tv_denoise, lambda_tv=args.lambda_tv, tv_iter=args.tv_iter,
        alpha=0.01, condition_end=0.0,
    )

    files = sorted(glob.glob(os.path.join(args.data_dir, "*", "*.npz")))
    if args.num_slices > 0:
        files = files[:args.num_slices]
    if not files:
        raise SystemExit(f"no slices under {args.data_dir}/<patient>/*.npz")
    os.makedirs(args.result_dir, exist_ok=True)
    print(f"  {len(files)} slices | steps={args.steps} ({args.solver}) t_start={args.t_start} "
          f"| OS-SART {args.condition_iter} it x {args.condition_group} subsets "
          f"| TV={args.tv_denoise} lambda={args.lambda_tv} ({args.tv_iter} it) | D={args.D}")

    for i, fpath in enumerate(files):
        d = np.load(fpath)
        gt_hu = d["ndct"].astype(np.float32)
        roi = d["roi_mask"].astype(np.uint8)
        x_init_hu = d["x_init_hu"].astype(np.float32)

        x_init = th.from_numpy(hu_to_pix(x_init_hu))[None, None].to(device).float()
        cond_kwargs["y"] = th.from_numpy(d["sino_trunc"])[None, None].to(device).double()

        t0 = time.time()
        with th.no_grad():
            sample = sampler.sample2(
                (1, 1, geom["image_size"], geom["image_size"]),
                condition_kwargs=cond_kwargs, input=x_init,
                t_start=args.t_start, steps=args.steps, solver=args.solver,
                alpha=1.0, use_dc=True, use_momentum=False,
            )
        recon_hu = pix_to_hu(sample.detach().cpu().numpy()[0, 0])

        name = os.path.relpath(fpath, args.data_dir).replace(os.sep, "_")
        np.savez_compressed(os.path.join(args.result_dir, name),
                            recon=recon_hu.astype(np.float32), ndct=gt_hu,
                            x_init=x_init_hu, roi=roi)
        if args.save_png:
            save_png(os.path.join(args.result_dir, name[:-4] + ".png"),
                     recon_hu, roi, view=args.view)
        print(f"  [{i + 1}/{len(files)}] {name}  ({time.time() - t0:.1f}s)", flush=True)

    op.clear_cache()
    print(f"[force-interior] done -> {args.result_dir}")


def create_argparser():
    defaults = dict(
        weight=FORCE_CKPT,
        data_dir="data/interior_r128_1e6",
        result_dir="results/force_interior",
        num_slices=0,              # 0 = all slices
        seed=0,

        # sampling schedule
        steps=STEPS,
        solver=SOLVER,
        t_start=T_START,

        # per-step data consistency: OS-SART on the denoised estimate
        condition_iter=DC_ITER,
        condition_group=DC_SUBSETS,

        # TV proximal step after data consistency
        tv_denoise="tv",           # "tv" or "None"
        lambda_tv=LAMBDA_TV,
        tv_iter=TV_ITER,

        astra_proj_type=ASTRA_PROJ_TYPE,

        # output: a PNG next to every .npz
        save_png=True,
        view="roi",                # "roi" (crop to the ROI disk) or "full"
    )
    defaults.update(model_and_sde_defaults())
    # architecture of the released prior
    defaults["D"] = PFGM_D
    defaults["num_res_blocks"] = FORCE_NUM_RES_BLOCKS
    defaults["channel_mult"] = FORCE_CHANNEL_MULT
    defaults["use_checkpoint"] = False
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    main()
