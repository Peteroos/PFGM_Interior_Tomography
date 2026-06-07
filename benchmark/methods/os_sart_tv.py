"""
OS-SART + TV reconstruction for interior tomography.

Alternating iterative reconstruction:
  1. Run N_sart steps of OS-SART (data consistency)
  2. Apply Chambolle-Pock TV denoising (regularization)
  3. Repeat

The TV term encourages piecewise-constant solutions, which is a classic
compressed-sensing approach for interior tomography. It reduces noise and
cupping artifacts but can oversmooth fine textures.

Implementation uses the Chambolle-Pock primal-dual algorithm for anisotropic TV,
which is the same TV solver used in the FORCE pipeline (diffusion/edm.py).
"""
import sys
import os
import numpy as np
import torch as th
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from utils.interior_ct import InteriorRadon2D, make_roi_mask
from diffusion.edm import pix2atten, atten2pix
from benchmark.config import (
    IMAGE_SIZE, NUM_VIEWS, DET_COUNT, DET_COUNT_ROI,
    DET_SPACING, ANGLE_MAX, ASTRA_PROJ_TYPE,
    SART_ITER, SART_SUBSETS, ROI_RADIUS_PX,
    TV_APPLY_EVERY, TV_LAMBDA, TV_INNER_ITER,
)


def _tv_denoise_chambolle_pock(
    x: th.Tensor,
    x0: th.Tensor,
    lambda_tv: float,
    n_iter: int,
    roi_mask: th.Tensor,
) -> th.Tensor:
    """
    Chambolle-Pock anisotropic TV denoising.

    Minimises:  ½‖x - x0‖² + λ‖∇x‖₁

    Args:
        x: current estimate (B, C, H, W), modified in-place.
        x0: reference image (the OS-SART output before denoising).
        lambda_tv: TV regularization strength.
        n_iter: number of Chambolle-Pock inner iterations.
        roi_mask: (1, 1, H, W) mask, denoising only inside ROI.
    """
    tau = 0.25
    sigma = 0.25
    theta = 1.0

    x_bar = x.clone()
    p_x = th.zeros_like(x)
    p_y = th.zeros_like(x)

    for _ in range(n_iter):
        # Gradient of x_bar
        grad_x = F.pad(x_bar[:, :, :, 1:] - x_bar[:, :, :, :-1], (0, 1, 0, 0))
        grad_y = F.pad(x_bar[:, :, 1:, :] - x_bar[:, :, :-1, :], (0, 0, 0, 1))

        # Dual update
        p_x = th.clamp(p_x + sigma * grad_x, min=-lambda_tv, max=lambda_tv)
        p_y = th.clamp(p_y + sigma * grad_y, min=-lambda_tv, max=lambda_tv)

        # Divergence of dual
        div_p = (
            F.pad(p_x[:, :, :, :-1] - p_x[:, :, :, 1:], (1, 0, 0, 0))
            + F.pad(p_y[:, :, :-1, :] - p_y[:, :, 1:, :], (0, 0, 1, 0))
        )

        # Primal update (ROF: ½‖x - x0‖² + λ‖∇x‖₁)
        # div_p computed above is the *negative* discrete divergence (adjoint
        # of the forward-difference gradient).  The correct primal step is:
        #   x_new = (x + τ·div_correct + τ·x0) / (1 + τ)
        #         = (x + τ·(x0 - div_p)) / (1 + τ)     [since div_p = -div_correct]
        x_new = (x + tau * (x0 - div_p)) / (1 + tau)

        # Extrapolation
        x_bar = x_new + theta * (x_new - x)
        x = x_new

    # Blend: inside ROI use denoised, outside keep original
    return x * roi_mask + x0 * (1 - roi_mask)


def reconstruct_os_sart_tv(
    sino_trunc: np.ndarray,
    op: InteriorRadon2D,
    device: th.device,
    n_iter: int = SART_ITER,
    n_subsets: int = SART_SUBSETS,
    tv_apply_every: int = TV_APPLY_EVERY,
    lambda_tv: float = TV_LAMBDA,
    tv_inner_iter: int = TV_INNER_ITER,
) -> np.ndarray:
    """
    OS-SART + TV reconstruction.

    Args:
        sino_trunc: (V, det_count_roi) float32 truncated sinogram.
        op: InteriorRadon2D instance.
        device: torch device.

    Returns:
        (H, W) float32 HU reconstruction.
    """
    views_all = th.arange(NUM_VIEWS)

    # Initialize (pixel domain: -1 = air baseline)
    x_pix = th.full((1, 1, IMAGE_SIZE, IMAGE_SIZE), -1.0,
                     device=device, dtype=th.float32)

    p_trunc = th.from_numpy(sino_trunc)[None, None].to(device).to(th.float64)

    ones_img = th.ones(1, 1, IMAGE_SIZE, IMAGE_SIZE, device=device, dtype=th.float64)
    p_ones_full = op.forward(ones_img, views_all)
    ones_p = th.ones_like(p_ones_full)
    u_ones_full = op.backward(ones_p, views_all)
    u_ones_per_subset = u_ones_full / n_subsets

    roi_mask = make_roi_mask(IMAGE_SIZE, ROI_RADIUS_PX, device=device).to(th.float64)

    mu = pix2atten(x_pix.to(th.float64))
    eps = th.finfo(mu.dtype).eps

    for outer in range(n_iter):
        # --- OS-SART sub-iteration ---
        for s in range(n_subsets):
            view_ids = views_all[s::n_subsets]
            p_subset = p_trunc[:, :, s::n_subsets].contiguous()
            p_proj = op.forward(mu, view_ids)
            resid = (p_subset - p_proj) / p_ones_full[:, :, s::n_subsets].clamp_min(eps)
            back = op.backward(resid, view_ids) / u_ones_per_subset.clamp_min(eps)
            mu = mu + back * roi_mask.to(mu.dtype)

        # --- TV denoising every `tv_apply_every` iterations ---
        if (outer + 1) % tv_apply_every == 0 and lambda_tv > 0:
            x_pix_current = atten2pix(mu)
            x_denoised = _tv_denoise_chambolle_pock(
                x_pix_current.to(th.float64),
                x_pix_current.to(th.float64),
                lambda_tv,
                tv_inner_iter,
                roi_mask.to(th.float64),
            )
            mu = pix2atten(x_denoised)

    with th.no_grad():
        x_pix_out = atten2pix(mu)
    recon_pix = x_pix_out.detach().cpu().numpy()[0, 0]
    recon_hu = (np.clip(recon_pix, -1.0, 1.0) + 1.0) / 2.0 * 2000.0
    return recon_hu.astype(np.float32)
