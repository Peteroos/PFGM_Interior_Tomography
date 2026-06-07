"""
OS-SART reconstruction for interior tomography.

Pure iterative OS-SART with zero initialization (air baseline).
No regularization, no prior — just data-consistency inside the ROI.

Mathematically: the truncated sinogram is consistent with infinitely many
solutions, but OS-SART converges to the minimum-norm least-squares solution.
The result is typically noisy and has residual cupping, but serves as the
baseline against which regularized methods are compared.
"""
import sys
import os
import numpy as np
import torch as th

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from utils.interior_ct import InteriorRadon2D, make_roi_mask
from diffusion.edm import pix2atten, atten2pix
from benchmark.config import (
    IMAGE_SIZE, NUM_VIEWS, DET_COUNT, DET_COUNT_ROI,
    DET_SPACING, ANGLE_MAX, ASTRA_PROJ_TYPE,
    SART_ITER, SART_SUBSETS, ROI_RADIUS_PX,
)


def reconstruct_os_sart(
    sino_trunc: np.ndarray,
    op: InteriorRadon2D,
    device: th.device,
    n_iter: int = SART_ITER,
    n_subsets: int = SART_SUBSETS,
) -> np.ndarray:
    """
    Pure OS-SART reconstruction from truncated sinogram.

    Args:
        sino_trunc: (V, det_count_roi) float32 truncated sinogram.
        op: InteriorRadon2D instance.
        device: torch device.
        n_iter: number of full OS-SART iterations.
        n_subsets: number of ordered subsets.

    Returns:
        (H, W) float32 HU reconstruction.
    """
    views_all = th.arange(NUM_VIEWS)

    # Initialize with attenuation baseline (air = 0 HU = -1024 HU relative,
    # but in our normalized pixel domain this is -1).
    # Start from zero attenuation = pixel domain baseline.
    x_pix = th.full((1, 1, IMAGE_SIZE, IMAGE_SIZE), -1.0,
                     device=device, dtype=th.float32)  # pixel domain: -1 = air

    # Convert sinogram to tensor
    p_trunc = th.from_numpy(sino_trunc)[None, None].to(device).to(th.float64)

    # Precompute normalization factors (same as FORCE pipeline)
    ones_img = th.ones(1, 1, IMAGE_SIZE, IMAGE_SIZE, device=device, dtype=th.float64)
    p_ones_full = op.forward(ones_img, views_all)
    ones_p = th.ones_like(p_ones_full)
    u_ones_full = op.backward(ones_p, views_all)
    # Subset normalization for OS-SART
    u_ones_per_subset = u_ones_full / n_subsets

    # Run OS-SART in attenuation domain
    mu = pix2atten(x_pix.to(th.float64))
    roi_mask = make_roi_mask(IMAGE_SIZE, ROI_RADIUS_PX, device=device).to(th.float64)

    eps = th.finfo(mu.dtype).eps

    for _ in range(n_iter):
        for s in range(n_subsets):
            view_ids = views_all[s::n_subsets]
            p_subset = p_trunc[:, :, s::n_subsets].contiguous()
            p_proj = op.forward(mu, view_ids)
            resid = (p_subset - p_proj) / p_ones_full[:, :, s::n_subsets].clamp_min(eps)
            back = op.backward(resid, view_ids) / u_ones_per_subset.clamp_min(eps)
            mu = mu + back * roi_mask.to(mu.dtype)

    # Convert back to pixel domain → HU
    with th.no_grad():
        x_pix_out = atten2pix(mu)
    recon_pix = x_pix_out.detach().cpu().numpy()[0, 0]
    recon_hu = (np.clip(recon_pix, -1.0, 1.0) + 1.0) / 2.0 * 2000.0
    return recon_hu.astype(np.float32)
