"""
BM3D post-processing for interior tomography.

BM3D (Block-Matching 3D) is a classical denoising algorithm that exploits
self-similarity in images. Applied to OS-SART outputs, it reduces noise and
streaking artifacts at low computational cost with no training required.

Reference:
    K. Dabov et al., "Image denoising by sparse 3-D transform-domain
    collaborative filtering", IEEE TIP, 2007.
"""
import numpy as np
import bm3d

from benchmark.config import MODEL_HU_LO, MODEL_HU_HI


def reconstruct_bm3d(
    input_hu: np.ndarray,
    sigma_hu: float = 60.0,
) -> np.ndarray:
    """
    BM3D denoising of an input HU image.

    Args:
        input_hu: (H, W) float32 HU image to denoise.
        sigma_hu: noise standard deviation estimate in HU units.
                  Default 60 HU (matches the baseline comparison setting).

    Returns:
        (H, W) float32 denoised HU image.
    """
    HU_RANGE = MODEL_HU_HI - MODEL_HU_LO  # 2000

    # Map HU to [0, 1]
    x = np.clip(input_hu.astype(np.float32), MODEL_HU_LO, MODEL_HU_HI) / HU_RANGE
    sigma = sigma_hu / HU_RANGE

    den = bm3d.bm3d(x, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.ALL_STAGES)
    den_hu = (np.clip(den, 0.0, 1.0) * HU_RANGE).astype(np.float32)
    return den_hu
