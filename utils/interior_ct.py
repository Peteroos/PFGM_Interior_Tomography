"""Interior tomography (truncated parallel-beam) operators using ASTRA Toolbox.

Provides a thin PyTorch-friendly wrapper around `astra-toolbox` that returns the
forward / adjoint operators expected by the FORCE conditioning loop in
`diffusion/edm.py` (signatures: ``H(x, views)`` and ``H_t(p, views)``).

Geometry
--------
Parallel-beam, 2D, ``num_views`` angles equally spaced over ``[0, pi)``.
The *full* detector has ``det_count`` bins, large enough to capture the whole
image FoV. For *interior tomography* only the central ``det_count_roi`` bins
are actually measured (truncation).

- ``forward(x, view_ids)`` returns the truncated sinogram of shape
  ``(B, 1, V, det_count_roi)`` where ``V = len(view_ids)``.
- ``backward(p_trunc, view_ids)`` zero-pads the truncated sinogram back to
  ``det_count`` and runs a standard ramp-free backprojection.
- ``fbp(p_trunc, view_ids)`` is also provided as a quick truncated-FBP for
  ROI initialization (used as ``x_init`` for FORCE sampling).

Notes
-----
The conditioning code in ``diffusion.edm.conditioning`` calls ``H(x, views)``
where ``views`` is a 1-D tensor / array of integer view indices (subset
selection for OS-SART). We honour that contract here.
"""
from __future__ import annotations

import os
from typing import Optional, Sequence, Union

import numpy as np
import torch as th

try:
    import astra
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "astra-toolbox is required. Install via `conda install -c astra-toolbox astra-toolbox`."
    ) from e


def _to_index_array(view_ids: Union[th.Tensor, np.ndarray, Sequence[int], None],
                    num_views: int) -> np.ndarray:
    """Return view_ids as a contiguous int64 numpy array."""
    if view_ids is None:
        return np.arange(num_views, dtype=np.int64)
    if isinstance(view_ids, th.Tensor):
        view_ids = view_ids.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(view_ids, dtype=np.int64))


class InteriorRadon2D:
    """Truncated parallel-beam radon transform for interior tomography (2D).

    Args:
        image_size:        side length of the (square) reconstruction grid.
        num_views:         number of equally spaced angles in [0, angle_max).
        det_count:         number of detector bins covering the *full* FoV.
        det_count_roi:     number of central detector bins that are measured
                           (truncation width). Must be <= det_count.
        det_spacing:       physical spacing between detector bins (relative to
                           a unit pixel). Default 1.0.
        angle_max:         maximum projection angle in radians. Default ``np.pi``.
        astra_proj_type:   ``'cuda'`` (default, fast) or ``'linear'`` (CPU).
        device:            torch device used for the returned tensors.
    """

    def __init__(
        self,
        image_size: int = 512,
        num_views: int = 720,
        det_count: int = 736,
        det_count_roi: int = 256,
        det_spacing: float = 1.0,
        angle_max: float = np.pi,
        astra_proj_type: str = "cuda",
        device: Union[str, th.device] = "cuda",
    ) -> None:
        if det_count_roi > det_count:
            raise ValueError(
                f"det_count_roi ({det_count_roi}) must be <= det_count ({det_count})"
            )

        self.image_size = int(image_size)
        self.num_views = int(num_views)
        self.det_count = int(det_count)
        self.det_count_roi = int(det_count_roi)
        self.det_spacing = float(det_spacing)
        self.angle_max = float(angle_max)
        self.astra_proj_type = astra_proj_type
        self.device = th.device(device)

        # Detector centre + half-width for truncation slicing.
        self._det_lo = (self.det_count - self.det_count_roi) // 2
        self._det_hi = self._det_lo + self.det_count_roi

        # Eccentric-ROI truncation state (off-centre ROI). When ``_ecc`` is
        # False the operator uses the fixed central window above (a centred
        # ROI); ``set_roi_center`` switches to a per-view detector window that
        # tracks an off-centre ROI, represented as a full-width masked sinogram.
        self.roi_radius_px = self.det_count_roi // 2
        self._ecc = False
        self._ecc_center = (0.0, 0.0)
        self._ecc_mask = None  # (num_views, det_count) float32

        # Master angle table; subsets index into this.
        self.angles_all = np.linspace(
            0.0, self.angle_max, self.num_views, endpoint=False, dtype=np.float64
        )

        # Pre-build vol_geom (image domain) once.
        self._vol_geom = astra.create_vol_geom(self.image_size, self.image_size)

        # Per-subset projector cache. Key = tuple(sorted view ids).
        self._proj_cache: dict[bytes, int] = {}

    # ---------------------------------------------------------------- internals
    def _make_projector(self, view_ids: np.ndarray) -> int:
        """Return (cached) astra projector id for a given subset of views."""
        key = view_ids.tobytes()
        proj_id = self._proj_cache.get(key)
        if proj_id is not None:
            return proj_id

        angles = self.angles_all[view_ids]
        proj_geom = astra.create_proj_geom(
            "parallel", self.det_spacing, self.det_count, angles
        )
        proj_id = astra.create_projector(self.astra_proj_type, proj_geom, self._vol_geom)
        self._proj_cache[key] = proj_id
        return proj_id

    def set_roi_center(self, cx: float, cy: float) -> None:
        """Switch to an off-centre (eccentric) ROI of radius ``roi_radius_px``
        centred at ``(cx, cy)`` pixels relative to the image centre.

        The per-view detector window is obtained by forward-projecting the ROI
        disk and keeping the bins its rays hit -- this realises the truncation
        mask ``M`` of Eq. (1) directly, avoiding any detector sign-convention
        assumptions. ``cx = cy = 0`` reproduces the central truncation. In this
        mode forward/backward operate on full-width (``det_count``) masked
        sinograms.
        """
        cx, cy = float(cx), float(cy)
        c = self.image_size / 2.0
        yy, xx = np.mgrid[0:self.image_size, 0:self.image_size]
        disk = (((xx - (c + cx)) ** 2 + (yy - (c + cy)) ** 2)
                <= self.roi_radius_px ** 2).astype(np.float32)
        proj_id = self._make_projector(np.arange(self.num_views))
        sino_id, sino = astra.create_sino(disk, proj_id)
        try:
            full = sino.copy()
        finally:
            astra.data2d.delete(sino_id)
        self._ecc_mask = (full > 1e-3).astype(np.float32)
        self._ecc_center = (cx, cy)
        self._ecc = True

    def clear_cache(self) -> None:
        for pid in self._proj_cache.values():
            try:
                astra.projector.delete(pid)
            except Exception:
                pass
        self._proj_cache.clear()

    # ----------------------------------------------------------------- forward
    def forward(self, x: th.Tensor, view_ids=None) -> th.Tensor:
        """Forward projection followed by detector truncation.

        Args:
            x: image batch ``(B, 1, H, W)``.
            view_ids: subset of view indices (defaults to all views).

        Returns:
            truncated sinogram ``(B, 1, V, det_count_roi)``.
        """
        view_ids_np = _to_index_array(view_ids, self.num_views)
        proj_id = self._make_projector(view_ids_np)

        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(f"Expected (B,1,H,W), got {tuple(x.shape)}")
        if x.shape[-1] != self.image_size or x.shape[-2] != self.image_size:
            raise ValueError(
                f"Image side {self.image_size} expected, got {x.shape[-2:]}"
            )

        B = x.shape[0]
        x_np = x.detach().cpu().numpy().astype(np.float32)

        if self._ecc:
            mv = self._ecc_mask[view_ids_np]            # (V, det_count)
            out = np.empty((B, 1, view_ids_np.size, self.det_count), dtype=np.float32)
            for b in range(B):
                sino_id, sino = astra.create_sino(x_np[b, 0], proj_id)
                try:
                    out[b, 0] = sino * mv
                finally:
                    astra.data2d.delete(sino_id)
            return th.from_numpy(out).to(self.device).to(x.dtype)

        out = np.empty(
            (B, 1, view_ids_np.size, self.det_count_roi), dtype=np.float32
        )
        for b in range(B):
            sino_id, sino = astra.create_sino(x_np[b, 0], proj_id)
            try:
                out[b, 0] = sino[:, self._det_lo:self._det_hi]
            finally:
                astra.data2d.delete(sino_id)

        return th.from_numpy(out).to(self.device).to(x.dtype)

    # ----------------------------------------------------------------- adjoint
    def backward(self, p_trunc: th.Tensor, view_ids=None) -> th.Tensor:
        """Adjoint (backprojection) of the truncated forward operator.

        The truncated sinogram is zero-padded back to ``det_count`` before the
        backprojection (this is the mathematical adjoint of the truncation
        operator: select central bins -> insert into zeros).

        Args:
            p_trunc: ``(B, 1, V, det_count_roi)`` truncated sinogram.
            view_ids: subset of view indices used to build it.

        Returns:
            image batch ``(B, 1, H, W)``.
        """
        view_ids_np = _to_index_array(view_ids, self.num_views)
        proj_id = self._make_projector(view_ids_np)

        if p_trunc.ndim != 4 or p_trunc.shape[1] != 1:
            raise ValueError(f"Expected (B,1,V,Det), got {tuple(p_trunc.shape)}")
        exp_det = self.det_count if self._ecc else self.det_count_roi
        if p_trunc.shape[-1] != exp_det:
            raise ValueError(
                f"det dim {exp_det} expected, got {p_trunc.shape[-1]}"
            )
        if p_trunc.shape[-2] != view_ids_np.size:
            raise ValueError(
                f"V dim {view_ids_np.size} expected, got {p_trunc.shape[-2]}"
            )

        B = p_trunc.shape[0]
        p_np = p_trunc.detach().cpu().numpy().astype(np.float32)

        out = np.empty((B, 1, self.image_size, self.image_size), dtype=np.float32)
        if self._ecc:
            mv = self._ecc_mask[view_ids_np]            # (V, det_count)
            for b in range(B):
                rec_id, rec = astra.create_backprojection(
                    (p_np[b, 0] * mv).astype(np.float32), proj_id)
                try:
                    out[b, 0] = rec
                finally:
                    astra.data2d.delete(rec_id)
            return th.from_numpy(out).to(self.device).to(p_trunc.dtype)

        sino_pad = np.zeros((view_ids_np.size, self.det_count), dtype=np.float32)
        for b in range(B):
            sino_pad[:] = 0.0
            sino_pad[:, self._det_lo:self._det_hi] = p_np[b, 0]
            rec_id, rec = astra.create_backprojection(sino_pad, proj_id)
            try:
                out[b, 0] = rec
            finally:
                astra.data2d.delete(rec_id)

        return th.from_numpy(out).to(self.device).to(p_trunc.dtype)

    # -------------------------------------------------------------- FBP helper
    def fbp(self, p_trunc: th.Tensor, view_ids=None,
            filter_type: str = "ram-lak") -> th.Tensor:
        """Truncated FBP (zero-padded) as a quick ROI initialization.

        Truncated FBP suffers from cupping but is a reasonable warm-start for
        iterative methods.
        """
        view_ids_np = _to_index_array(view_ids, self.num_views)
        proj_id = self._make_projector(view_ids_np)

        B = p_trunc.shape[0]
        p_np = p_trunc.detach().cpu().numpy().astype(np.float32)

        out = np.empty((B, 1, self.image_size, self.image_size), dtype=np.float32)
        sino_pad = np.zeros((view_ids_np.size, self.det_count), dtype=np.float32)

        ecc_mv = self._ecc_mask[view_ids_np] if self._ecc else None
        for b in range(B):
            sino_pad[:] = 0.0
            if self._ecc:
                sino_pad[:] = p_np[b, 0] * ecc_mv
            else:
                sino_pad[:, self._det_lo:self._det_hi] = p_np[b, 0]

            rec_id = astra.data2d.create("-vol", self._vol_geom, 0.0)
            sino_id = astra.data2d.create("-sino", astra.projector.projection_geometry(proj_id), sino_pad)
            cfg = astra.astra_dict("FBP_CUDA" if self.astra_proj_type == "cuda" else "FBP")
            cfg["ReconstructionDataId"] = rec_id
            cfg["ProjectionDataId"] = sino_id
            cfg["ProjectorId"] = proj_id
            cfg["FilterType"] = filter_type
            alg_id = astra.algorithm.create(cfg)
            try:
                astra.algorithm.run(alg_id)
                out[b, 0] = astra.data2d.get(rec_id)
            finally:
                astra.algorithm.delete(alg_id)
                astra.data2d.delete(rec_id)
                astra.data2d.delete(sino_id)

        return th.from_numpy(out).to(self.device).to(p_trunc.dtype)


# --------------------------------------------------------------- ROI utilities
def make_roi_mask(image_size: int, roi_radius_px: int,
                  device: Union[str, th.device] = "cpu",
                  dtype: th.dtype = th.float32) -> th.Tensor:
    """Circular ROI mask of radius `roi_radius_px` (centred), shape (1,1,H,W)."""
    yy, xx = th.meshgrid(
        th.arange(image_size, device=device, dtype=dtype),
        th.arange(image_size, device=device, dtype=dtype),
        indexing="ij",
    )
    cy = cx = (image_size - 1) / 2.0
    r2 = (yy - cy) ** 2 + (xx - cx) ** 2
    mask = (r2 <= roi_radius_px ** 2).to(dtype)
    return mask.unsqueeze(0).unsqueeze(0)


def make_fov_mask(image_size: int, fov_radius_px: Optional[int] = None,
                  device: Union[str, th.device] = "cpu",
                  dtype: th.dtype = th.float32) -> th.Tensor:
    """Default scanner FoV mask (inscribed circle), shape (1,1,H,W)."""
    if fov_radius_px is None:
        fov_radius_px = image_size // 2
    return make_roi_mask(image_size, fov_radius_px, device=device, dtype=dtype)
