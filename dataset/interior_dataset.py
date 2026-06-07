"""Dataset for conditional interior CT reconstruction training.

Each sample returns:
    x_target : (1, H, W)  — full-quality CT slice in [-1, 1]
    x_cond   : (1, H, W)  — SART reconstruction from truncated sinogram in [-1, 1]

The network receives `cat(x_noisy, x_cond)` as input (in_channels=2) and learns
to denoise `x_noisy` given the conditioning `x_cond`.

Data format on disk (one .npz per slice):
    data['ndct']  : (H, W) float32 — full-dose CT in HU (e.g. [-1024, 3000])
    data['x_cond']: (H, W) float32 — SART reconstruction of truncated measurement, in HU

Preprocessing:
    HU -> divide by 2000 -> *2-1 -> clamp [-1, 1]   (same as original MayoDataset)
"""

import glob
import os

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from .augment import AugmentPipe


def augment_defaults():
    return dict(
        xflip=1, yflip=1, rotate_int=1, translate_int=1, scale=1,
        rotate_frac=0, aniso=0, translate_frac=0,
        brightness=0, contrast=0, lumaflip=0, hue=0, saturation=0,
    )


def _hu_to_pix(arr):
    """HU float32 -> [-1, 1] float32 (same mapping as original MayoDataset)."""
    return np.clip(arr.astype(np.float32) / 2000.0 * 2.0 - 1.0, -1.0, 1.0)


class InteriorDataset(Dataset):
    """Paired (target, condition) dataset for conditional PFGM training.

    Directory structure (recursive search):
        root/**/*.npz   with keys 'ndct' and 'x_cond'
    """

    def __init__(self, root, split="train", **augment_kwargs):
        self.files = sorted(glob.glob(os.path.join(root, "**", "*.npz"), recursive=True))
        if not self.files:
            raise FileNotFoundError(f"No .npz files found under {root}")
        self.split = split
        self.augmenter = AugmentPipe(**augment_kwargs)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        x_target = _hu_to_pix(data["ndct"])            # (H, W)
        x_cond   = _hu_to_pix(data["x_cond"])          # (H, W)

        x_target = torch.from_numpy(x_target).unsqueeze(0)  # (1,H,W)
        x_cond   = torch.from_numpy(x_cond).unsqueeze(0)

        if self.split == "train":
            x_target, x_cond = self.augmenter(
                x_target.unsqueeze(0), x_cond.unsqueeze(0)
            )
            x_target = x_target.squeeze(0)
            x_cond = x_cond.squeeze(0)

        return x_target, {"x_prime": x_cond}
