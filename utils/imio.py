"""PNG rendering of HU images (display window from ``config.DISPLAY_WINDOW``)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import DISPLAY_WINDOW


def crop_view(img, roi, view="roi", margin=6):
    """``view="roi"``: crop to the ROI bounding box and blank pixels outside the
    ROI disk. ``view="full"``: the whole field of view."""
    if view == "full" or roi is None:
        return img
    ys, xs = np.where(roi > 0)
    y0, y1 = max(ys.min() - margin, 0), min(ys.max() + 1 + margin, img.shape[0])
    x0, x1 = max(xs.min() - margin, 0), min(xs.max() + 1 + margin, img.shape[1])
    return np.where(roi > 0, img, DISPLAY_WINDOW[0])[y0:y1, x0:x1]


def save_png(path, img_hu, roi=None, view="roi", window=DISPLAY_WINDOW):
    """Write a grayscale PNG of an HU image (no axes, no borders)."""
    lo, hi = window
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    plt.imsave(path, crop_view(img_hu, roi, view), cmap="gray", vmin=lo, vmax=hi)
