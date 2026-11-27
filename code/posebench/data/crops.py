"""Square object-centred crops with scale/shift jitter (simulates detector box noise)."""
from __future__ import annotations

import cv2
import numpy as np


def crop_box_from_bbox(bbox_xywh, pad_scale: float = 1.5, rng: np.random.Generator | None = None,
                       shift_frac: float = 0.0, scale_jitter: float = 0.0) -> np.ndarray:
    """Return [cx, cy, size] of a square crop around a (x, y, w, h) bbox.

    With rng and jitter > 0: centre shifted by U(-shift_frac, shift_frac) * size per axis and size scaled by
    U(1 - scale_jitter, 1 + scale_jitter).
    """
    x, y, w, h = [float(v) for v in bbox_xywh]
    cx, cy = x + w / 2.0, y + h / 2.0
    size = max(w, h) * pad_scale
    if rng is not None:
        cx += rng.uniform(-shift_frac, shift_frac) * size
        cy += rng.uniform(-shift_frac, shift_frac) * size
        size *= rng.uniform(1.0 - scale_jitter, 1.0 + scale_jitter)
    return np.array([cx, cy, max(size, 8.0)], dtype=np.float64)


def _affine(box: np.ndarray, out_size: int) -> np.ndarray:
    """2x3 affine matrix that scales the square box to out_size and moves its centre to the crop centre."""
    cx, cy, size = box
    s = out_size / size
    return np.array([[s, 0.0, out_size / 2.0 - s * cx], [0.0, s, out_size / 2.0 - s * cy]], dtype=np.float64)


def crop_image(img: np.ndarray, box: np.ndarray, out_size: int, interp: int) -> np.ndarray:
    """Crop+resize with zero padding outside the image. Use INTER_NEAREST for depth/masks so that no fake
    depth values are interpolated across holes or object boundaries."""
    return cv2.warpAffine(img, _affine(box, out_size), (out_size, out_size), flags=interp,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
