"""Pad-to-square and resample a SHARP patch to the model resolution."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skimage.transform import resize as sk_resize

from mtfsolarnet.constants import IMAGE_SIZE


@dataclass(frozen=True)
class PatchGeometry:
    height: int
    width: int
    pad_top: int
    pad_left: int
    scale: float  # original pixels per model pixel


def total_unsigned_flux(field: np.ndarray) -> float:
    """Return the sum of absolute field values in Gauss times pixels.

    NaN and +/-inf pixels are treated as 0 G, matching ``to_model_resolution``.
    """
    finite = np.nan_to_num(np.asarray(field, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return float(np.abs(finite).sum())


def to_model_resolution(field: np.ndarray, size: int = IMAGE_SIZE) -> tuple[np.ndarray, PatchGeometry]:
    """Pad a patch to a centred square and resample it to ``size`` x ``size``.

    NaN and +/-inf pixels are treated as 0 G before resampling. Sign is preserved.
    Anti-aliasing is applied only when downsampling.
    """
    f = np.nan_to_num(np.asarray(field, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    h, w = f.shape
    side = max(h, w)
    pad_top = (side - h) // 2
    pad_left = (side - w) // 2
    square = np.zeros((side, side), dtype=np.float32)
    square[pad_top:pad_top + h, pad_left:pad_left + w] = f
    out = sk_resize(square, (size, size), order=1, anti_aliasing=side > size, preserve_range=True)
    geometry = PatchGeometry(height=h, width=w, pad_top=pad_top, pad_left=pad_left, scale=side / size)
    return out.astype(np.float32), geometry
