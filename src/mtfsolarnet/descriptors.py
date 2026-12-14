"""Scalar descriptors of one tier's masks."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.measure import moments_central, moments_hu, moments_normalized, perimeter

from mtfsolarnet.tiers import CONNECTIVITY_8, TierMasks, convex_hull

DESCRIPTOR_NAMES: tuple[str, ...] = (
    "mpil_count", "mpil_px", "ropi_area_px", "ropi_perimeter_px",
    "ropi_unsigned_flux", "mpil_unsigned_flux", "convexity_ratio",
    "ropi_bbox_ratio", "aspect_ratio",
    "hu_1", "hu_2", "hu_3", "hu_4", "hu_5", "hu_6", "hu_7",
)


def _aspect_ratio(mask: np.ndarray) -> float:
    ys, xs = np.nonzero(mask)
    if ys.size < 2:
        return 0.0
    cov = np.cov(np.stack([ys, xs]).astype(np.float64))
    eig = np.linalg.eigvalsh(cov)
    if eig[-1] <= 0:
        return 0.0
    return float(np.sqrt(max(eig[0], 0.0) / eig[-1]))


def _bbox_ratio(mask: np.ndarray, area: float) -> float:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return 0.0
    bbox_area = float((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))
    return area / bbox_area


def _hu(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.zeros(7, dtype=np.float32)
    hu = moments_hu(moments_normalized(moments_central(mask.astype(np.float64))))
    return np.nan_to_num(hu, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def tier_descriptors(field: np.ndarray, tier: TierMasks) -> np.ndarray:
    absb = np.abs(np.nan_to_num(np.asarray(field, dtype=np.float32), nan=0.0))
    ropi, mpil = tier.ropi, tier.mpil
    ropi_area = float(ropi.sum())
    ropi_hull_area = float(convex_hull(ropi).sum()) if ropi.any() else 0.0
    values = [
        float(ndimage.label(mpil, structure=CONNECTIVITY_8)[1]),
        float(mpil.sum()),
        ropi_area,
        float(perimeter(ropi)) if ropi.any() else 0.0,
        float(absb[ropi].sum()),
        float(absb[mpil].sum()),
        # Convexity of the RoPI region itself: area / area(convex_hull(ropi)), not tier.hull (hull of MPIL).
        ropi_area / ropi_hull_area if ropi_hull_area > 0 else 0.0,
        _bbox_ratio(ropi, ropi_area),
        _aspect_ratio(ropi),
        *_hu(ropi).tolist(),
    ]
    out = np.asarray(values, dtype=np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def all_tier_descriptors(field: np.ndarray, tier_list: list[TierMasks]) -> np.ndarray:
    return np.stack([tier_descriptors(field, t) for t in tier_list]).astype(np.float32)
