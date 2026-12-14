"""Threshold-parameterised MPIL mask pipeline.

All functions are pure. Masks are boolean arrays; the field is in Gauss.
NaN pixels are treated as 0 G.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from skimage.morphology import convex_hull_image, thin

from mtfsolarnet.constants import DILATION_SIZE, FLUX_KEEP_FRACTION, MIN_COMPONENT_PX, THRESHOLDS_G

CONNECTIVITY_8 = np.ones((3, 3), dtype=bool)


def _clean(field: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(field, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def polarity_masks(field: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    f = _clean(field)
    return f > threshold, f < -threshold


def remove_small_components(mask: np.ndarray, min_px: int = MIN_COMPONENT_PX) -> np.ndarray:
    labels, n = ndimage.label(mask, structure=CONNECTIVITY_8)
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = ndimage.sum(mask, labels, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, dtype=bool)
    keep[1:] = sizes >= min_px
    return keep[labels]


def dilate(mask: np.ndarray, size: int = DILATION_SIZE) -> np.ndarray:
    return ndimage.binary_dilation(mask, structure=np.ones((size, size), dtype=bool))


def region_of_polarity_inversion(field: np.ndarray, threshold: float) -> np.ndarray:
    pos, neg = polarity_masks(field, threshold)
    pos = dilate(remove_small_components(pos))
    neg = dilate(remove_small_components(neg))
    return pos & neg


def fill_gaps(mask: np.ndarray) -> np.ndarray:
    structure = np.ones((3, 3), dtype=bool)
    closed = ndimage.binary_erosion(ndimage.binary_dilation(mask, structure), structure, border_value=1)
    return ndimage.binary_fill_holes(closed)


def keep_flux_fraction(mask: np.ndarray, field: np.ndarray, fraction: float = FLUX_KEEP_FRACTION) -> np.ndarray:
    """Keep the strongest components until `fraction` of the unsigned flux inside `mask` is covered."""
    labels, n = ndimage.label(mask, structure=CONNECTIVITY_8)
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    flux = np.asarray(ndimage.sum(np.abs(_clean(field)), labels, index=np.arange(1, n + 1)))
    order = np.argsort(flux)[::-1]
    cumulative = np.cumsum(flux[order])
    total = cumulative[-1]
    if total <= 0:
        return mask.astype(bool)
    n_keep = int(np.searchsorted(cumulative, fraction * total, side="left")) + 1
    keep = np.zeros(n + 1, dtype=bool)
    keep[order[:n_keep] + 1] = True
    return keep[labels]


def polarity_inversion_line(ropi: np.ndarray) -> np.ndarray:
    if not ropi.any():
        return np.zeros_like(ropi, dtype=bool)
    return remove_small_components(thin(ropi))


def convex_hull(mpil: np.ndarray) -> np.ndarray:
    if not mpil.any():
        return np.zeros_like(mpil, dtype=bool)
    return convex_hull_image(mpil)


@dataclass(frozen=True)
class TierMasks:
    threshold: int
    ropi: np.ndarray
    mpil: np.ndarray
    hull: np.ndarray


def compute_tier(field: np.ndarray, threshold: int) -> TierMasks:
    f = _clean(field)
    ropi = keep_flux_fraction(fill_gaps(region_of_polarity_inversion(f, threshold)), f)
    mpil = polarity_inversion_line(ropi)
    return TierMasks(threshold=int(threshold), ropi=ropi, mpil=mpil, hull=convex_hull(mpil))


def compute_all_tiers(field: np.ndarray, thresholds: tuple[int, ...] = THRESHOLDS_G) -> list[TierMasks]:
    f = _clean(field)
    return [compute_tier(f, t) for t in thresholds]


def pack_membership(masks: list[np.ndarray]) -> np.ndarray:
    packed = np.zeros(masks[0].shape, dtype=np.uint8)
    for i, m in enumerate(masks):
        packed |= (m.astype(np.uint8) << i)
    return packed


def unpack_membership(packed: np.ndarray, n_tiers: int = len(THRESHOLDS_G)) -> list[np.ndarray]:
    return [((packed >> i) & 1).astype(bool) for i in range(n_tiers)]


def survival_map(packed: np.ndarray, n_tiers: int = len(THRESHOLDS_G)) -> np.ndarray:
    out = np.zeros(packed.shape, dtype=np.uint8)
    for i, m in enumerate(unpack_membership(packed, n_tiers), start=1):
        out[m] = i
    return out


def onset_map(packed: np.ndarray, n_tiers: int = len(THRESHOLDS_G)) -> np.ndarray:
    out = np.zeros(packed.shape, dtype=np.uint8)
    for i, m in reversed(list(enumerate(unpack_membership(packed, n_tiers), start=1))):
        out[m] = i
    return out


def band_masks(packed: np.ndarray, n_tiers: int = len(THRESHOLDS_G)) -> list[np.ndarray]:
    members = unpack_membership(packed, n_tiers)
    bands = []
    for b in range(n_tiers):
        above = members[b + 1] if b + 1 < n_tiers else np.zeros_like(members[b])
        bands.append(members[b] & ~above)
    return bands


def nonnested_fraction(packed: np.ndarray, n_tiers: int = len(THRESHOLDS_G)) -> float:
    occupied = packed > 0
    if not occupied.any():
        return 0.0
    onset = onset_map(packed, n_tiers).astype(np.int32)
    survival = survival_map(packed, n_tiers).astype(np.int32)
    low = np.maximum(onset - 1, 0)
    contiguous = ((1 << survival) - 1) & ~((1 << low) - 1)  # bits onset..survival
    nested = (packed.astype(np.int32) == contiguous) | ~occupied
    return float((~nested).sum() / occupied.sum())


def membership_stack(tiers: list[TierMasks]) -> np.ndarray:
    return np.stack([
        pack_membership([t.ropi for t in tiers]),
        pack_membership([t.mpil for t in tiers]),
        pack_membership([t.hull for t in tiers]),
    ])
