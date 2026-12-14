"""Dice / IoU of our ±100 G polarity regions against the public V4 masks.

The Dataverse V4 archives hold one HDF5 file per record at the native SHARP CEA size. Every file has
the thresholded polarity regions (`pos`, `neg`, `pos_neg`); `ropi`, `pil` and `convexhull` are present
only when V4 found such a region, so a missing dataset means an empty V4 mask. The check compares
the ±100 G polarity regions after the 14-px filter, and our θ=100 RoPI / MPIL / hull against V4's.
"""
from __future__ import annotations

import re

import h5py
import numpy as np
from scipy.ndimage import binary_dilation

from mtfsolarnet.resize import to_model_resolution
from mtfsolarnet.tiers import polarity_masks, remove_small_components

V4_FILENAME_PATTERN = re.compile(
    r"(?P<harpnum>\d+)/hmi\.sharp_cea_720s\.(?P=harpnum)\.(?P<timestamp>\d{8}_\d{6})_TAI\.magnetogram\.h5$")
V4_THRESHOLD_G = 100
POLARITIES = ("pos", "neg")
# V4 dataset name -> (our membership channel, report label); bit 1 of our membership is the ±100 G tier.
V4_MASKS = {"ropi": (0, "ropi"), "pil": (1, "mpil"), "convexhull": (2, "hull")}
TIER_100_BIT = 1
LINE_MASKS = ("pil",)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    total = a.sum() + b.sum()
    return 1.0 if total == 0 else float(2.0 * (a & b).sum() / total)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    union = (a | b).sum()
    return 1.0 if union == 0 else float((a & b).sum() / union)


def tolerant_dice(a: np.ndarray, b: np.ndarray) -> float:
    """Dice where a pixel counts as matched if the other mask has a pixel within one pixel (8-neighbourhood)
    of it; the boundary-F-score form, suited to thin lines."""
    a, b = a.astype(bool), b.astype(bool)
    total = a.sum() + b.sum()
    if total == 0:
        return 1.0
    near = np.ones((3, 3), bool)
    return float(((a & binary_dilation(b, near)).sum() + (b & binary_dilation(a, near)).sum()) / total)


def parse_v4_member(name: str) -> tuple[int, str] | None:
    """(HARPNUM, T_REC token) of a V4 archive member, or None for anything that is not a record file."""
    m = V4_FILENAME_PATTERN.search(name)
    if not m:
        return None
    return int(m["harpnum"]), m["timestamp"]


def load_v4_native(fileobj) -> dict[str, np.ndarray]:
    """The masks of one V4 record as bool arrays at their native pixel size: always `pos` and `neg`,
    plus whichever of `ropi`, `pil` and `convexhull` the file has."""
    with h5py.File(fileobj, "r") as f:
        return {kind: np.asarray(f[kind][()]) != 0 for kind in (*POLARITIES, *V4_MASKS) if kind in f}


def resample_v4(native: np.ndarray, line: bool = False) -> np.ndarray:
    """Pad and resample a native-resolution V4 mask to the model resolution.

    Areas are thresholded at 0.5. A 1-px line (`line=True`, the PIL) averages down to about 1/scale when
    downsampled, so it is thresholded at half of that instead, or it would vanish.
    """
    small, geometry = to_model_resolution(native.astype(np.float32))
    return small > (min(0.5, 0.5 / geometry.scale) if line else 0.5)


def our_polarity(raw: np.ndarray, threshold: int = V4_THRESHOLD_G) -> dict[str, np.ndarray]:
    """Our polarity regions from the stored model-resolution field, filtered exactly as the tier pipeline does."""
    pos, neg = polarity_masks(np.asarray(raw, dtype=np.float32), threshold)
    return {"pos": remove_small_components(pos), "neg": remove_small_components(neg)}


def compare_record(ours: dict[str, np.ndarray], v4: dict[str, np.ndarray], flip: bool = False) -> dict:
    """Dice/IoU per polarity and for their union; `flip=True` compares every V4 mask as `np.flipud` (row-order check)."""
    theirs = {k: np.flipud(v) if flip else v for k, v in v4.items()}
    out = {}
    for kind in POLARITIES:
        out[f"{kind}_dice"] = dice(ours[kind], theirs[kind])
        out[f"{kind}_iou"] = iou(ours[kind], theirs[kind])
    out["union_dice"] = dice(ours["pos"] | ours["neg"], theirs["pos"] | theirs["neg"])
    return out


def compare_masks(membership: np.ndarray, v4: dict[str, np.ndarray]) -> dict:
    """Our θ=100 RoPI / MPIL / hull against V4's.

    Dice and IoU are NaN when V4 has no such mask, so their medians describe records where V4 found one;
    `<label>_v4` and `<label>_ours` say whether each side has a non-empty mask. `mpil_dice_tol1` is the
    MPIL `tolerant_dice`, so a one-pixel offset between thin lines is not a miss.
    """
    out = {}
    for name, (channel, label) in V4_MASKS.items():
        mine = ((membership[channel] >> TIER_100_BIT) & 1).astype(bool)
        theirs = v4.get(name)
        present = theirs is not None and bool(theirs.any())
        out[f"{label}_v4"] = present
        out[f"{label}_ours"] = bool(mine.any())
        out[f"{label}_dice"] = dice(mine, theirs) if present else float("nan")
        out[f"{label}_iou"] = iou(mine, theirs) if present else float("nan")
        if name in LINE_MASKS:
            out[f"{label}_dice_tol1"] = tolerant_dice(mine, theirs) if present else float("nan")
    return out
