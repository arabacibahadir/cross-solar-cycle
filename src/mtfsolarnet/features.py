"""Descriptor features for the tabular and fusion models.

Per record the 4 x 16 tier descriptors are rescaled to original pixels (the tier images are resized by `scale`),
log1p-transformed where extensive, differenced between adjacent tiers and z-scored with train statistics.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mtfsolarnet.constants import THRESHOLDS_G
from mtfsolarnet.store import atomic_write_text

N_TIERS = len(THRESHOLDS_G)
N_DESCRIPTORS = 16
FEATURE_DIM = N_TIERS * N_DESCRIPTORS + (N_TIERS - 1) * N_DESCRIPTORS  # tiers + adjacent-tier differences = 112
STD_FLOOR = 1e-6

# Power of the pixel scale per extensive descriptor, indexed like DESCRIPTOR_NAMES[:6]:
# mpil_count (0), mpil_px (1), ropi_area_px (2), ropi_perimeter_px (3), ropi_unsigned_flux (2), mpil_unsigned_flux (1).
_SCALE_POWERS = np.array([0, 1, 2, 1, 2, 1])
_N_EXTENSIVE = len(_SCALE_POWERS)


def descriptor_features(desc: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """[N, 4, 16] descriptors and [N] pixel scales -> [N, 112] float32: tiers 1..4, then t1-t2, t2-t3, t3-t4."""
    desc = np.asarray(desc, np.float64)
    scale = np.asarray(scale, np.float64)
    if desc.ndim != 3 or desc.shape[1:] != (N_TIERS, N_DESCRIPTORS) or scale.shape != (desc.shape[0],):
        raise ValueError(f"expected descriptors [N, {N_TIERS}, {N_DESCRIPTORS}] and scale [N], got {desc.shape} and {scale.shape}")
    tiers = desc.copy()
    factors = scale[:, None, None] ** _SCALE_POWERS[None, None, :]
    tiers[:, :, :_N_EXTENSIVE] = np.log1p(tiers[:, :, :_N_EXTENSIVE] * factors)
    flat = tiers.reshape(len(desc), -1)
    diffs = (tiers[:, :-1] - tiers[:, 1:]).reshape(len(desc), -1)
    return np.concatenate([flat, diffs], axis=1).astype(np.float32)


@dataclass(frozen=True)
class FeatureStats:
    """Per-feature mean and standard deviation of the train set."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> FeatureStats:
        x = np.asarray(x, np.float64)
        return cls(mean=x.mean(axis=0), std=x.std(axis=0))

    def apply(self, x: np.ndarray) -> np.ndarray:
        """z-scores `x`; a feature whose train std is below the floor becomes 0."""
        live = self.std >= STD_FLOOR
        z = (np.asarray(x, np.float64) - self.mean) / np.where(live, self.std, 1.0)
        return np.where(live, z, 0.0).astype(np.float32)

    def save(self, path: str | Path) -> None:
        atomic_write_text(path, json.dumps({"mean": self.mean.tolist(), "std": self.std.tolist()}))

    @classmethod
    def load(cls, path: str | Path) -> FeatureStats:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(mean=np.array(data["mean"], np.float64), std=np.array(data["std"], np.float64))
