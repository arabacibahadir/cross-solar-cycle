"""GPU-resident split and model-input builders.

`DeviceSplit` copies one packed split to the training device once and gathers batches there, so no `DataLoader`
and no worker process is needed. `build_input` turns packed membership bits into the float tensors the models read.
"""
from __future__ import annotations

import logging
from typing import Literal

import numpy as np
import torch

from mtfsolarnet.constants import IMAGE_SIZE, RAW_CLIP_G, THRESHOLDS_G
from mtfsolarnet.features import FEATURE_DIM, FeatureStats, descriptor_features
from mtfsolarnet.pack import PackedSplit, pack_digest
from mtfsolarnet.windows import targets

log = logging.getLogger(__name__)

COPY_CHUNK_ROWS = 4096
GPU_MEMORY_FRACTION = 0.85
N_TIERS = len(THRESHOLDS_G)
_INPUT_KINDS = ("bands", "tiers", "concat")


def needs_pin_fallback(required: int, free: int) -> bool:
    """True when `required` bytes would take more than 85 % of `free` bytes of GPU memory."""
    return required > GPU_MEMORY_FRACTION * free


def _copy_rows(source: np.ndarray, target: torch.Tensor) -> None:
    """Copy `source` (e.g. a memory map) into the preallocated `target` in row chunks, never all at once."""
    for start in range(0, len(source), COPY_CHUNK_ROWS):
        stop = min(start + COPY_CHUNK_ROWS, len(source))
        target[start:stop].copy_(torch.from_numpy(np.array(source[start:stop])))


def _gather(table: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Rows of `table` at `index` (any shape; -1 = missing); missing rows are zeros. Returns [*index.shape, ...]."""
    present = index >= 0
    rows = table.index_select(0, index.clamp(min=0).flatten()).reshape(*index.shape, *table.shape[1:])
    return torch.where(present.reshape(*index.shape, *([1] * (table.dim() - 1))), rows, torch.zeros_like(rows))


class DeviceSplit:
    """One packed split held on `device` (or in host memory) with window gathering done where it is held.

    Holds `membership` uint8 [N,3,128,128] (None when `need_membership` is False: the tabular baselines read
    features and meta only, so the image store is never read), `raw` float16 [N,128,128] (None unless `need_raw`),
    z-scored `features` float32 [N,112], the `windows` int64 [S,T] and the per-sample targets.

    `placement` decides where they live: "device" always on `device`; "host" in ordinary pageable CPU memory
    (the fallback); "auto" on `device`, except on CUDA when the arrays need more than 85 % of the free GPU memory,
    where it falls back to host. `pin_fallback` reports whether the fallback is in use. In the fallback, `batch`
    gathers on the CPU, pins each gathered tensor (CUDA only) and moves it to `device` with `non_blocking=True`.
    The stores themselves are never pinned: page-locked allocations are rounded up by PyTorch's host allocator
    and would not make the pageable gather any faster.
    """

    def __init__(self, pack: PackedSplit, windows: np.ndarray, task: str, stats: FeatureStats, device: str,
                 frames: int = 1, need_raw: bool = False, need_seq: bool = False,
                 placement: Literal["auto", "device", "host"] = "auto", need_membership: bool = True):
        if placement not in ("auto", "device", "host"):
            raise ValueError(f"placement must be 'auto', 'device' or 'host', got {placement!r}")
        windows = np.asarray(windows, dtype=np.int64)
        if windows.ndim != 2:
            raise ValueError(f"windows must be [S, T], got shape {windows.shape}")
        if not 1 <= frames <= windows.shape[1]:
            raise ValueError(f"frames must be in 1..{windows.shape[1]}, got {frames}")
        self.device = torch.device(device)
        self.frames = frames
        self.need_raw = need_raw
        self.need_seq = need_seq
        self.need_membership = need_membership
        self.meta = pack.meta
        self.pack_digest = pack_digest(pack.info)   # provenance: which pack these rows came from
        n = len(pack)
        sample_targets = targets(pack.meta, windows[:, -1], task)

        required = ((n * 3 * IMAGE_SIZE * IMAGE_SIZE if need_membership else 0)
                    + (n * IMAGE_SIZE * IMAGE_SIZE * 2 if need_raw else 0)
                    + n * FEATURE_DIM * 4 + windows.nbytes + sample_targets.nbytes)
        if placement == "auto" and self.device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(self.device)
            self.pin_fallback = needs_pin_fallback(required, free)
            if self.pin_fallback:
                log.info("split needs %.2f GB but only %.2f GB of GPU memory is free (limit 85 %%); "
                         "keeping it in host memory", required / 1e9, free / 1e9)
        else:
            self.pin_fallback = placement == "host"
        log.info("split of %d rows (%.2f GB) placed in %s", n, required / 1e9,
                 "host memory" if self.pin_fallback else str(self.device))
        self._store = torch.device("cpu") if self.pin_fallback else self.device

        self.membership = None
        if need_membership:
            self.membership = torch.empty((n, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.uint8, device=self._store)
            _copy_rows(pack.membership, self.membership)
        self.raw = None
        if need_raw:
            self.raw = torch.empty((n, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.float16, device=self._store)
            _copy_rows(pack.raw, self.raw)
        self.features = self._build_features(pack, stats)
        self.windows = torch.tensor(windows, dtype=torch.int64, device=self._store)
        self.target = torch.tensor(sample_targets, device=self._store)

    def _build_features(self, pack: PackedSplit, stats: FeatureStats) -> torch.Tensor:
        n = len(pack)
        features = torch.empty((n, FEATURE_DIM), dtype=torch.float32, device=self._store)
        scale = pack.meta["scale"].to_numpy()
        for start in range(0, n, COPY_CHUNK_ROWS):
            stop = min(start + COPY_CHUNK_ROWS, n)
            z = stats.apply(descriptor_features(pack.descriptors[start:stop], scale[start:stop]))
            features[start:stop].copy_(torch.from_numpy(z))
        return features

    def __len__(self) -> int:
        return self.windows.shape[0]

    def _out(self, tensor: torch.Tensor) -> torch.Tensor:
        if not self.pin_fallback:
            return tensor
        if self.device.type == "cuda":
            tensor = tensor.pin_memory()
        return tensor.to(self.device, non_blocking=True)

    def batch(self, idx: torch.Tensor) -> dict[str, torch.Tensor]:
        """Gather the samples `idx` (int64 [B], indices into this split's windows) into a batch dict."""
        window = self.windows[idx.to(self._store)]                           # [B, T] meta rows, -1 = missing
        anchor = window[:, -1]
        out = {}
        if self.membership is not None:
            out["membership"] = self._out(_gather(self.membership, window[:, -self.frames:]))
        if self.raw is not None:
            out["raw"] = self._out(self.raw[anchor].to(torch.float32).unsqueeze(1) / RAW_CLIP_G)
        if self.need_seq:
            out["seq"] = self._out(_gather(self.features, window))
            out["valid"] = self._out(window >= 0)
        out["last_features"] = self._out(self.features[anchor])
        out["target"] = self._out(self.target[idx.to(self._store)])
        out["row"] = self._out(anchor)
        return out


def _bit(x: torch.Tensor, b: int) -> torch.Tensor:
    return torch.bitwise_and(x >> b, 1)


def build_input(kind: str, membership: torch.Tensor) -> torch.Tensor:
    """Float32 model input from packed membership uint8 [B,F,3,H,W] (bit b-1 set = pixel is in tier b).

    - `bands`: [B,4,3F,H,W]; band b = bit b-1 set and bit b clear (band 4 = bit 3).
    - `tiers`: [B,4,3F,H,W]; tier b = bit b-1.
    - `concat`: [B,12F,H,W]; the tiers stacked tier-major.
    - `tier1` .. `tier4`: [B,3F,H,W].

    Channels inside a tier are frame-major: frame 0's (RoPI, MPIL, CH) first.
    """
    b, f, c, h, w = membership.shape
    single = int(kind[4:]) if kind.startswith("tier") and kind[4:].isdigit() else None
    if kind not in _INPUT_KINDS and (single is None or not 1 <= single <= N_TIERS):
        raise ValueError(f"unknown input kind {kind!r}; expected one of {_INPUT_KINDS} or tier1..tier{N_TIERS}")
    if kind == "bands":
        planes = [torch.bitwise_and(_bit(membership, k), 1 - _bit(membership, k + 1)) if k < N_TIERS - 1
                  else _bit(membership, k) for k in range(N_TIERS)]
    else:
        planes = [_bit(membership, k) for k in range(N_TIERS)]
    if single is not None:
        return planes[single - 1].reshape(b, f * c, h, w).float()
    stacked = torch.stack(planes, dim=1).reshape(b, N_TIERS, f * c, h, w).float()
    return stacked.reshape(b, N_TIERS * f * c, h, w) if kind == "concat" else stacked
