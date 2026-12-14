"""Flatten the per-HARP shards of one split into memory-mapped arrays for the trainer.

Output directory layout (`PACK_FILES`): `membership.npy` uint8 [N,3,128,128], `raw.npy` float16 [N,128,128],
`descriptors.npy` float32 [N,4,16], `meta.csv` (row i describes index i of every array) and `pack.json` (counts and
the SHA-256 of the split's manifest rows, written last). Rows are sorted by (harpnum, t_rec).
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from mtfsolarnet import store
from mtfsolarnet.constants import IMAGE_SIZE
from mtfsolarnet.manifest import read_manifest

log = logging.getLogger(__name__)

PACK_FILES = ("membership.npy", "raw.npy", "descriptors.npy", "meta.csv", "pack.json")
SPLITS = ("train", "val", "test", "trainval")
META_COLUMNS = ("harpnum", "t_rec", "label_rank", "label_peak_flux", "noaa_num", "total_unsigned_flux",
                *store.GEOMETRY_FIELDS)
_N_BANDS = 3
_HASH_COLUMNS = ["harpnum", "t_rec", "label_rank"]


def _split_rows(root: Path, split: str) -> pd.DataFrame:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    rows = read_manifest(root / "manifest" / "records.csv")
    wanted = ("train", "val") if split == "trainval" else (split,)
    rows = rows[rows["split"].isin(wanted)]
    return rows.sort_values(["harpnum", "t_rec"], kind="stable").reset_index(drop=True)


def _digest(rows: pd.DataFrame) -> str:
    return hashlib.sha256(rows[_HASH_COLUMNS].to_csv(index=False).encode("utf-8")).hexdigest()


def _ordered_map(executor: ThreadPoolExecutor, fn: Callable, items: Iterable, window: int) -> Iterator:
    """Results of fn(item) in input order, with at most `window` calls submitted ahead of the consumer."""
    pending: deque[Future] = deque()
    try:
        for item in items:
            pending.append(executor.submit(fn, item))
            if len(pending) >= window:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        for future in pending:
            future.cancel()


def _read_stored(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _load_rows(job: tuple[Path, int, list[str]]) -> dict[str, np.ndarray]:
    root, harpnum, t_recs = job
    shard = store.load_harp(root, harpnum)
    position = {t: i for i, t in enumerate(shard["t_rec"].tolist())}
    try:
        index = np.array([position[t] for t in t_recs], dtype=np.int64)
    except KeyError as exc:
        raise RuntimeError(f"shard of HARP {harpnum} changed while packing: {exc} is gone") from exc
    keys = ("membership", "raw", "descriptors", "geometry", "total_unsigned_flux")
    return {key: shard[key][index] for key in keys}


def pack_split(root, split: str, out_dir, workers: int = 8) -> dict:
    """Pack `split` ('train', 'val', 'test' or 'trainval' = train + val) of the shards under `root` into `out_dir`.

    Pass 1 counts the manifest rows that have a finished record in their shard (index arrays only); rows without
    one are counted as missing. Pass 2 fills memory-mapped arrays, reading shards on `workers` threads but writing
    rows strictly in (harpnum, t_rec) order. The work is skipped when `out_dir` already holds a complete pack of
    the same manifest rows and the same counts. Returns {"records", "missing", "harps"}.
    """
    root, out_dir = Path(root), Path(out_dir)
    rows = _split_rows(root, split)
    digest = _digest(rows)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        groups = [(int(h), g) for h, g in rows.groupby("harpnum", sort=True)]
        indexes = list(executor.map(lambda item: store.read_index(root, item[0]), groups))
        plan = []  # (harpnum, kept manifest rows)
        for (harpnum, group), index in zip(groups, indexes):
            have = index[0] if index is not None else set()
            kept = group[group["t_rec"].isin(have)]
            if len(kept):
                plan.append((harpnum, kept))
        records = sum(len(kept) for _, kept in plan)
        counts = {"records": records, "missing": len(rows) - records, "harps": len(plan)}

        stored = _read_stored(out_dir / "pack.json")
        if (stored is not None and stored.get("manifest_sha256") == digest
                and {k: stored.get(k) for k in counts} == counts
                and all((out_dir / name).exists() for name in PACK_FILES)):
            log.info("pack %s already complete: %s", split, counts)
            return counts

        partial = out_dir.with_name(out_dir.name + ".partial")
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
        meta = _fill(root, plan, records, partial, executor, workers)

    meta.to_csv(partial / "meta.csv", index=False)
    store.atomic_write_text(partial / "pack.json", json.dumps({**counts, "split": split, "manifest_sha256": digest}))
    if out_dir.exists():
        shutil.rmtree(out_dir)
    partial.replace(out_dir)
    log.info("packed %s: %s", split, counts)
    return counts


def _fill(root: Path, plan: list, n: int, directory: Path, executor: ThreadPoolExecutor, workers: int) -> pd.DataFrame:
    shapes = {
        "membership": ((n, _N_BANDS, IMAGE_SIZE, IMAGE_SIZE), np.uint8),
        "raw": ((n, IMAGE_SIZE, IMAGE_SIZE), np.float16),
        "descriptors": ((n, 4, 16), np.float32),
    }
    if n == 0:  # a zero-byte file cannot be memory-mapped
        for name, (shape, dtype) in shapes.items():
            np.save(directory / f"{name}.npy", np.empty(shape, dtype))
        return pd.DataFrame({c: [] for c in META_COLUMNS})

    arrays = {name: np.lib.format.open_memmap(directory / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)
              for name, (shape, dtype) in shapes.items()}
    parts = []
    start = 0
    jobs = ((root, harpnum, kept["t_rec"].tolist()) for harpnum, kept in plan)
    for (harpnum, kept), loaded in zip(plan, _ordered_map(executor, _load_rows, jobs, 2 * workers)):
        stop = start + len(kept)
        for name, array in arrays.items():
            array[start:stop] = loaded[name]
        part = {
            "harpnum": kept["harpnum"].to_numpy(),
            "t_rec": kept["t_rec"].to_numpy(),
            "label_rank": kept["label_rank"].to_numpy(),
            "label_peak_flux": kept["label_peak_flux"].to_numpy(),
            "noaa_num": kept["noaa_num"].to_numpy(),
            "total_unsigned_flux": loaded["total_unsigned_flux"],
        }
        for column, name in enumerate(store.GEOMETRY_FIELDS):
            values = loaded["geometry"][:, column]
            part[name] = values if name == "scale" else values.astype(np.int64)
        parts.append(pd.DataFrame(part))
        start = stop
    for array in arrays.values():
        array.flush()
    return pd.concat(parts, ignore_index=True)[list(META_COLUMNS)]


def pack_digest(info: dict) -> str | None:
    """The digest identifying a pack's content: `manifest_sha256` of a real pack, else the SHA-256 of the
    canonical JSON of its `pack.json` (a synthetic pack records its generator settings there); None without one."""
    if not info:
        return None
    if "manifest_sha256" in info:
        return info["manifest_sha256"]
    return hashlib.sha256(json.dumps(info, sort_keys=True).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PackedSplit:
    """A packed split opened for reading: membership and raw are read-only memory maps; `info` is `pack.json`."""

    membership: np.ndarray
    raw: np.ndarray
    descriptors: np.ndarray
    meta: pd.DataFrame
    info: dict = field(default_factory=dict)

    @classmethod
    def open(cls, directory) -> PackedSplit:
        directory = Path(directory)
        missing = [name for name in PACK_FILES if not (directory / name).exists()]
        if missing:
            raise FileNotFoundError(f"{directory} is not a complete pack, missing {missing}")

        meta = pd.read_csv(directory / "meta.csv", dtype={"t_rec": str}, keep_default_na=False,
                           float_precision="round_trip")
        return cls(membership=np.load(directory / "membership.npy", mmap_mode="r"),
                   raw=np.load(directory / "raw.npy", mmap_mode="r"),
                   descriptors=np.load(directory / "descriptors.npy"), meta=meta,
                   info=json.loads((directory / "pack.json").read_text(encoding="utf-8")))

    def __len__(self) -> int:
        return len(self.meta)
