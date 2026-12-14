"""Atomic per-HARP storage: one compressed npz shard per HARP.

A shard holds every finished record of its HARP, stacked along axis 0 in T_REC
order, plus the records that failed permanently. Records missing from both are
still to do. The file system is the truth for 'done'.
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

import numpy as np

from mtfsolarnet.constants import IMAGE_SIZE, RAW_CLIP_G
from mtfsolarnet.resize import PatchGeometry

GEOMETRY_FIELDS = ("height", "width", "pad_top", "pad_left", "scale")
_INT_GEOMETRY_FIELDS = GEOMETRY_FIELDS[:4]


def shard_path(root: str | Path, harpnum: int) -> Path:
    return Path(root) / "shards" / f"{int(harpnum)}.npz"


def atomic_write(path: str | Path, writer) -> None:
    """Call `writer(fh)` on a binary temp file next to `path`, fsync it, then os.replace it onto `path`.

    Readers see either the previous file or the complete new one; on any error the temp file is removed.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with open(tmp, "wb") as fh:
            writer(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_text(path: str | Path, text: str) -> None:
    """Write `text` (UTF-8) to `path` via a fsynced temp file and os.replace, so readers never see a partial file."""
    atomic_write(path, lambda fh: fh.write(text.encode("utf-8")))


def _geometry_row(geometry: PatchGeometry | Mapping) -> list[float]:
    values = asdict(geometry) if isinstance(geometry, PatchGeometry) else geometry
    return [float(values[name]) for name in GEOMETRY_FIELDS]


def save_shard(root, harpnum: int, records: Mapping[str, Mapping], failures: Mapping[str, str]) -> None:
    """Write the complete shard of one HARP, replacing any previous one atomically.

    ``records`` maps T_REC to a payload as produced by ``process.process_field``;
    ``failures`` maps T_REC to its failure status. Raw fields are clipped to
    ±RAW_CLIP_G and stored as float16.
    """
    t_recs = sorted(records)
    n = len(t_recs)

    def stack(key, shape, dtype):
        out = np.empty((n, *shape), dtype)
        for i, t in enumerate(t_recs):
            out[i] = records[t][key]
        return out

    arrays = {
        "t_rec": np.array(t_recs, dtype=str),
        "membership": stack("membership", (3, IMAGE_SIZE, IMAGE_SIZE), np.uint8),
        "descriptors": stack("descriptors", (4, 16), np.float32),
        "raw": np.clip(stack("raw", (IMAGE_SIZE, IMAGE_SIZE), np.float32), -RAW_CLIP_G, RAW_CLIP_G).astype(np.float16),
        "geometry": np.array([_geometry_row(records[t]["geometry"]) for t in t_recs], np.float64).reshape(n, 5),
        "total_unsigned_flux": np.array([records[t]["total_unsigned_flux"] for t in t_recs], np.float64),
        "nonnested": np.array([records[t]["nonnested"] for t in t_recs], np.float64).reshape(n, 3),
        "failed_t_rec": np.array(sorted(failures), dtype=str),
        "failed_status": np.array([failures[t] for t in sorted(failures)], dtype=str),
    }
    atomic_write(shard_path(root, harpnum), lambda fh: np.savez_compressed(fh, **arrays))


def load_harp(root, harpnum: int) -> dict[str, np.ndarray]:
    """All arrays of one shard: t_rec, membership, descriptors, raw, geometry (columns GEOMETRY_FIELDS),
    total_unsigned_flux, nonnested, failed_t_rec and failed_status."""
    with np.load(shard_path(root, harpnum)) as z:
        return {key: z[key] for key in z.files}


def read_index(root, harpnum: int) -> tuple[set[str], dict[str, str]] | None:
    """The finished T_RECs and the permanent failures of a HARP, or None when it has no shard yet.

    Only the small index arrays are decompressed.
    """
    path = shard_path(root, harpnum)
    if not path.exists():
        return None
    with np.load(path) as z:
        failures = dict(zip(z["failed_t_rec"].tolist(), z["failed_status"].tolist()))
        return set(z["t_rec"].tolist()), failures


def _record_at(shard: Mapping[str, np.ndarray], i: int) -> dict:
    row = shard["geometry"][i]
    geometry = {name: (int(v) if name in _INT_GEOMETRY_FIELDS else float(v)) for name, v in zip(GEOMETRY_FIELDS, row)}
    return {
        "membership": shard["membership"][i],
        "descriptors": shard["descriptors"][i],
        "raw": shard["raw"][i],
        "geometry": geometry,
        "total_unsigned_flux": float(shard["total_unsigned_flux"][i]),
        "nonnested": [float(x) for x in shard["nonnested"][i]],
    }


def shard_records(shard: Mapping[str, np.ndarray]) -> dict[str, dict]:
    """Split a loaded shard back into per-record payloads keyed by T_REC (accepted by ``save_shard``)."""
    return {t: _record_at(shard, i) for i, t in enumerate(shard["t_rec"].tolist())}


def load_record(root, harpnum: int, t_rec: str) -> dict:
    """One record of a shard; raises KeyError when the shard does not hold `t_rec`."""
    shard = load_harp(root, harpnum)
    matches = np.flatnonzero(shard["t_rec"] == t_rec)
    if matches.size == 0:
        raise KeyError(f"HARP {harpnum} has no finished record at {t_rec}")
    return _record_at(shard, int(matches[0]))


def collect_failures(root) -> list[tuple[int, str, str]]:
    """(harpnum, t_rec, status) of every permanent failure across all shards, sorted by HARP and time."""
    rows = []
    for path in sorted((Path(root) / "shards").glob("*.npz"), key=lambda p: int(p.stem)):
        _, failures = read_index(root, int(path.stem))
        rows.extend((int(path.stem), t, failures[t]) for t in sorted(failures))
    return rows
