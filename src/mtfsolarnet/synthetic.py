"""Synthetic planted-threshold fields.

A field holds n_sig signal bipoles (abutting flat-topped rectangles of opposite sign) strong enough to appear in
tier k* but never reaching tier k*+1, and n_dis distractor bipoles that reach every tier. The label is
1 iff n_sig >= 2, so the best ordinal cutoff is k*.
Fields go through the same tier pipeline as the real data and are written in the packed format of `pack`, so the
trainer reads them unchanged (`dataset: syn_band2` or `syn_band3`).

Generation is chunked: chunk c of band k draws its fields from `default_rng(seed + 100000 k + c)` and is written
atomically, so a killed run resumes at the first missing chunk, and the assembled packs do not depend on how often the run was interrupted.
"""
from __future__ import annotations

import json
import logging
import shutil
import zipfile
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import erf

from mtfsolarnet import store
from mtfsolarnet.constants import (
    DILATION_SIZE,
    FLUX_KEEP_FRACTION,
    IMAGE_SIZE,
    MIN_COMPONENT_PX,
    RAW_CLIP_G,
    THRESHOLDS_G,
)
from mtfsolarnet.descriptors import all_tier_descriptors
from mtfsolarnet.pack import META_COLUMNS, PACK_FILES
from mtfsolarnet.tiers import compute_all_tiers, membership_stack

log = logging.getLogger(__name__)

# Amplitudes of the signal bipoles per planted band k*: strictly above threshold k* and, with 3 sigma of noise,
# strictly below threshold k*+1 (thresholds are 1-indexed: tier k is THRESHOLDS_G[k - 1]).
SIGNAL_AMPLITUDE: dict[int, tuple[float, float]] = {2: (135.0, 215.0), 3: (300.0, 460.0)}
DISTRACTOR_AMPLITUDE = (600.0, 900.0)
NOISE_G = 10.0
MAX_SIGNAL_DIPOLES = 3
MAX_DISTRACTOR_DIPOLES = 3
# Bipole sizes in px: the length of the shared edge and the width of each rectangle across it. Signal bipoles are large
# and distractors small, so a weak signal keeps more than 5 % of the unsigned flux of the tier's RoPI components and
# survives the pipeline's 95 % flux cut.
SIGNAL_LENGTH_PX = (28.0, 42.0)
SIGNAL_WIDTH_PX = (7.0, 11.0)
DISTRACTOR_LENGTH_PX = (16.0, 22.0)
DISTRACTOR_WIDTH_PX = (5.0, 8.0)
EDGE_SIGMA_PX = 1.0                 # erf edge smoothing
CENTER_MARGIN_PX = 20               # a bipole centre keeps this distance from the image border
SEPARATION_MARGIN_PX = 6.0          # free gap between the extents of two bipoles (the masks are dilated by 4 px)
_PLACEMENT_TRIES = 200
_FIELD_TRIES = 1000

SYNTHETIC_T_REC = "2011.02.15_00:00:00_TAI"
POSITIVE_PEAK_FLUX = 1e-5      # an M1.0 flare, the weakest event of a positive sample
_N_BANDS = 3
_SPLITS = ("train", "val", "test")
_CHUNK_KEYS = ("membership", "raw", "descriptors", "label", "total_unsigned_flux")
_YY, _XX = np.mgrid[:IMAGE_SIZE, :IMAGE_SIZE].astype(np.float64)


def _box(t: np.ndarray, start: float, stop: float) -> np.ndarray:
    """1 on [start, stop], erf-smoothed over EDGE_SIGMA_PX at both ends."""
    scale = EDGE_SIGMA_PX * np.sqrt(2.0)
    return 0.5 * (erf((t - start) / scale) - erf((t - stop) / scale))


def flat_bipole(center, angle: float, length: float, width: float, amplitude: float) -> np.ndarray:
    """Two abutting flat-topped rectangles of opposite sign (+amplitude and -amplitude) sharing one long edge.

    The shared edge has `length` and runs through `center` at `angle`; each rectangle is `width` wide across it.
    """
    dy, dx = _YY - center[0], _XX - center[1]
    along = dy * np.sin(angle) + dx * np.cos(angle)
    across = -dy * np.cos(angle) + dx * np.sin(angle)
    return amplitude * _box(along, -length / 2, length / 2) * (_box(across, 0.0, width) - _box(across, -width, 0.0))


def _extent(length: float, width: float) -> float:
    """Radius of a circle around the centre that holds the bipole, edge smoothing included."""
    return float(np.hypot(length / 2, width)) + 3.0 * EDGE_SIGMA_PX


Bipole = tuple[np.ndarray, float, float, float]    # centre, angle, length, width


def _place_slots(rng: np.random.Generator) -> list[Bipole] | None:
    """The sizes and places of all MAX_SIGNAL_DIPOLES signal slots, then all MAX_DISTRACTOR_DIPOLES distractor slots,
    whose extents are at least SEPARATION_MARGIN_PX apart, or None when one of them finds no place within the retry
    cap. The draws per slot are the same whatever the field will hold."""
    placed: list[Bipole] = []
    for signal in [True] * MAX_SIGNAL_DIPOLES + [False] * MAX_DISTRACTOR_DIPOLES:
        lengths, widths = (SIGNAL_LENGTH_PX, SIGNAL_WIDTH_PX) if signal else (DISTRACTOR_LENGTH_PX, DISTRACTOR_WIDTH_PX)
        length, width = rng.uniform(*lengths), rng.uniform(*widths)
        radius = _extent(length, width)
        centers = rng.uniform(CENTER_MARGIN_PX, IMAGE_SIZE - CENTER_MARGIN_PX, size=(_PLACEMENT_TRIES, 2))
        angles = rng.uniform(0.0, 2.0 * np.pi, size=_PLACEMENT_TRIES)
        free = np.ones(_PLACEMENT_TRIES, dtype=bool)
        for c, _, l, w in placed:
            free &= np.hypot(*(centers - c).T) >= radius + _extent(l, w) + SEPARATION_MARGIN_PX
        if not free.any():
            return None
        first = int(np.argmax(free))
        placed.append((centers[first], float(angles[first]), length, width))
    return placed


def _draw_layout(rng: np.random.Generator, n_signal: int, n_distractor: int) -> list[Bipole]:
    """The bipoles of a field: the layout of all six slots, redrawn until it fits, cut to the first `n_signal` signal
    and the first `n_distractor` distractor slots (signal first)."""
    for _ in range(_FIELD_TRIES):
        slots = _place_slots(rng)
        if slots is not None:
            return slots[:n_signal] + slots[MAX_SIGNAL_DIPOLES: MAX_SIGNAL_DIPOLES + n_distractor]
    raise RuntimeError(f"no layout for the {MAX_SIGNAL_DIPOLES + MAX_DISTRACTOR_DIPOLES} bipole slots after "
                       f"{_FIELD_TRIES} tries")


def draw_field(rng: np.random.Generator, planted_band: int, n_signal: int | None = None,
               n_distractor: int | None = None) -> tuple[np.ndarray, list[Bipole], int]:
    """A field, the layout of its bipoles (signal ones first) and the number of signal bipoles.

    The counts are drawn as n_sig ~ U{0..3} and n_dis ~ U{1..3} unless given (probes and tests), independently of
    the layout. The layout of all six slots is drawn first and redrawn until it fits without overlaps; the field
    keeps its first n_sig signal slots and first n_dis distractor slots, so where and how large the distractors are
    carries no information on n_sig (and so none on the label).
    """
    low, high = SIGNAL_AMPLITUDE[planted_band]
    if n_signal is None:
        n_signal = int(rng.integers(0, MAX_SIGNAL_DIPOLES + 1))
    if n_distractor is None:
        n_distractor = int(rng.integers(1, MAX_DISTRACTOR_DIPOLES + 1))
    layout = _draw_layout(rng, n_signal, n_distractor)
    amplitudes = [rng.uniform(low, high) for _ in range(n_signal)]
    amplitudes += [rng.uniform(*DISTRACTOR_AMPLITUDE) for _ in range(n_distractor)]
    field = rng.normal(0.0, NOISE_G, size=(IMAGE_SIZE, IMAGE_SIZE))
    for (center, angle, length, width), amplitude in zip(layout, amplitudes):
        field += flat_bipole(center, angle, length, width, amplitude)
    return field.astype(np.float32), layout, n_signal


def synthetic_field(rng: np.random.Generator, planted_band: int, n_signal: int | None = None,
                    n_distractor: int | None = None) -> tuple[np.ndarray, int]:
    """One 128x128 field in Gauss (float32) and its label (1 iff it holds at least two signal bipoles)."""
    field, _, n_signal = draw_field(rng, planted_band, n_signal, n_distractor)
    return field, int(n_signal >= 2)


def _generator_info(planted_band: int) -> dict:
    """Every setting that shapes the fields or their masks; stored with chunks and packs to detect stale ones."""
    return {
        "signal": list(SIGNAL_AMPLITUDE[planted_band]), "distractor": list(DISTRACTOR_AMPLITUDE),
        "sizes": [SIGNAL_LENGTH_PX, SIGNAL_WIDTH_PX, DISTRACTOR_LENGTH_PX, DISTRACTOR_WIDTH_PX],
        "max_dipoles": [MAX_SIGNAL_DIPOLES, MAX_DISTRACTOR_DIPOLES], "noise": NOISE_G, "edge_sigma": EDGE_SIGMA_PX,
        "center_margin": CENTER_MARGIN_PX, "separation_margin": SEPARATION_MARGIN_PX,
        "thresholds": list(THRESHOLDS_G), "min_component_px": MIN_COMPONENT_PX, "flux_keep": FLUX_KEEP_FRACTION,
        "dilation": DILATION_SIZE,
    }


def _params(planted_band: int, seed: int, chunk_size: int, index: int, start: int, stop: int) -> str:
    return json.dumps({"planted_band": planted_band, "seed": seed, "chunk_size": chunk_size, "chunk": index,
                       "start": start, "stop": stop, **_generator_info(planted_band)})


def _chunk_path(chunk_dir: Path, index: int) -> Path:
    return chunk_dir / f"chunk_{index:03d}.npz"


def _chunk_shapes(n: int) -> dict[str, tuple[tuple[int, ...], np.dtype]]:
    return {"membership": ((n, _N_BANDS, IMAGE_SIZE, IMAGE_SIZE), np.dtype(np.uint8)),
            "raw": ((n, IMAGE_SIZE, IMAGE_SIZE), np.dtype(np.float16)),
            "descriptors": ((n, 4, 16), np.dtype(np.float32)), "label": ((n,), np.dtype(np.uint8)),
            "total_unsigned_flux": ((n,), np.dtype(np.float64))}


def _chunk_is_current(path: Path, params: str, n: int) -> bool:
    """True when the chunk was made with `params` and holds `n` samples of the expected shapes and dtypes.
    Shapes are read from the npy headers inside the zip, without decompressing the arrays."""
    try:
        with np.load(path) as z:
            if str(z["params"]) != params:
                return False
        with zipfile.ZipFile(path) as archive:
            for key, (shape, dtype) in _chunk_shapes(n).items():
                with archive.open(f"{key}.npy") as member:
                    version = np.lib.format.read_magic(member)
                    read_header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                                   else np.lib.format.read_array_header_2_0)
                    found_shape, _, found_dtype = read_header(member)
                if found_shape != shape or found_dtype != dtype:
                    return False
        return True
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return False


def _make_chunk(job: tuple[Path, int, int, int, int, int, int]) -> int:
    """Generate and atomically write one chunk; chunk c of band k draws from `default_rng(seed + 100000 k + c)`, so
    the datasets of two bands are independent."""
    chunk_dir, planted_band, seed, chunk_size, index, start, stop = job
    rng = np.random.default_rng(seed + 100000 * planted_band + index)
    n = stop - start
    membership = np.empty((n, _N_BANDS, IMAGE_SIZE, IMAGE_SIZE), np.uint8)
    raw = np.empty((n, IMAGE_SIZE, IMAGE_SIZE), np.float16)
    descriptors = np.empty((n, 4, 16), np.float32)
    label = np.empty(n, np.uint8)
    flux = np.empty(n, np.float64)
    for i in range(n):
        field, label[i] = synthetic_field(rng, planted_band)
        tiers = compute_all_tiers(field)
        membership[i] = membership_stack(tiers)
        descriptors[i] = all_tier_descriptors(field, tiers)
        raw[i] = np.clip(field, -RAW_CLIP_G, RAW_CLIP_G).astype(np.float16)  # as store.save_shard clips raw fields
        flux[i] = float(np.abs(field.astype(np.float64)).sum())
    arrays = dict(membership=membership, raw=raw, descriptors=descriptors, label=label, total_unsigned_flux=flux,
                  params=np.array(_params(planted_band, seed, chunk_size, index, start, stop)))
    store.atomic_write(_chunk_path(chunk_dir, index), lambda fh: np.savez_compressed(fh, **arrays))
    return index


def _split_bounds(split_sizes: tuple[int, int, int]) -> dict[str, tuple[int, int]]:
    edges = np.cumsum((0, *split_sizes))
    return {name: (int(edges[i]), int(edges[i + 1])) for i, name in enumerate(_SPLITS)}


def _meta_part(start: int, label: np.ndarray, flux: np.ndarray) -> pd.DataFrame:
    n = len(label)
    return pd.DataFrame({
        "harpnum": np.arange(start, start + n, dtype=np.int64),
        "t_rec": SYNTHETIC_T_REC,
        "label_rank": 2 * label.astype(np.int64),
        "label_peak_flux": np.where(label == 1, POSITIVE_PEAK_FLUX, 0.0),
        "noaa_num": np.ones(n, dtype=np.int64),
        "total_unsigned_flux": flux,
        "height": np.full(n, IMAGE_SIZE, dtype=np.int64),
        "width": np.full(n, IMAGE_SIZE, dtype=np.int64),
        "pad_top": np.zeros(n, dtype=np.int64),
        "pad_left": np.zeros(n, dtype=np.int64),
        "scale": np.ones(n, dtype=np.float64),
    })[list(META_COLUMNS)]


def _assemble(chunk_dir: Path, out_dir: Path, bounds: dict[str, tuple[int, int]], n_chunks: int, chunk_size: int,
              info: dict) -> None:
    """Fill the packed splits from the finished chunks, then move each into place (a killed run leaves `.partial`)."""
    shapes = {"membership": ((_N_BANDS, IMAGE_SIZE, IMAGE_SIZE), np.uint8),
              "raw": ((IMAGE_SIZE, IMAGE_SIZE), np.float16),
              "descriptors": ((4, 16), np.float32)}
    partial = {name: out_dir / f"{name}.partial" for name in bounds}
    arrays, parts = {}, {name: [] for name in bounds}
    for name, (start, stop) in bounds.items():
        shutil.rmtree(partial[name], ignore_errors=True)
        partial[name].mkdir(parents=True)
        arrays[name] = {key: np.lib.format.open_memmap(partial[name] / f"{key}.npy", mode="w+", dtype=dtype,
                                                       shape=(stop - start, *shape)) if stop > start
                        else np.empty((0, *shape), dtype) for key, (shape, dtype) in shapes.items()}
    for index in range(n_chunks):
        with np.load(_chunk_path(chunk_dir, index)) as z:
            chunk = {key: z[key] for key in _CHUNK_KEYS}
        first = index * chunk_size
        for name, (start, stop) in bounds.items():
            lo, hi = max(start, first), min(stop, first + len(chunk["label"]))
            if lo >= hi:
                continue
            source = slice(lo - first, hi - first)
            for key in shapes:
                arrays[name][key][lo - start: hi - start] = chunk[key][source]
            parts[name].append(_meta_part(lo, chunk["label"][source], chunk["total_unsigned_flux"][source]))
    for name, (start, stop) in bounds.items():
        for key, array in arrays[name].items():
            if stop > start:
                array.flush()
            else:
                np.save(partial[name] / f"{key}.npy", array)
        meta = pd.concat(parts[name], ignore_index=True) if parts[name] else _meta_part(0, np.empty(0), np.empty(0))
        meta.to_csv(partial[name] / "meta.csv", index=False)
        store.atomic_write_text(partial[name] / "pack.json",
                                json.dumps({**info, "split": name, "records": stop - start}, sort_keys=True))
        assert all((partial[name] / f).exists() for f in PACK_FILES)
    for name in bounds:
        target = out_dir / name
        if target.exists():
            shutil.rmtree(target)
        partial[name].replace(target)


def write_synthetic(out_dir, planted_band: int, n: int = 20000, seed: int = 20261016,
                    split_sizes: tuple[int, int, int] = (14000, 3000, 3000), chunk_size: int = 1000,
                    workers: int = 1) -> None:
    """Write `out_dir/{train,val,test}` (packed format) with `n` synthetic fields of planted band `planted_band`.

    Sample i is row i of the concatenation train, val, test; its `harpnum` is i, so every sample is its own window.
    Chunks (`out_dir/chunks/chunk_XXX.npz`) are written atomically and skipped when current; the chunks are
    deleted once the splits are assembled, and a finished `out_dir` is left alone on a rerun with the same arguments.
    `workers > 1` generates chunks in a process pool.
    """
    if planted_band not in SIGNAL_AMPLITUDE:
        raise ValueError(f"planted_band must be one of {sorted(SIGNAL_AMPLITUDE)}, got {planted_band}")
    if sum(split_sizes) != n or len(split_sizes) != len(_SPLITS):
        raise ValueError(f"split_sizes {tuple(split_sizes)} must have {len(_SPLITS)} entries summing to n = {n}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    out_dir = Path(out_dir)
    chunk_dir = out_dir / "chunks"
    bounds = _split_bounds(tuple(split_sizes))
    info = {"planted_band": planted_band, "n": n, "seed": seed, "chunk_size": chunk_size,
            "split_sizes": list(split_sizes), **_generator_info(planted_band)}
    info = json.loads(json.dumps(info))     # tuples become lists, as in the stored pack.json

    def finished(name: str) -> bool:
        try:
            stored = json.loads((out_dir / name / "pack.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return {k: stored.get(k) for k in info} == info and all((out_dir / name / f).exists() for f in PACK_FILES)

    if all(finished(name) for name in _SPLITS):
        log.info("synthetic band %d in %s already complete", planted_band, out_dir)
        shutil.rmtree(chunk_dir, ignore_errors=True)
        return

    n_chunks = -(-n // chunk_size)
    jobs = []
    for index in range(n_chunks):
        start, stop = index * chunk_size, min(n, (index + 1) * chunk_size)
        params = _params(planted_band, seed, chunk_size, index, start, stop)
        if not _chunk_is_current(_chunk_path(chunk_dir, index), params, stop - start):
            jobs.append((chunk_dir, planted_band, seed, chunk_size, index, start, stop))
    log.info("synthetic band %d: %d of %d chunks to generate", planted_band, len(jobs), n_chunks)
    if workers > 1 and len(jobs) > 1:
        with multiprocessing.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
            for index in pool.imap_unordered(_make_chunk, jobs):
                log.info("chunk %d of %d done", index + 1, n_chunks)
    else:
        for job in jobs:
            log.info("chunk %d of %d done", _make_chunk(job) + 1, n_chunks)

    out_dir.mkdir(parents=True, exist_ok=True)
    _assemble(chunk_dir, out_dir, bounds, n_chunks, chunk_size, info)
    shutil.rmtree(chunk_dir, ignore_errors=True)
    log.info("wrote synthetic band %d to %s", planted_band, out_dir)
