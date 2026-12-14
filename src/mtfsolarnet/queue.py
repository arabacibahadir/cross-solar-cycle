"""Experiment queue: the pending runs in dependency order, the split data they read, and running
them within a time budget across Colab sessions.

Every run is resumable (`train_run` checkpoints each epoch), so rerunning the queue skips finished runs and resumes
an unfinished one. The queue's deadline is passed into `train_run`, which stops cleanly after the epoch that
crosses it, so a session never loses more than the epoch in progress when Colab disconnects.
Dependencies: "B5" means seeds 1 and 2 of the best seed-0 `B5_t*` candidate, and A9 seed s waits for
`A5_s{s}` and `B7_s{s}`.
"""
from __future__ import annotations

import gc
import json
import logging
import math
import shutil
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from mtfsolarnet.config import ExperimentConfig, load_config
from mtfsolarnet.data import DeviceSplit
from mtfsolarnet.features import FeatureStats, descriptor_features
from mtfsolarnet.models import model_needs
from mtfsolarnet.models.mtf import CONFIGS_DIR
from mtfsolarnet.pack import PackedSplit
from mtfsolarnet.runs import RunPaths, is_done, run_id
from mtfsolarnet.tabular import run_tabular
from mtfsolarnet.train import SplitData, prune_to_best, train_run
from mtfsolarnet.windows import build_windows, harp_folds

log = logging.getLogger(__name__)

QUEUE_ORDER: tuple[str, ...] = ("B1", "B2", "B8", "B3", "B7", "B4", "B5_t1", "B5_t3", "B5_t4", "B5", "B6",
                                "A1", "A2", "A3", "A4", "A5", "A8", "A6", "A7", "A9")
B5 = "B5"
B5_CANDIDATES = ("B5_t1", "B5_t3", "B5_t4")
B5_WINNER_SEEDS = (1, 2)
ALL_SEEDS = (0, 1, 2)
CV_CONFIGS = ("A5", "B7")
CV_SEED = 0
CV_FOLDS = 5
DEFAULT_EPOCH_SECONDS = 3600.0
BUDGET_FACTOR = 1.2
LOW_DISK_BYTES = 5 * 10**9
STATUSES = ("done", "stopped", "skipped", "failed")

Entry = tuple[str, int] | tuple[str, int, int]   # (name, seed) of a main run, (name, seed, fold) of a CV fold


def config_by_name(name: str) -> ExperimentConfig:
    return load_config(CONFIGS_DIR / f"{name}.yaml")


def _run_paths(root, cfg: ExperimentConfig, seed: int, fold: int | None = None) -> RunPaths:
    return RunPaths(root, run_id(cfg, seed, fold))


def _final(paths: RunPaths) -> dict:
    return json.loads(paths.final.read_text(encoding="utf-8"))


def _finite_or(value, default: float) -> float:
    value = float(value)
    return value if math.isfinite(value) else default


def resolve_b5(root) -> str | None:
    """The `B5_t*` candidate with the highest seed-0 val TSS, or None while any candidate is unfinished.

    A tie goes to the first candidate in `B5_CANDIDATES` order; a NaN val TSS ranks last.
    """
    scores = {}
    for name in B5_CANDIDATES:
        paths = _run_paths(root, config_by_name(name), 0)
        if not is_done(paths):
            return None
        scores[name] = _finite_or(_final(paths)["val"]["tss"], -math.inf)
    return max(B5_CANDIDATES, key=lambda name: scores[name])


def _check_names(names: Sequence[str]) -> None:
    unknown = [n for n in names if n != B5 and not (CONFIGS_DIR / f"{n}.yaml").exists()]
    if unknown:
        raise ValueError(f"unknown config name(s) {', '.join(unknown)}; expected names of {CONFIGS_DIR}/*.yaml "
                         f"or {B5!r}")


def _unfinished_a9_sources(root, cfg: ExperimentConfig, seed: int) -> list[str]:
    return [paths.run_id for paths in (_run_paths(root, config_by_name(source), seed)
                                       for source in cfg.init_from.values()) if not is_done(paths)]


def pending_runs(root, names: Sequence[str], seeds: Sequence[int] | None = None,
                 folds: int | None = None) -> list[Entry]:
    """The unfinished runs of `names`, in order, whose dependencies are done.

    Each config contributes its seeds (restricted to `seeds` when given). "B5" contributes seeds 1 and 2 of the
    `resolve_b5` winner, and nothing while the candidates are unfinished. A late-fusion config (A9) seed s waits
    until its `init_from` sources' seed-s runs are done. With `folds = n` every name must be one of `CV_CONFIGS`,
    and each also contributes `(name, CV_SEED, k)` for k < n. The runs left out because a dependency is
    unfinished are `blocked_runs`.
    """
    return _scan(root, names, seeds, folds)[0]


def blocked_runs(root, names: Sequence[str], seeds: Sequence[int] | None = None,
                 folds: int | None = None) -> list[tuple[str, list[str]]]:
    """(run id, the unfinished run ids it waits for) of every unfinished run of `names` that `pending_runs` leaves
    out because a dependency is unfinished: B5's winner seeds while a candidate is unfinished (run ids `B5_s1`,
    `B5_s2`, since the winner is not known yet) and A9 seeds whose A5 or B7 run of the same seed is unfinished."""
    return _scan(root, names, seeds, folds)[1]


def _scan(root, names: Sequence[str], seeds: Sequence[int] | None,
          folds: int | None) -> tuple[list[Entry], list[tuple[str, list[str]]]]:
    names = list(dict.fromkeys(names))
    _check_names(names)
    if folds is not None:
        if not 1 <= folds <= CV_FOLDS:
            raise ValueError(f"folds must be in 1..{CV_FOLDS}, got {folds}")
        outside = [n for n in names if n not in CV_CONFIGS]
        if outside:
            raise ValueError(f"cross-validation runs only for {', '.join(CV_CONFIGS)}; not for {', '.join(outside)}")
    seed_filter = None if seeds is None else set(seeds)

    def wanted(seed: int) -> bool:
        return seed_filter is None or seed in seed_filter

    pending: list[Entry] = []
    blocked: list[tuple[str, list[str]]] = []
    for name in names:
        if name == B5:
            winner = resolve_b5(root)
            if winner is None:
                waits = [paths.run_id for paths in (_run_paths(root, config_by_name(c), 0) for c in B5_CANDIDATES)
                         if not is_done(paths)]
                blocked.extend((f"{B5}_s{seed}", waits) for seed in B5_WINNER_SEEDS if wanted(seed))
                continue
            cfg, config_seeds = config_by_name(winner), B5_WINNER_SEEDS
        else:
            cfg = config_by_name(name)
            config_seeds = cfg.seeds
        for seed in config_seeds:
            paths = _run_paths(root, cfg, seed)
            if not wanted(seed) or is_done(paths):
                continue
            waits = _unfinished_a9_sources(root, cfg, seed) if cfg.fusion == "late" else []
            if waits:
                blocked.append((paths.run_id, waits))
                continue
            pending.append((cfg.name, seed))
        if folds is not None and wanted(CV_SEED):
            pending.extend((cfg.name, CV_SEED, k) for k in range(folds)
                           if not is_done(_run_paths(root, cfg, CV_SEED, k)))
    return pending, blocked


def queue_names(only: Sequence[str] | None, device: str) -> list[str]:
    """The config names a queue runs: `only` or `QUEUE_ORDER`. On the CPU only tabular configs run: the tabular
    subset of `QUEUE_ORDER`, or, when `only` names a neural config, a ValueError that names every one."""
    names = list(QUEUE_ORDER if only is None else only)
    _check_names(names)
    if device != "cpu":
        return names

    def neural(name: str) -> bool:
        return name == B5 or config_by_name(name).kind == "neural"

    if only is not None and any(neural(n) for n in names):
        raise ValueError(f"neural config(s) {', '.join(n for n in names if neural(n))} cannot run on the CPU; "
                         "run them on a GPU runtime or leave them out of --only")
    return [n for n in names if not neural(n)]


# ---------------------------------------------------------------- split data


class _Rows:
    """Rows `rows` (sorted) of a memory-mapped array, read lazily, so a CV subset is never materialised whole."""

    def __init__(self, source: np.ndarray, rows: np.ndarray):
        self.source, self.rows = source, rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, key):
        return self.source[self.rows[key]]


def _row_subset(pack: PackedSplit, rows: np.ndarray) -> PackedSplit:
    return PackedSplit(membership=_Rows(pack.membership, rows), raw=_Rows(pack.raw, rows),
                       descriptors=pack.descriptors[rows], meta=pack.meta.iloc[rows].reset_index(drop=True),
                       info=pack.info)


def split_needs(cfg: ExperimentConfig) -> dict:
    """`DeviceSplit` arguments of a config: `model_needs` for a neural config; features and meta only for a
    tabular one (no membership, raw or descriptor sequences)."""
    if cfg.kind == "tabular":
        return {"frames": 1, "need_raw": False, "need_seq": False, "need_membership": False}
    return {**model_needs(cfg), "need_membership": True}


def _device_split(cfg: ExperimentConfig, pack: PackedSplit, stats: FeatureStats, device: str,
                  placement: str = "auto") -> DeviceSplit:
    return DeviceSplit(pack, build_windows(pack.meta, cfg.window, cfg.min_valid), cfg.task, stats, device,
                       placement=placement, **split_needs(cfg))


def _fit_stats(pack: PackedSplit) -> FeatureStats:
    return FeatureStats.fit(descriptor_features(pack.descriptors, pack.meta["scale"].to_numpy()))


def load_split_data(cfg: ExperimentConfig, cache: Path, fold: int | None = None, device: str = "cuda",
                    placement: str = "auto") -> SplitData:
    """Train and val of `cfg` on `device`, and a builder of its test split; `placement` is `DeviceSplit`'s.

    Real data reads `cache/{train,val,test}` with the train statistics of `cache/feature_stats.json`; synthetic
    data reads `cache/syn_band{k}/{train,val,test}` and fits its statistics on its own train split.
    With `fold = k` (real data only) the splits come from `cache/trainval`, grouped by HARP with `harp_folds`:
    fold k is test, fold (k+1) mod 5 is val and the other three are train; the train-year statistics stay in use.
    Windows are built on each subset's own rows, so no subset is held on the device more than once.
    """
    cache = Path(cache)
    if fold is None:
        base = cache if cfg.dataset == "real" else cache / cfg.dataset
        train = PackedSplit.open(base / "train")
        stats = FeatureStats.load(cache / "feature_stats.json") if cfg.dataset == "real" else _fit_stats(train)
        return SplitData(train=_device_split(cfg, train, stats, device, placement),
                         val=_device_split(cfg, PackedSplit.open(base / "val"), stats, device, placement),
                         test=lambda: _device_split(cfg, PackedSplit.open(base / "test"), stats, device, placement))

    if cfg.dataset != "real":
        raise ValueError(f"cross-validation folds need real data; config '{cfg.name}' uses {cfg.dataset!r}")
    if not 0 <= fold < CV_FOLDS:
        raise ValueError(f"fold must be in 0..{CV_FOLDS - 1}, got {fold}")
    pack = PackedSplit.open(cache / "trainval")
    stats = FeatureStats.load(cache / "feature_stats.json")
    harps = pack.meta["harpnum"].to_numpy()
    folds = harp_folds(harps, k=CV_FOLDS)
    row_fold = np.array([folds[int(h)] for h in harps], dtype=np.int64)

    def subset(mask: np.ndarray) -> DeviceSplit:
        return _device_split(cfg, _row_subset(pack, np.flatnonzero(mask)), stats, device, placement)

    test_fold, val_fold = fold, (fold + 1) % CV_FOLDS
    return SplitData(train=subset((row_fold != test_fold) & (row_fold != val_fold)),
                     val=subset(row_fold == val_fold),
                     test=lambda: subset(row_fold == test_fold))


def data_key(cfg: ExperimentConfig, fold: int | None, placement: str = "auto") -> tuple:
    """Configs with equal keys read identical split data (plus the window settings that shape it,
    whether the membership store is loaded and the `DeviceSplit` placement)."""
    needs = split_needs(cfg)
    return (cfg.dataset, cfg.task, needs["frames"], needs["need_raw"], needs["need_seq"], fold,
            cfg.window, cfg.min_valid, needs["need_membership"], placement)


# ---------------------------------------------------------------- running


def a9_init_paths(cfg: ExperimentConfig, root, seed: int) -> dict[str, Path]:
    """Best checkpoints of the same-seed `init_from` source runs: `epoch_{best_epoch:02d}.pt`."""
    found = {}
    for key, source in cfg.init_from.items():
        paths = _run_paths(root, config_by_name(source), seed)
        if not is_done(paths):
            raise FileNotFoundError(f"{cfg.name} seed {seed} starts from {paths.run_id}, which is not finished "
                                    f"({paths.final} is missing)")
        checkpoint = paths.checkpoint_dir / f"epoch_{_final(paths)['best_epoch']:02d}.pt"
        if not checkpoint.exists():
            raise FileNotFoundError(f"{cfg.name} seed {seed} needs {checkpoint}, the best checkpoint of "
                                    f"{paths.run_id}, which is missing. If Drive is still syncing, wait and rerun; "
                                    f"otherwise delete {paths.run_dir} and {paths.checkpoint_dir} so the queue "
                                    f"redoes {paths.run_id}")
        found[key] = checkpoint
    return found


def execute_run(cfg: ExperimentConfig, seed: int, root, data: SplitData, device: str, fold: int | None = None,
                deadline: float | None = None, compile: bool | None = None) -> str:
    """Run one config and seed on prepared data; return "done", or "stopped" past `deadline` (Unix time).
    `compile` is `train_run`'s (None: `torch.compile` on CUDA only)."""
    paths = _run_paths(root, cfg, seed, fold)
    if cfg.kind == "tabular":
        return run_tabular(cfg, seed, data, paths)
    # a run with final.json but a lost prediction CSV is only predicted again from its own best checkpoint
    init_paths = a9_init_paths(cfg, root, seed) if cfg.fusion == "late" and not paths.final.exists() else None
    return train_run(cfg, seed, data, paths, device, deadline=deadline, init_paths=init_paths, compile=compile)


def run_experiment(cfg: ExperimentConfig, seed: int, root, cache, fold: int | None = None, device: str = "cuda",
                   deadline: float | None = None, placement: str = "auto", compile: bool | None = None) -> str:
    """Build the data of one run and run it; return "done" or "stopped". A done run is only pruned to its best
    checkpoint."""
    paths = _run_paths(root, cfg, seed, fold)
    if is_done(paths):
        prune_to_best(paths)
        return "done"
    return execute_run(cfg, seed, root, load_split_data(cfg, cache, fold, device, placement), device, fold=fold,
                       deadline=deadline, compile=compile)


def _epoch_records(paths: RunPaths) -> list[dict]:
    if not paths.metrics.exists():
        return []
    records = []
    for line in paths.metrics.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:   # a torn last line of a killed session
            continue
    return records


def _config_runs(root, cfg: ExperimentConfig) -> list[RunPaths]:
    runs = [_run_paths(root, cfg, seed) for seed in sorted(set(ALL_SEEDS) | set(cfg.seeds))]
    if cfg.name in CV_CONFIGS:
        runs += [_run_paths(root, cfg, CV_SEED, k) for k in range(CV_FOLDS)]
    return runs


def _recorded_epoch_seconds(root, cfg: ExperimentConfig) -> list[float]:
    return [float(r["seconds"]) for paths in _config_runs(root, cfg) for r in _epoch_records(paths) if "seconds" in r]


def epoch_seconds(root, name: str) -> float:
    """Mean seconds per epoch over the epoch records of the config's own runs, finished or not, or 1 h when it
    has none (an interrupted first run already gives the time of its epochs).

    Other configs' runs never count: a smoke run or a small model would understate a large model's epoch.
    """
    own = _recorded_epoch_seconds(root, config_by_name(name))
    return float(np.mean(own)) if own else DEFAULT_EPOCH_SECONDS


def prune_done_runs(root) -> None:
    """Prune every done run of every config in `configs/` to its best checkpoint (idempotent)."""
    for path in sorted(CONFIGS_DIR.glob("*.yaml")):
        for paths in _config_runs(root, load_config(path)):
            prune_to_best(paths)


@dataclass
class _DataCache:
    """The one split data the queue keeps loaded; a different key frees it before loading the next."""

    key: tuple | None = None
    data: SplitData | None = None

    def get(self, cfg: ExperimentConfig, cache: Path, fold: int | None, device: str,
            placement: str = "auto") -> SplitData:
        key = data_key(cfg, fold, placement)
        if key != self.key:
            self.clear()
            self.data = load_split_data(cfg, cache, fold, device, placement)
            self.key = key
        return self.data

    def clear(self) -> None:
        self.key, self.data = None, None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _log_line(root, text: str) -> str:
    """Append `<UTC time> <text>` to `<root>/reports/queue.log` and print it."""
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {text}"
    report = Path(root) / "reports" / "queue.log"
    report.parent.mkdir(parents=True, exist_ok=True)
    with open(report, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    print(line, flush=True)
    return line


def _log_disk_free(root) -> None:
    """One queue.log line with the free bytes of the root's file system, plus a WARNING line below 5 GB.

    Pruned checkpoints go to Drive's Trash and still count against the quota until it is emptied."""
    Path(root).mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free
    _log_line(root, f"disk_free_bytes={free} ({free / 1e9:.1f} GB) at {root}")
    if free < LOW_DISK_BYTES:
        _log_line(root, f"WARNING only {free / 1e9:.1f} GB free at {root} (below {LOW_DISK_BYTES / 1e9:.0f} GB); "
                        "empty Drive's Trash or free space before checkpoints fail to write")


def cuda_memory_note(device: str) -> str:
    """`cuda_alloc_mb=... cuda_reserved_mb=...` (memory now held by tensors and by the caching allocator) on CUDA;
    "" elsewhere."""
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        return ""
    return (f"cuda_alloc_mb={torch.cuda.memory_allocated() / 2**20:.0f} "
            f"cuda_reserved_mb={torch.cuda.memory_reserved() / 2**20:.0f}")


def _summary(root, paths: RunPaths, status: str, seconds: float, note: str = "", device: str = "cpu") -> str:
    line = f"{paths.run_id} {status} {seconds:.0f}s"
    if status == "done":
        final = _final(paths)
        line += f" val_tss={final['val']['tss']:.4f} test_tss={final['test']['tss']:.4f}"
    if note:
        line += f" {note}"
    if status in ("done", "stopped", "failed") and (memory := cuda_memory_note(device)):
        line += f" {memory}"
    return _log_line(root, line)


def run_queue(root, cache, names: Sequence[str] | None = None, budget_hours: float = 11.0, device: str = "cuda",
              folds: int | None = None, clock: Callable[[], float] = time.time, placement: str = "auto",
              compile: bool | None = None) -> dict[str, int]:
    """Run the pending runs of `names` (default `QUEUE_ORDER`) in order, in this process, until none is left or
    the budget is spent; return the count per status plus "pending", the runs still pending afterwards, the
    `blocked_runs` (waiting for an unfinished dependency) included; each blocked run gets a queue.log line naming
    what it waits for.

    The deadline is `start + budget`. The budget gate is per epoch: a neural run is started only when
    the time left is at least `BUDGET_FACTOR` x its config's `epoch_seconds`, otherwise it is "skipped" and the
    next run is tried. A started run may not finish in this session: `train_run` stops it cleanly after the epoch
    that crosses the deadline and the next session resumes it, so at most one epoch's worth is ever at risk. Pending
    runs are recomputed after every run, so a dependency finished in this session (the B5 candidates, A5 and B7
    for A9) releases its dependants at once. Tabular runs are not gated by the budget; they have no checkpoints,
    so one killed mid-fit refits from scratch. A run that raises is logged as "failed" and the queue goes on,
    unless freeing its data raises too (e.g. a sticky CUDA error): then the queue aborts after the "failed" line.
    A "stopped" run means the deadline has passed and ends the session. Every run gets a summary line on stdout
    and in `<root>/reports/queue.log`; on CUDA a done, stopped or failed line ends with `cuda_memory_note`.
    `placement` and `compile` are passed to `DeviceSplit` and `train_run`. The queue first logs the free space of
    the root's file system (with a WARNING line below 5 GB; it never aborts) and prunes every done run to its best
    checkpoint.
    """
    names = queue_names(None if names is None else list(names), device)
    _log_disk_free(root)
    prune_done_runs(root)
    deadline = clock() + budget_hours * 3600.0
    counts = dict.fromkeys(STATUSES, 0)
    attempted: set[Entry] = set()
    data = _DataCache()
    try:
        while clock() < deadline:
            todo = [e for e in pending_runs(root, names, folds=folds) if e not in attempted]
            if not todo:
                break
            entry = todo[0]
            attempted.add(entry)
            name, seed, fold = entry[0], entry[1], (entry[2] if len(entry) == 3 else None)
            cfg = config_by_name(name)
            paths = _run_paths(root, cfg, seed, fold)
            started = clock()
            if cfg.kind == "neural":
                per_epoch = epoch_seconds(root, name)
                needed = BUDGET_FACTOR * per_epoch
                if deadline - started < needed:
                    counts["skipped"] += 1
                    _summary(root, paths, "skipped", 0.0,
                             f"an epoch needs {needed / 3600:.2f} h ({BUDGET_FACTOR} x {per_epoch:.0f} s), "
                             f"{(deadline - started) / 3600:.2f} h left")
                    continue
            try:
                status = execute_run(cfg, seed, root, data.get(cfg, Path(cache), fold, device, placement), device,
                                     fold=fold, deadline=deadline, compile=compile)
            except Exception:
                log.error("%s failed:\n%s", paths.run_id, traceback.format_exc())
                counts["failed"] += 1
                try:
                    data.clear()   # free the data, which may be what failed (e.g. out of GPU memory)
                finally:           # the "failed" line is written even when clearing raises and aborts the queue
                    _summary(root, paths, "failed", clock() - started, device=device)
                continue
            counts[status] += 1
            _summary(root, paths, status, clock() - started, device=device)
            if status == "stopped":
                break
    finally:
        data.clear()
    blocked = blocked_runs(root, names, folds=folds)
    for rid, waits in blocked:
        _log_line(root, f"{rid} blocked waits for {', '.join(waits)}")
    counts["pending"] = len(pending_runs(root, names, folds=folds)) + len(blocked)
    return counts
