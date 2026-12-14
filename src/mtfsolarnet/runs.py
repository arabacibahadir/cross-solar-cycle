"""Run files of one training run: paths, prediction CSVs and the final metrics file.

Layout under the Drive root: `checkpoints/<run_id>/epoch_XX.pt` and
`runs/<run_id>/{metrics.jsonl, predictions_val.csv, predictions_test.csv, final.json}`.
A run is done exactly when its `final.json` and both prediction CSVs exist: Colab's Drive mount uploads files
asynchronously and in no guaranteed order, so a session can end with `final.json` on Drive but a CSV lost.
"""
from __future__ import annotations

import dataclasses
import json
import platform
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mtfsolarnet.config import ExperimentConfig
from mtfsolarnet.metrics import best_tss_threshold, binary_metrics
from mtfsolarnet.store import atomic_write, atomic_write_text

PREDICTION_META_COLUMNS = ("harpnum", "t_rec", "label_rank", "total_unsigned_flux", "noaa_num")
VERSIONED_PACKAGES = {"torch": "torch", "numpy": "numpy", "pandas": "pandas", "sklearn": "scikit-learn",
                      "xgboost": "xgboost"}


@dataclass(frozen=True)
class RunPaths:
    root: Path
    run_id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root))

    @property
    def checkpoint_dir(self) -> Path:
        return self.root / "checkpoints" / self.run_id

    @property
    def run_dir(self) -> Path:
        return self.root / "runs" / self.run_id

    @property
    def metrics(self) -> Path:
        return self.run_dir / "metrics.jsonl"

    @property
    def final(self) -> Path:
        return self.run_dir / "final.json"

    def predictions(self, split: str) -> Path:
        return self.run_dir / f"predictions_{split}.csv"


def run_id(cfg: ExperimentConfig, seed: int, fold: int | None = None) -> str:
    """`<name>_s<seed>`, plus `_cv<fold>` for a cross-validation fold."""
    return f"{cfg.name}_s{seed}" + ("" if fold is None else f"_cv{fold}")


def is_done(paths: RunPaths) -> bool:
    """True when `final.json` and the val and test prediction CSVs all exist."""
    return all(path.exists() for path in (paths.final, paths.predictions("val"), paths.predictions("test")))


def config_dict(cfg: ExperimentConfig | Mapping) -> dict:
    """A config as the plain JSON dict `final.json` stores (tuples become lists), so stored and current configs
    compare equal exactly when every field is equal."""
    return json.loads(json.dumps(dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) else dict(cfg)))


def changed_config_fields(current: ExperimentConfig | Mapping, stored: Mapping) -> list[str]:
    """The fields in which two configs differ, after `config_dict` normalises both."""
    a, b = config_dict(current), config_dict(stored)
    return sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))


def _package_version(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def provenance(splits: Mapping, device: str) -> dict:
    """Where a run's numbers came from: per split the pack digest (`pack.pack_digest`), its rows and samples; the
    versions of python and the main libraries; and on CUDA the CUDA version and the device name. Recorded only;
    resume compares the pack digests alone."""
    out = {
        "splits": {name: {"pack_sha256": split.pack_digest, "rows": int(len(split.meta)), "samples": int(len(split))}
                   for name, split in splits.items()},
        "versions": {"python": platform.python_version(),
                     **{name: _package_version(dist) for name, dist in VERSIONED_PACKAGES.items()}},
    }
    dev = torch.device(device)
    if dev.type == "cuda":
        out["cuda"] = {"version": torch.version.cuda, "device_name": torch.cuda.get_device_name(dev)}
    return out


def atomic_torch_save(obj, path: str | Path) -> None:
    """`torch.save` to `<path>.tmp`, fsync, then `os.replace`, so `path` is either absent or complete."""
    atomic_write(path, lambda fh: torch.save(obj, fh))


def binary_labels(label_rank, task: str) -> np.ndarray:
    """The event label of each row: rank >= 1 for `c1`, rank >= 2 for `m1` and `class4` (whose prob is P(rank >= 2))."""
    rank = np.asarray(label_rank)
    return rank >= (1 if task == "c1" else 2)


def write_predictions(path, rows: np.ndarray, meta: pd.DataFrame, prob: np.ndarray,
                      extras: dict[str, np.ndarray]) -> pd.DataFrame:
    """Write one row per sample, atomically: `row`, the anchor's meta columns, `prob`, then `extras` in order.

    `rows` are the anchor meta rows; `extras` are e.g. `expected_cutoff`, `w1..w4`, or `p0..p3` for class4.
    Returns the written frame.
    """
    rows = np.asarray(rows, dtype=np.int64)
    df = meta.iloc[rows][list(PREDICTION_META_COLUMNS)].reset_index(drop=True)
    df.insert(0, "row", rows)
    df["prob"] = np.asarray(prob, dtype=np.float64)
    for name, values in extras.items():
        df[name] = np.asarray(values)
    atomic_write_text(path, df.to_csv(index=False))
    return df


def finalize_run(paths: RunPaths, cfg: ExperimentConfig, val_pred: pd.DataFrame, test_pred: pd.DataFrame,
                 extra: dict, provenance: dict | None = None) -> dict:
    """Freeze the max-TSS threshold on val, score val and test at it, and write `final.json` atomically, with
    `provenance` (see `provenance()`) when given."""
    y_val = binary_labels(val_pred["label_rank"], cfg.task)
    y_test = binary_labels(test_pred["label_rank"], cfg.task)
    threshold = best_tss_threshold(y_val, val_pred["prob"])
    result = {
        "run_id": paths.run_id,
        "config": dataclasses.asdict(cfg),
        "threshold": threshold,
        "val": binary_metrics(y_val, val_pred["prob"], threshold),
        "test": binary_metrics(y_test, test_pred["prob"], threshold),
        **extra,
    }
    if provenance is not None:
        result["provenance"] = provenance
    text = json.dumps(result, indent=2)
    atomic_write_text(paths.final, text)
    return json.loads(text)
