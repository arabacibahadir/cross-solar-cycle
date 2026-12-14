"""Evaluate trained models, without retraining, on the 2017-2021 additional test period.

`--cache` holds the packed main `train` and `val` splits and, as `test`, the packed 2017-2021 records. Tabular
models are refitted (they are deterministic given the data; XGBoost given its seed). Neural models are restored
from their best checkpoint: `--drive` is a copy of the Drive root with `runs/<run>/final.json` and
`checkpoints/<run>/epoch_XX.pt`; both are copied into `--out` and the run is predicted again on the new `test`.
Decision thresholds are the max-TSS thresholds on the main validation split, as in the paper.
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from mtfsolarnet import evaluate, queue
from mtfsolarnet.metrics import tss
from mtfsolarnet.runs import RunPaths, run_id

TABULAR_SEEDS = {"B1": (0,), "B8": (0,), "B2": (0, 1, 2)}
log = logging.getLogger("evaluate_minimum")


def restore(drive: Path, out: Path, name: str, seed: int) -> bool:
    """Copy a run's `final.json` and best checkpoint from the Drive copy; False when either is missing."""
    cfg = queue.config_by_name(name)
    src, dst = RunPaths(drive, run_id(cfg, seed)), RunPaths(out, run_id(cfg, seed))
    if not src.final.exists():
        return False
    best = json.loads(src.final.read_text())["best_epoch"]
    checkpoint = src.checkpoint_dir / f"epoch_{best:02d}.pt"
    if not checkpoint.exists():
        return False
    dst.run_dir.mkdir(parents=True, exist_ok=True)
    dst.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if not dst.final.exists():
        shutil.copy2(src.final, dst.final)
    if not (dst.checkpoint_dir / checkpoint.name).exists():
        shutil.copy2(checkpoint, dst.checkpoint_dir / checkpoint.name)
    return True


def yearly(runs: list[evaluate.RunResult]) -> dict:
    """Per calendar year: samples, positives, and the seed-mean hit rate and false-alarm rate at the frozen threshold."""
    out = {}
    years = runs[0].test["t_rec"].str[:4]
    for year in sorted(years.unique()):
        m = (years == year).to_numpy()
        y = runs[0].test["label_rank"].to_numpy()[m] >= 2
        hit, far = [], []
        for r in runs:
            yhat = r.test["prob"].to_numpy()[m] >= r.threshold
            hit.append(float(yhat[y].mean()) if y.any() else float("nan"))
            far.append(float(yhat[~y].mean()))
        out[year] = {"samples": int(m.sum()), "positives": int(y.sum()), "hit_rate": float(np.mean(hit)),
                     "false_alarm_rate": float(np.mean(far))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--drive", type=Path)
    ap.add_argument("--models", default="B1,B2,B8,A5,B7,A9")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    target = args.out / "minimum_summary.json"
    summary = json.loads(target.read_text()) if target.exists() else {}
    for name in args.models.split(","):
        cfg = queue.config_by_name(name)
        seeds = TABULAR_SEEDS.get(name, (0, 1, 2))
        if cfg.kind != "tabular":
            if args.drive is None or not all(restore(args.drive, args.out, name, s) for s in seeds):
                log.warning("%s: checkpoints or final.json missing under --drive; skipped", name)
                continue
        for seed in seeds:
            queue.run_experiment(cfg, seed, args.out, args.cache, device=args.device)
        runs = evaluate.load_runs(args.out, name, seeds=seeds)
        row = evaluate.summary_row(runs)
        summary[name] = {**{k: v for k, v in row.items()}, "thresholds": [r.threshold for r in runs],
                         "val_tss": [tss(r.val["label_rank"].to_numpy() >= 2, r.val["prob"].to_numpy() >= r.threshold)
                                     for r in runs],
                         "yearly": yearly(runs)}
        log.info("%s: TSS %.3f [%.3f, %.3f], ROC-AUC %.3f", name, row["tss_mean"], row["tss_ci_low"],
                 row["tss_ci_high"], row["roc_auc_mean"])
    target.write_text(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
