"""Tabular baselines B1, B2 and B8: logistic regression, XGBoost and a size-only logistic model.

They run through the same run files as the neural models (`write_predictions`, `finalize_run`), on the CPU, and read
each sample's anchor row only: the last-frame descriptor features (B1: the first 64 without the adjacent-tier
differences; B2: all 112) or `log1p([height, width, total_unsigned_flux])` of the patch (B8).
The logistic models are deterministic, so every seed gives the same model; XGBoost takes the seed as `random_state`.
"""
from __future__ import annotations

import logging

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from mtfsolarnet.config import ExperimentConfig
from mtfsolarnet.data import DeviceSplit
from mtfsolarnet.features import FEATURE_DIM
from mtfsolarnet.runs import RunPaths, finalize_run, is_done, provenance, write_predictions
from mtfsolarnet.train import SplitData

log = logging.getLogger(__name__)

LAST_FRAME_DIM = FEATURE_DIM - 48   # 64 last-frame descriptors; the other 48 are adjacent-tier differences
SIZE_COLUMNS = ("height", "width", "total_unsigned_flux")
XGB_MAX_TREES = 2000
XGB_EARLY_STOPPING_ROUNDS = 50


def _anchor_rows(split: DeviceSplit) -> np.ndarray:
    return split.windows[:, -1].cpu().numpy()


def tabular_features(cfg: ExperimentConfig, dataset: DeviceSplit) -> np.ndarray:
    """Feature matrix [S, D] of a tabular config, one row per sample, read at the sample's anchor row."""
    if cfg.kind != "tabular":
        raise ValueError(f"config '{cfg.name}' is not tabular (kind {cfg.kind!r})")
    rows = _anchor_rows(dataset)
    if cfg.tabular == "size_logreg":
        return np.log1p(dataset.meta[list(SIZE_COLUMNS)].to_numpy(dtype=np.float64)[rows])
    features = dataset.features.cpu().numpy()[rows]
    if cfg.tabular == "logreg":
        return features[:, :LAST_FRAME_DIM]
    if cfg.tabular == "xgboost":
        return features
    raise ValueError(f"unknown tabular model {cfg.tabular!r}")


def _binary_target(split: DeviceSplit, cfg: ExperimentConfig) -> np.ndarray:
    """0/1 event label per sample from the split's targets (class4 targets are ranks: event = rank >= 2)."""
    target = split.target.cpu().numpy()
    return (target >= 2) if cfg.task == "class4" else (target > 0.5)


def _logistic_model() -> Pipeline:
    return Pipeline([("scale", StandardScaler()),
                     ("logreg", LogisticRegression(class_weight="balanced", max_iter=2000))])


def run_tabular(cfg: ExperimentConfig, seed: int, data: SplitData, paths: RunPaths) -> str:
    """Fit one tabular baseline, write val and test predictions and `final.json`; return "done".

    A run whose `final.json` exists is not refitted.
    """
    if is_done(paths):
        return "done"
    x_train, x_val = tabular_features(cfg, data.train), tabular_features(cfg, data.val)
    y_train, y_val = _binary_target(data.train, cfg), _binary_target(data.val, cfg)
    n_pos = int(y_train.sum())
    if n_pos == 0 or n_pos == len(y_train):
        raise ValueError(f"{paths.run_id}: the training split needs both classes (positives: {n_pos} of "
                         f"{len(y_train)})")

    if cfg.tabular == "xgboost":
        model = XGBClassifier(
            n_estimators=XGB_MAX_TREES, max_depth=6, learning_rate=0.05, tree_method="hist",
            scale_pos_weight=(len(y_train) - n_pos) / n_pos, early_stopping_rounds=XGB_EARLY_STOPPING_ROUNDS,
            eval_metric="logloss", random_state=seed, n_jobs=-1)
        model.fit(x_train, y_train.astype(int), eval_set=[(x_val, y_val.astype(int))], verbose=False)
        best_iteration = int(model.best_iteration)

        def positive_probability(x: np.ndarray) -> np.ndarray:
            return model.predict_proba(x, iteration_range=(0, best_iteration + 1))[:, 1]

        extra = {"best_iteration": best_iteration, "deterministic": False}
    else:
        model = _logistic_model().fit(x_train, y_train)

        def positive_probability(x: np.ndarray) -> np.ndarray:
            return model.predict_proba(x)[:, 1]

        extra = {"deterministic": True}

    val_pred = write_predictions(paths.predictions("val"), _anchor_rows(data.val), data.val.meta,
                                 positive_probability(x_val), {})
    test_split = data.test()
    test_pred = write_predictions(paths.predictions("test"), _anchor_rows(test_split), test_split.meta,
                                  positive_probability(tabular_features(cfg, test_split)), {})
    run_provenance = provenance({"train": data.train, "val": data.val, "test": test_split}, str(data.train.device))
    del test_split
    finalize_run(paths, cfg, val_pred, test_pred, extra=extra, provenance=run_provenance)
    log.info("%s: done (%s)", paths.run_id, extra)
    return "done"
