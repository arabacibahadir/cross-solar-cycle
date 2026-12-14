"""Analysis of finished runs: seed summaries with HARP-bootstrap CIs, flux-binned TSS, the
interpretability statistics of the cutoff gate, the synthetic criterion and the go/no-go rule.

Everything here reads the prediction CSVs and `final.json` that `runs.py` wrote; nothing is retrained. The label of
a row always comes from `runs.binary_labels(label_rank, task)` with the task of the run's config.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from mtfsolarnet.config import load_config
from mtfsolarnet.descriptors import DESCRIPTOR_NAMES
from mtfsolarnet.features import N_DESCRIPTORS, descriptor_features
from mtfsolarnet.metrics import binary_metrics, harp_bootstrap, tss
from mtfsolarnet.models.mtf import CONFIGS_DIR
from mtfsolarnet.runs import RunPaths, binary_labels, changed_config_fields, is_done

log = logging.getLogger(__name__)

SEEDS = (0, 1, 2)
METRIC_KEYS = ("tss", "hss", "f1", "pr_auc", "roc_auc", "bss", "base_rate", "n")
CLASS_NAMES = ("NF", "C", "M", "X")
N_QUINTILES = 5
CUTOFF_BINS = 20
CUTOFF_RANGE = (1.0, 4.0)
SPEARMAN_DESCRIPTORS = ("mpil_unsigned_flux", "ropi_area_px")
SYNTHETIC_MODAL_MIN = 0.9
_ALIGN_COLUMNS = ("row", "harpnum", "t_rec")
_NAN = float("nan")


@dataclass(frozen=True)
class RunResult:
    """One finished run: its seed, frozen threshold and the val and test prediction frames."""

    seed: int
    threshold: float
    val: pd.DataFrame
    test: pd.DataFrame
    task: str = "m1"


def read_predictions(path) -> pd.DataFrame:
    """A prediction CSV as `runs.write_predictions` wrote it; floats are parsed exactly (`round_trip`), so a
    probability read back is bit-identical to the one written."""
    return pd.read_csv(path, float_precision="round_trip")


def check_final_config(paths: RunPaths, final: dict, name: str, configs_dir=CONFIGS_DIR) -> None:
    """Raise ValueError naming the run unless `final.json`'s config equals the current `configs/<name>.yaml`
   , e.g. a run trained for 20 epochs mixed with a 12-epoch config."""
    yaml_path = Path(configs_dir) / f"{name}.yaml"
    changed = changed_config_fields(load_config(yaml_path), final["config"])
    if changed:
        raise ValueError(f"{paths.run_id} was trained under another config: field(s) {changed} of its final.json "
                         f"differ from {yaml_path}; redo the run or restore the config")


def load_runs(root, name: str, seeds=SEEDS, configs_dir=CONFIGS_DIR) -> list[RunResult]:
    """The finished runs `<name>_s<seed>` of `seeds` under `root`, in seed order; unfinished seeds (no `final.json`
    or a missing prediction CSV, `runs.is_done`) are left out. Raises ValueError when a run's config differs from
    the current `configs/<name>.yaml` (`check_final_config`)."""
    runs = []
    for seed in seeds:
        paths = RunPaths(root, f"{name}_s{seed}")
        if not is_done(paths):
            continue
        final = json.loads(paths.final.read_text(encoding="utf-8"))
        check_final_config(paths, final, name, configs_dir)
        runs.append(RunResult(seed=int(seed), threshold=float(final["threshold"]),
                              val=read_predictions(paths.predictions("val")),
                              test=read_predictions(paths.predictions("test")),
                              task=final["config"].get("task", "m1")))
    return runs


def _labels(df: pd.DataFrame, task: str) -> np.ndarray:
    return binary_labels(df["label_rank"], task)


def _mean(values) -> float:
    values = np.asarray(values, dtype=np.float64)
    return float(values.mean()) if values.size else _NAN


def _std(values) -> float:
    """Sample standard deviation (ddof=1) over seeds; NaN for fewer than two."""
    values = np.asarray(values, dtype=np.float64)
    return float(values.std(ddof=1)) if values.size > 1 else _NAN


def check_same_test_rows(runs: list[RunResult], names: list[str] | None = None) -> None:
    """Raise ValueError unless every run's test frame has the same rows (`row`, `harpnum`, `t_rec`) as the first.

    `names` label the runs in the message (default: their seeds)."""
    names = names or [f"seed {r.seed}" for r in runs]
    first = runs[0].test
    for name, run in zip(names[1:], runs[1:]):
        columns = [c for c in _ALIGN_COLUMNS if c in first.columns and c in run.test.columns]
        if len(run.test) != len(first) or any(
                not np.array_equal(run.test[c].to_numpy(), first[c].to_numpy()) for c in columns):
            raise ValueError(f"{names[0]} and {name} were not evaluated on the same test rows")


def check_rows_match_pack(test: pd.DataFrame, pack_meta: pd.DataFrame) -> np.ndarray:
    """The `row` indices of a test prediction frame, after checking that each points at a test-pack row with the
    same `harpnum` and `t_rec`; raises ValueError otherwise (a run evaluated on another pack)."""
    rows = test["row"].to_numpy(dtype=np.int64)
    if len(rows) and (rows.min() < 0 or rows.max() >= len(pack_meta)):
        raise ValueError(f"prediction rows reach {rows.max()} but the test pack has {len(pack_meta)} rows")
    for column in ("harpnum", "t_rec"):
        expected = pack_meta[column].to_numpy()[rows].astype(str)
        if not np.array_equal(test[column].to_numpy().astype(str), expected):
            raise ValueError(f"the predictions' {column} does not match the test pack at their row indices; "
                             "the run was not evaluated on this test pack")
    return rows


def _seed_mean_tss_ci(runs: list[RunResult]) -> tuple[float, float]:
    """HARP bootstrap of the seed-mean TSS: each resample scores every seed at its own frozen threshold on the same
    HARP draw and takes the mean."""
    check_same_test_rows(runs)
    harps = runs[0].test["harpnum"].to_numpy()
    labels = [_labels(r.test, r.task) for r in runs]
    predicted = [r.test["prob"].to_numpy() >= r.threshold for r in runs]

    def stat(index: np.ndarray) -> float:
        return float(np.mean([tss(y[index], yhat[index]) for y, yhat in zip(labels, predicted)]))

    return harp_bootstrap(harps, stat)


def summary_row(runs: list[RunResult]) -> dict:
    """Mean and sample std over seeds of every `binary_metrics` key on test (`<key>_mean`, `<key>_std`), the number
    of seeds and the 95 % bootstrap CI of the seed-mean TSS (`tss_ci_low`, `tss_ci_high`)."""
    if not runs:
        raise ValueError("summary_row needs at least one run")
    per_seed = [binary_metrics(_labels(r.test, r.task), r.test["prob"], r.threshold) for r in runs]
    row: dict = {"n_seeds": len(runs)}
    for key in METRIC_KEYS:
        values = [metrics[key] for metrics in per_seed]
        row[f"{key}_mean"], row[f"{key}_std"] = _mean(values), _std(values)
    row["tss_ci_low"], row["tss_ci_high"] = _seed_mean_tss_ci(runs)
    return row


def flux_quintile_edges(test: pd.DataFrame) -> np.ndarray:
    """The 0, 20, ..., 100 % quantiles of the finite test `total_unsigned_flux`: the bin edges shared by every model."""
    flux = test["total_unsigned_flux"].to_numpy(dtype=np.float64)
    if not np.isfinite(flux).any():
        raise ValueError("the test set has no finite total_unsigned_flux")
    return np.nanquantile(np.where(np.isfinite(flux), flux, np.nan), np.linspace(0.0, 1.0, N_QUINTILES + 1))


def flux_quintile_tss(runs: list[RunResult], edges: np.ndarray | None = None) -> pd.DataFrame:
    """TSS per quintile of total unsigned flux at each seed's frozen threshold: columns quintile (1..5), flux_low,
    flux_high, tss_mean, tss_std (over seeds), n and n_pos. `edges` (6 values) default to the quintile edges of the
    first run's test set; pass the same edges for every model. A row on an inner edge goes to the upper bin; rows
    with a non-finite flux are left out of every bin and counted in a warning."""
    check_same_test_rows(runs)
    flux = runs[0].test["total_unsigned_flux"].to_numpy(dtype=np.float64)
    edges = flux_quintile_edges(runs[0].test) if edges is None else np.asarray(edges, dtype=np.float64)
    if edges.shape != (N_QUINTILES + 1,):
        raise ValueError(f"edges must hold {N_QUINTILES + 1} values, got shape {edges.shape}")
    finite = np.isfinite(flux)
    if not finite.all():
        log.warning("flux bins: %d of %d test rows have a non-finite total_unsigned_flux and are left out",
                    int((~finite).sum()), len(flux))
    bin_of = np.searchsorted(edges[1:-1], flux, side="right")      # 0..4; the maximum falls in the last bin
    labels = [_labels(r.test, r.task) for r in runs]
    predicted = [r.test["prob"].to_numpy() >= r.threshold for r in runs]
    rows = []
    for q in range(N_QUINTILES):
        in_bin = (bin_of == q) & finite
        scores = [tss(y[in_bin], yhat[in_bin]) for y, yhat in zip(labels, predicted)]
        rows.append({"quintile": q + 1, "flux_low": float(edges[q]), "flux_high": float(edges[q + 1]),
                     "tss_mean": _mean(scores), "tss_std": _std(scores), "n": int(in_bin.sum()),
                     "n_pos": int(labels[0][in_bin].sum())})
    return pd.DataFrame(rows)


def cutoff_by_class(run: RunResult) -> pd.DataFrame:
    """E[k] of the test samples per class of `label_rank` (NF, C, M, X), one row per class and histogram bin:
    columns class, n, mean_ek, median_ek, bin_low, bin_high, count (20 bins over [1, 4])."""
    if "expected_cutoff" not in run.test.columns:
        raise ValueError("the run has no expected_cutoff column; only ordinal-gate runs have one")
    ek = run.test["expected_cutoff"].to_numpy(dtype=np.float64)
    rank = run.test["label_rank"].to_numpy()
    edges = np.linspace(*CUTOFF_RANGE, CUTOFF_BINS + 1)
    rows = []
    for k, name in enumerate(CLASS_NAMES):
        values = ek[rank == k]
        counts, _ = np.histogram(np.clip(values, *CUTOFF_RANGE), bins=edges)
        mean, median = (float(values.mean()), float(np.median(values))) if values.size else (_NAN, _NAN)
        rows += [{"class": name, "n": int(values.size), "mean_ek": mean, "median_ek": median,
                  "bin_low": float(edges[b]), "bin_high": float(edges[b + 1]), "count": int(counts[b])}
                 for b in range(CUTOFF_BINS)]
    return pd.DataFrame(rows)


def cutoff_spearman(run: RunResult, pack_meta: pd.DataFrame, descriptors: np.ndarray) -> pd.DataFrame:
    """Spearman rho between E[k] and each tier's `mpil_unsigned_flux` and `ropi_area_px` of the test samples.

    `pack_meta` and `descriptors` are those of the test pack the run was evaluated on; the run's `row` column
    indexes them, after `check_rows_match_pack` (`harpnum` and `t_rec` must match). The descriptors are rescaled to original pixels as in `features.descriptor_features`. Columns:
    tier (1..4), descriptor, rho, p_value, n.
    """
    if "expected_cutoff" not in run.test.columns:
        raise ValueError("the run has no expected_cutoff column; only ordinal-gate runs have one")
    rows = check_rows_match_pack(run.test, pack_meta)
    features = descriptor_features(np.asarray(descriptors)[rows], pack_meta["scale"].to_numpy()[rows])
    ek = run.test["expected_cutoff"].to_numpy(dtype=np.float64)
    out = []
    for tier in range(4):
        for name in SPEARMAN_DESCRIPTORS:
            column = features[:, tier * N_DESCRIPTORS + DESCRIPTOR_NAMES.index(name)].astype(np.float64)
            if len(ek) < 3 or np.ptp(column) == 0 or np.ptp(ek) == 0:    # spearmanr warns on constant input
                rho = p_value = _NAN
            else:
                rho, p_value = (float(v) for v in spearmanr(ek, column))
            out.append({"tier": tier + 1, "descriptor": name, "rho": rho, "p_value": p_value, "n": int(len(ek))})
    return pd.DataFrame(out)


def _overlap(low_a: float, high_a: float, low_b: float, high_b: float) -> bool:
    return bool(low_a <= high_b and low_b <= high_a)


def go_no_go(a5: dict, b7: dict, a9: dict) -> dict:
    """Ruling 8 on `summary_row` outputs (`undefined` when any mean or CI bound is not finite): go when A5's mean TSS >= B7's or their 95 % CIs overlap; go_reframed when
    that fails but A9's mean TSS is above the upper end of B7's CI; no_go otherwise."""
    inputs = {f"{name} {key}": row[key] for name, row in (("A5", a5), ("B7", b7), ("A9", a9))
              for key in ("tss_mean", "tss_ci_low", "tss_ci_high")}
    bad = [name for name, value in inputs.items() if not np.isfinite(value)]
    if bad:
        return {"decision": "undefined", "reason": f"non-finite input(s): {', '.join(bad)}"}
    a5_mean, b7_mean, a9_mean = a5["tss_mean"], b7["tss_mean"], a9["tss_mean"]
    a5_ci = f"[{a5['tss_ci_low']:.3f}, {a5['tss_ci_high']:.3f}]"
    b7_ci = f"[{b7['tss_ci_low']:.3f}, {b7['tss_ci_high']:.3f}]"
    if a5_mean >= b7_mean:
        return {"decision": "go", "reason": f"A5 TSS {a5_mean:.3f} >= B7 TSS {b7_mean:.3f}"}
    if _overlap(a5["tss_ci_low"], a5["tss_ci_high"], b7["tss_ci_low"], b7["tss_ci_high"]):
        return {"decision": "go", "reason": f"A5 TSS {a5_mean:.3f} < B7 TSS {b7_mean:.3f}, but the 95 % CIs overlap "
                                            f"(A5 {a5_ci}, B7 {b7_ci})"}
    if a9_mean > b7["tss_ci_high"]:
        return {"decision": "go_reframed",
                "reason": f"A5 TSS {a5_mean:.3f} < B7 TSS {b7_mean:.3f} with disjoint CIs (A5 {a5_ci}, B7 {b7_ci}), "
                          f"but A9 TSS {a9_mean:.3f} > upper end of B7's CI {b7['tss_ci_high']:.3f}"}
    return {"decision": "no_go",
            "reason": f"A5 TSS {a5_mean:.3f} < B7 TSS {b7_mean:.3f} with disjoint CIs (A5 {a5_ci}, B7 {b7_ci}), and "
                      f"A9 TSS {a9_mean:.3f} <= upper end of B7's CI {b7['tss_ci_high']:.3f}"}


def cutoff_distribution(df: pd.DataFrame) -> np.ndarray:
    """[N, 4] cutoff distribution p_k = w_k - w_{k+1} (w_5 = 0) from the `w1..w4` columns of a prediction frame."""
    w = df[[f"w{k}" for k in range(1, 5)]].to_numpy(dtype=np.float64)
    return w - np.concatenate([w[:, 1:], np.zeros((len(w), 1))], axis=1)


def _accuracy(run: RunResult) -> float:
    return float(np.mean((run.test["prob"].to_numpy() >= run.threshold) == _labels(run.test, run.task)))


def synthetic_criterion(a4_runs: list[RunResult], a3_runs: list[RunResult], planted_band: int) -> dict:
    """The C4 criterion of spec 7.5 on one planted band.

    `modal_cutoff_accuracy` is the fraction of A4 test samples whose cutoff distribution peaks at `planted_band`
    (1-based argmax of p_k = w_k - w_{k+1}), averaged over the A4 seeds; `a4_acc` and `a3_acc` are the seed-mean test
    accuracies at each run's frozen threshold. `passed` needs modal accuracy >= 0.9 and a4_acc >= a3_acc.
    """
    modal = _mean([float(np.mean(np.argmax(cutoff_distribution(r.test), axis=1) + 1 == planted_band))
                   for r in a4_runs])
    a4_acc, a3_acc = _mean([_accuracy(r) for r in a4_runs]), _mean([_accuracy(r) for r in a3_runs])
    return {"planted_band": planted_band, "modal_cutoff_accuracy": modal, "a4_acc": a4_acc, "a3_acc": a3_acc,
            "passed": bool(modal >= SYNTHETIC_MODAL_MIN and a4_acc >= a3_acc)}


def r5_sensitivity(runs: list[RunResult]) -> dict:
    """`summary_row` after dropping every test HARP with an anchor row of `noaa_num > 1` (0 counts as a
    single AR and is kept). The dropped HARPs are those of any seed, and every seed loses the same rows; thresholds
    stay frozen."""
    dropped = set()
    for run in runs:
        dropped |= set(run.test.loc[run.test["noaa_num"] > 1, "harpnum"].unique())
    kept = [replace(r, test=r.test[~r.test["harpnum"].isin(dropped)].reset_index(drop=True)) for r in runs]
    return summary_row(kept)
