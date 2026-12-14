"""Tables, figures and the go/no-go decision from the finished runs; rerun it as runs finish.

Writes into `<root>/reports/results/`: main_table.csv, supplementary_table.csv, flux_binned.csv, cutoff_by_class.csv,
cutoff_hist.pdf, cutoff_spearman.csv, band_weight_maps.pdf, reliability.pdf, r5_sensitivity.csv, synthetic.json and
go_no_go.json. Every item whose runs (seeds 0-2, or seed 0 for the A5 interpretability items) are not all done, or
whose packed test split is missing from `--cache`, is skipped with one warning; the others are still written. The
three table items (main, supplementary, flux-binned) and r5_sensitivity are written row by row: a model whose seeds
are not all done is left out and named in the warning. An item that raises is logged by name, the other items
still run, and the exit code is 1. Needs no GPU and no display.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")   # before pyplot is imported: figures are written to PDF and need no display

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from mtfsolarnet import queue  # noqa: E402
from mtfsolarnet.constants import THRESHOLDS_G  # noqa: E402
from mtfsolarnet.data import build_input  # noqa: E402
from mtfsolarnet.evaluate import (  # noqa: E402
    CLASS_NAMES,
    METRIC_KEYS,
    SEEDS,
    RunResult,
    cutoff_by_class,
    check_final_config,
    check_rows_match_pack,
    check_same_test_rows,
    cutoff_spearman,
    flux_quintile_edges,
    flux_quintile_tss,
    go_no_go,
    load_runs,
    r5_sensitivity,
    summary_row,
    synthetic_criterion,
)
from mtfsolarnet.metrics import reliability  # noqa: E402
from mtfsolarnet.pack import PackedSplit  # noqa: E402
from mtfsolarnet.runs import RunPaths, binary_labels, is_done  # noqa: E402
from mtfsolarnet.store import atomic_write, atomic_write_text  # noqa: E402

log = logging.getLogger("analyze")

MAIN_MODELS = tuple(f"B{i}" for i in range(1, 9)) + tuple(f"A{i}" for i in range(1, 10))
SUPPLEMENTARY_MODELS = ("A5_c1", "B7_c1", "A5_class4", "A5_gru")
FLUX_MODELS = ("B7", "B8", "A5", "A9")
SYNTHETIC_BANDS = (2, 3)
INTERPRETED_MODEL = "A5"
BAND_COLORS = ("#0072B2", "#009E73", "#E69F00", "#D55E00")       # colour-blind safe, one per band
N_EXAMPLES = 3
M_RANK = 2


def _json_safe(value):
    """NaN and inf become None so the file is valid JSON."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class Analysis:
    def __init__(self, root: Path, cache: Path):
        self.root, self.cache = Path(root), Path(cache)
        self.out = self.root / "reports" / "results"
        self._runs: dict[tuple, list[RunResult] | None] = {}
        self._summaries: dict[str, dict] = {}

    # ------------------------------------------------------------ helpers

    def runs(self, name: str, seeds: tuple[int, ...] = SEEDS) -> list[RunResult] | None:
        """The finished runs of `name`, or None unless every seed in `seeds` is done."""
        key = (name, seeds)
        if key not in self._runs:
            loaded = load_runs(self.root, name, seeds)
            self._runs[key] = loaded if len(loaded) == len(seeds) else None
        return self._runs[key]

    def model_runs(self, model: str) -> tuple[str, list[RunResult]] | None:
        """(config name, runs) of a table model; B5 is the `resolve_b5` winner's seeds 0-2."""
        name = queue.resolve_b5(self.root) if model == queue.B5 else model
        runs = None if name is None else self.runs(name)
        return None if runs is None else (name, runs)

    def summary(self, model: str) -> dict | None:
        if model not in self._summaries:
            found = self.model_runs(model)
            if found is None:
                return None
            self._summaries[model] = summary_row(found[1])
        return self._summaries[model]

    def _skip(self, item: str, reason: str) -> None:
        log.warning("%s skipped: %s", item, reason)

    def _write_csv(self, name: str, frame: pd.DataFrame) -> None:
        atomic_write_text(self.out / name, frame.to_csv(index=False))
        log.info("wrote %s (%d rows)", name, len(frame))

    def _write_json(self, name: str, payload: dict) -> None:
        atomic_write_text(self.out / name, json.dumps(_json_safe(payload), indent=2) + "\n")
        log.info("wrote %s", name)

    def _write_pdf(self, name: str, fig) -> None:
        atomic_write(self.out / name, lambda fh: fig.savefig(fh, format="pdf", bbox_inches="tight"))
        plt.close(fig)
        log.info("wrote %s", name)

    def _model_rows(self, item: str, models, build) -> list[dict]:
        """`build(model, config, runs)` for every model whose seeds are all done; warns once for the others."""
        rows, missing = [], []
        for model in models:
            found = self.model_runs(model)
            if found is None:
                missing.append(model)
            else:
                rows.append(build(model, *found))
        if missing:
            self._skip(item, f"{', '.join(missing)} not all done" + ("" if rows else " (nothing to write)"))
        return rows

    # ------------------------------------------------------------ tables

    def _table_row(self, model: str, config: str, runs: list[RunResult]) -> dict:
        return {"model": model, "config": config, **self.summary(model)}

    def main_table(self) -> None:
        present = [(model, found[1][0]) for model in MAIN_MODELS if (found := self.model_runs(model)) is not None]
        if len(present) > 1:   # every model of the table must be scored on the same test rows
            check_same_test_rows([run for _, run in present], [model for model, _ in present])
        rows = self._model_rows("main_table", MAIN_MODELS, self._table_row)
        if rows:
            self._write_csv("main_table.csv", pd.DataFrame(rows))

    def _cv_row(self, config: str) -> dict | None:
        """Mean and std over the 5 folds of the final.json test metrics of `<config>_s0_cv<k>` (no bootstrap CI)."""
        paths = [RunPaths(self.root, f"{config}_s{queue.CV_SEED}_cv{k}") for k in range(queue.CV_FOLDS)]
        if not all(is_done(p) for p in paths):
            return None
        finals = [json.loads(p.final.read_text(encoding="utf-8")) for p in paths]
        for p, final in zip(paths, finals):
            check_final_config(p, final, config)
        tests = [final["test"] for final in finals]
        row = {"model": f"{config}_cv", "config": config, "n_seeds": 1, "n_folds": len(paths)}
        for key in METRIC_KEYS:
            values = np.array([t[key] for t in tests], dtype=np.float64)
            row[f"{key}_mean"], row[f"{key}_std"] = float(values.mean()), float(values.std(ddof=1))
        return row

    def supplementary_table(self) -> None:
        rows = self._model_rows("supplementary_table", SUPPLEMENTARY_MODELS, self._table_row)
        cv_missing = []
        for config in queue.CV_CONFIGS:
            row = self._cv_row(config)
            if row:
                rows.append(row)
            else:
                cv_missing.append(f"{config}_cv")
        if cv_missing:
            self._skip("supplementary_table", f"{', '.join(cv_missing)} folds not all done")
        if rows:
            self._write_csv("supplementary_table.csv", pd.DataFrame(rows))

    def flux_binned(self) -> None:
        reference: list[tuple[str, RunResult]] = []

        def build(model: str, config: str, runs: list[RunResult]) -> pd.DataFrame:
            if not reference:                   # the test rows are the same for every model: first one sets the bins
                reference.append((model, runs[0]))
            else:                               # shared edges are only meaningful on identical test rows
                check_same_test_rows([reference[0][1], runs[0]], [reference[0][0], model])
            table = flux_quintile_tss(runs, flux_quintile_edges(reference[0][1].test))
            table.insert(0, "model", model)
            return table

        tables = self._model_rows("flux_binned", FLUX_MODELS, build)
        if tables:
            self._write_csv("flux_binned.csv", pd.concat(tables, ignore_index=True))

    def r5_sensitivity(self) -> None:
        rows = self._model_rows("r5_sensitivity", MAIN_MODELS,
                                lambda model, config, runs: {"model": model, "config": config, **r5_sensitivity(runs)})
        if rows:
            self._write_csv("r5_sensitivity.csv", pd.DataFrame(rows))

    # ------------------------------------------------------------ decision and synthetic

    def go_no_go(self) -> None:
        summaries = {m: self.summary(m) for m in ("A5", "B7", "A9")}
        missing = [m for m, s in summaries.items() if s is None]
        if missing:
            return self._skip("go_no_go", f"{', '.join(missing)} not all done")
        decision = go_no_go(summaries["A5"], summaries["B7"], summaries["A9"])
        keys = ("tss_mean", "tss_std", "tss_ci_low", "tss_ci_high")
        self._write_json("go_no_go.json", {**decision, **{m: {k: s[k] for k in keys} for m, s in summaries.items()}})
        log.info("decision: %s (%s)", decision["decision"], decision["reason"])

    def synthetic(self) -> None:
        results = {}
        for band in SYNTHETIC_BANDS:
            a4, a3 = self.runs(f"SYN{band}_A4"), self.runs(f"SYN{band}_A3")
            if a4 is None or a3 is None:
                self._skip(f"synthetic band {band}", f"SYN{band}_A4 and SYN{band}_A3 not all done")
            else:
                results[f"band{band}"] = synthetic_criterion(a4, a3, band)
        if results:
            self._write_json("synthetic.json", results)

    # ------------------------------------------------------------ figures

    def _seed0_run(self, item: str, need_gate: bool = True) -> RunResult | None:
        runs = self.runs(INTERPRETED_MODEL, (0,))
        if runs is None:
            return self._skip(item, f"{INTERPRETED_MODEL} seed 0 not done")
        if need_gate and "expected_cutoff" not in runs[0].test.columns:
            return self._skip(item, f"{INTERPRETED_MODEL} predictions have no expected_cutoff / w columns")
        return runs[0]

    def cutoff_by_class(self) -> None:
        run = self._seed0_run("cutoff_by_class")
        if run is None:
            return
        table = cutoff_by_class(run)
        self._write_csv("cutoff_by_class.csv", table)
        fig, axes = plt.subplots(1, len(CLASS_NAMES), figsize=(10, 2.6), sharex=True, sharey=True)
        for ax, name in zip(axes, CLASS_NAMES):
            part = table[table["class"] == name]
            share = part["count"] / max(int(part["n"].iloc[0]), 1)
            ax.bar((part["bin_low"] + part["bin_high"]) / 2, share, width=part["bin_high"] - part["bin_low"],
                   color="#0072B2")
            ax.set_title(f"{name} (n={int(part['n'].iloc[0])})", fontsize=9)
            ax.set_xlabel("expected cutoff E[k]")
        axes[0].set_ylabel("fraction of class")
        fig.suptitle(f"{INTERPRETED_MODEL} seed 0, test set", fontsize=10)
        fig.tight_layout()
        self._write_pdf("cutoff_hist.pdf", fig)

    def _test_pack(self, item: str) -> PackedSplit | None:
        try:
            return PackedSplit.open(self.cache / "test")
        except FileNotFoundError as exc:
            return self._skip(item, f"no packed test split: {exc}")

    def cutoff_spearman(self) -> None:
        run = self._seed0_run("cutoff_spearman")
        pack = None if run is None else self._test_pack("cutoff_spearman")
        if pack is not None:
            self._write_csv("cutoff_spearman.csv", cutoff_spearman(run, pack.meta, pack.descriptors))

    def reliability(self) -> None:
        found = {m: self.model_runs(m) for m in ("A5", "B7")}
        missing = [m for m, f in found.items() if f is None]
        if missing:
            return self._skip("reliability", f"{', '.join(missing)} not all done")
        fig, ax = plt.subplots(figsize=(4.2, 4.2))
        ax.plot([0, 1], [0, 1], color="0.6", linestyle="--", linewidth=1, label="perfect")
        for (model, (_, runs)), color in zip(found.items(), BAND_COLORS):
            y = np.concatenate([binary_labels(r.test["label_rank"], r.task) for r in runs])
            p = np.concatenate([r.test["prob"].to_numpy() for r in runs])      # seeds pooled
            table = reliability(y, p)
            ax.plot(table["mean_p"], table["frac_pos"], marker="o", markersize=4, color=color, label=model)
        ax.set_xlabel("forecast probability")
        ax.set_ylabel("observed frequency")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(frameon=False)
        fig.tight_layout()
        self._write_pdf("reliability.pdf", fig)

    def _band_overlay(self, membership: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """RGBA image of the RoPI band-1..4 pixels of one sample's membership [3, H, W], each in its band colour with
        alpha = its band weight w_b."""
        sample = torch.from_numpy(np.array(membership))[None, None]               # [1, 1, 3, H, W]; a copy: mmap is read-only
        bands = build_input("bands", sample)[0, :, 0].numpy() > 0.5               # [4, H, W], channel 0 = RoPI
        image = np.zeros((*bands.shape[1:], 4))
        for b in range(len(THRESHOLDS_G)):
            image[bands[b], :3] = to_rgb(BAND_COLORS[b])
            image[bands[b], 3] = float(np.clip(weights[b], 0.0, 1.0))
        return image

    def band_weight_maps(self) -> None:
        run = self._seed0_run("band_weight_maps")
        pack = None if run is None else self._test_pack("band_weight_maps")
        if pack is None:
            return
        test = run.test
        check_rows_match_pack(test, pack.meta)
        flaring = test[test["label_rank"] >= M_RANK].nlargest(N_EXAMPLES, "prob")
        quiet = test[test["label_rank"] == 0].nsmallest(N_EXAMPLES, "prob")
        if flaring.empty and quiet.empty:
            return self._skip("band_weight_maps", "the test predictions hold no M+ and no NF samples")
        fig, axes = plt.subplots(2, N_EXAMPLES, figsize=(3.0 * N_EXAMPLES, 6.4), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for axis_row, (title, chosen) in zip(axes, (("M+", flaring), ("NF", quiet))):
            for ax, (_, sample) in zip(axis_row, chosen.iterrows()):
                weights = sample[[f"w{b + 1}" for b in range(len(THRESHOLDS_G))]].to_numpy(dtype=np.float64)
                ax.imshow(np.ones((*pack.membership.shape[2:], 3)), origin="lower")           # white backdrop
                ax.imshow(self._band_overlay(pack.membership[int(sample["row"])], weights), origin="lower")
                ax.set_title(f"{title}  p={sample['prob']:.2f}  E[k]={sample['expected_cutoff']:.2f}\n"
                             f"w = [{', '.join(f'{w:.2f}' for w in weights)}]", fontsize=8)
        fig.legend(handles=[Patch(color=BAND_COLORS[b], label=f"band {b + 1} (from ±{THRESHOLDS_G[b]} G)")
                            for b in range(len(THRESHOLDS_G))], loc="lower center", ncol=2, frameon=False, fontsize=8)
        fig.subplots_adjust(bottom=0.12)
        self._write_pdf("band_weight_maps.pdf", fig)

    def run_all(self) -> list[str]:
        """Run every item; an item that raises is logged by name and the others still run. Returns the failed items."""
        self.out.mkdir(parents=True, exist_ok=True)
        failed = []
        for item in (self.main_table, self.supplementary_table, self.flux_binned, self.go_no_go,
                     self.cutoff_by_class, self.cutoff_spearman, self.band_weight_maps, self.reliability,
                     self.r5_sensitivity, self.synthetic):
            try:
                item()
            except Exception:
                log.exception("%s failed", item.__name__)
                failed.append(item.__name__)
        return failed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="Drive root holding runs/; results go to reports/results/")
    parser.add_argument("--cache", type=Path, required=True,
                        help="packed splits from scripts/pack_splits.py (the test pack is read for two figures)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    failed = Analysis(args.root, args.cache).run_all()
    if failed:
        log.error("items failed: %s", ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
