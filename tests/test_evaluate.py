import importlib.util
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mtfsolarnet.config import load_config
from mtfsolarnet.evaluate import (
    RunResult,
    cutoff_by_class,
    cutoff_spearman,
    flux_quintile_tss,
    go_no_go,
    load_runs,
    r5_sensitivity,
    summary_row,
    synthetic_criterion,
)
from mtfsolarnet.models.mtf import CONFIGS_DIR
from mtfsolarnet.runs import RunPaths, finalize_run, write_predictions

ANALYZE = Path(__file__).resolve().parents[1] / "scripts" / "analyze.py"


def _run(seed, y, p, harps, thr=0.5, **cols):
    df = pd.DataFrame({"harpnum": harps, "label_rank": 2 * y, "prob": p, **cols})
    return RunResult(seed, thr, df, df)


def test_summary_row_mean_std_and_ci():
    y = np.array([0, 1] * 50); harps = np.repeat(np.arange(20), 5)
    runs = [_run(s, y, np.where(y == 1, 0.9, 0.1), harps) for s in range(3)]
    row = summary_row(runs)
    assert row["tss_mean"] == 1.0 and row["tss_std"] == 0.0 and row["tss_ci_low"] == 1.0


def test_seed_std_is_the_sample_std_and_nan_for_one_seed():
    y = np.array([0, 1] * 50); harps = np.repeat(np.arange(20), 5)
    good = np.where(y == 1, 0.9, 0.1)
    noisy = np.where(np.arange(100) % 10 == 1, 0.1, good)           # 10 of 50 positives missed: TSS 0.8
    runs = [_run(0, y, good, harps), _run(1, y, noisy, harps), _run(2, y, good, harps)]
    row = summary_row(runs)
    assert row["tss_std"] == pytest.approx(np.std([1.0, 0.8, 1.0], ddof=1))
    assert row["tss_ci_low"] <= row["tss_mean"] <= row["tss_ci_high"]
    assert np.isnan(summary_row(runs[:1])["tss_std"])


def test_seed_mean_ci_scores_every_seed_at_its_own_threshold():
    y = np.array([0, 1] * 50); harps = np.repeat(np.arange(20), 5)
    p = np.where(y == 1, 0.6, 0.4)
    runs = [_run(0, y, p, harps, thr=0.5), _run(1, y, p, harps, thr=0.7)]   # the second misses every positive
    row = summary_row(runs)
    assert row["tss_mean"] == pytest.approx(0.5) and row["tss_ci_low"] == pytest.approx(0.5)


def test_summary_row_rejects_seeds_on_different_test_rows():
    y = np.array([0, 1] * 50)
    runs = [_run(0, y, y.astype(float), np.repeat(np.arange(20), 5)), _run(1, y, y.astype(float), np.arange(100))]
    with pytest.raises(ValueError, match="same test rows"):
        summary_row(runs)


@pytest.mark.parametrize("a5, b7, a9, decision", [
    ((0.60, 0.55, 0.65), (0.58, 0.53, 0.63), (0.62, 0.57, 0.67), "go"),          # A5 mean above B7
    ((0.50, 0.46, 0.54), (0.53, 0.49, 0.57), (0.55, 0.50, 0.60), "go"),          # CIs overlap
    ((0.40, 0.37, 0.43), (0.55, 0.52, 0.58), (0.60, 0.57, 0.63), "go_reframed"), # A9 mean above B7 CI high
    ((0.40, 0.37, 0.43), (0.55, 0.52, 0.58), (0.57, 0.54, 0.60), "no_go"),       # A9 inside B7 CI
])
def test_go_no_go(a5, b7, a9, decision):
    row = lambda m, lo, hi: {"tss_mean": m, "tss_ci_low": lo, "tss_ci_high": hi}
    result = go_no_go(row(*a5), row(*b7), row(*a9))
    assert result["decision"] == decision and result["reason"]


def test_go_no_go_boundaries():
    row = lambda m, lo, hi: {"tss_mean": m, "tss_ci_low": lo, "tss_ci_high": hi}
    b7 = row(0.55, 0.52, 0.58)
    assert go_no_go(row(0.55, 0.50, 0.54), b7, row(0.0, 0.0, 0.0))["decision"] == "go"             # mean equal
    assert go_no_go(row(0.40, 0.37, 0.52), b7, row(0.0, 0.0, 0.0))["decision"] == "go"             # CIs touch
    assert go_no_go(row(0.40, 0.37, 0.43), b7, row(0.58, 0.55, 0.61))["decision"] == "no_go"       # A9 == CI high


def test_flux_quintiles_use_shared_edges():
    flux = np.arange(100.0); y = (flux > 50).astype(int)
    out = flux_quintile_tss([_run(0, y, y.astype(float), np.arange(100), total_unsigned_flux=flux)])
    assert len(out) == 5 and out["n"].sum() == 100
    assert list(out.columns) == ["quintile", "flux_low", "flux_high", "tss_mean", "tss_std", "n", "n_pos"]
    other = flux_quintile_tss([_run(0, y, y.astype(float), np.arange(100), total_unsigned_flux=flux)],
                              edges=np.array([0.0, 10.0, 20.0, 30.0, 40.0, 99.0]))
    assert other["n"].tolist() == [10, 10, 10, 10, 60] and other["flux_high"].iloc[-1] == 99.0


def test_go_no_go_is_undefined_for_a_non_finite_input():
    row = lambda m, lo, hi: {"tss_mean": m, "tss_ci_low": lo, "tss_ci_high": hi}
    good, nan = row(0.5, 0.45, 0.55), float("nan")
    for bad in (row(nan, 0.4, 0.6), row(0.5, nan, 0.6), row(0.5, 0.4, float("inf"))):
        for args in ((bad, good, good), (good, bad, good), (good, good, bad)):
            result = go_no_go(*args)
            assert result["decision"] == "undefined" and "non-finite" in result["reason"]


def test_flux_ties_on_an_inner_edge_go_to_the_upper_bin():
    flux = np.array([0.0, 5.0, 20.0, 20.0, 20.0, 25.0, 35.0, 45.0, 50.0])
    y = np.array([0, 1] * 4 + [1])
    run = _run(0, y, y.astype(float), np.arange(9), total_unsigned_flux=flux)
    out = flux_quintile_tss([run], edges=np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0]))
    assert out["n"].sum() == len(flux)
    assert out["n"].tolist() == [2, 0, 4, 1, 2]                                      # the three 20.0 rows: quintile 3


def test_flux_bins_leave_nan_flux_out_and_warn(caplog):
    flux = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0, np.nan, 8.0, 9.0, 10.0])
    y = np.array([0, 1] * 5)
    run = _run(0, y, y.astype(float), np.arange(10), total_unsigned_flux=flux)
    with caplog.at_level("WARNING"):
        out = flux_quintile_tss([run])
    assert out["n"].sum() == 8 and out["flux_low"].iloc[0] == 1.0 and out["flux_high"].iloc[-1] == 10.0
    assert "2 of 10" in caplog.text


def test_flux_quintiles_reject_seeds_on_different_rows():
    y = np.array([0, 1] * 10); flux = np.arange(20.0)
    runs = [_run(0, y, y.astype(float), np.arange(20), total_unsigned_flux=flux),
            _run(1, y, y.astype(float), np.arange(20)[::-1], total_unsigned_flux=flux)]
    with pytest.raises(ValueError, match="same test rows"):
        flux_quintile_tss(runs)


def test_synthetic_criterion():
    w = np.tile([1.0, 1.0, 0.0, 0.0], (10, 1))     # cutoff at band 2 everywhere
    run = _run(0, np.array([0, 1] * 5), np.array([0.1, 0.9] * 5), np.arange(10),
               **{f"w{i + 1}": w[:, i] for i in range(4)})
    res = synthetic_criterion([run], [run], planted_band=2)
    assert res["modal_cutoff_accuracy"] == 1.0 and res["passed"]


def test_synthetic_criterion_fails_on_wrong_band_or_worse_accuracy():
    y = np.array([0, 1] * 5)
    w = {f"w{i + 1}": np.tile([1.0, 1.0, 1.0, 1.0][i], 10) for i in range(4)}      # cutoff 4: w_5 = 0 closes it
    a4 = _run(0, y, np.where(y == 1, 0.9, 0.1), np.arange(10), **w)
    assert synthetic_criterion([a4], [a4], planted_band=4)["modal_cutoff_accuracy"] == 1.0
    assert not synthetic_criterion([a4], [a4], planted_band=3)["passed"]
    worse = _run(0, y, np.where(y == 1, 0.1, 0.9), np.arange(10), **w)             # right band, accuracy 0
    res = synthetic_criterion([worse], [a4], planted_band=4)
    assert res["modal_cutoff_accuracy"] == 1.0 and res["a4_acc"] == 0.0 and res["a3_acc"] == 1.0
    assert not res["passed"]


def test_r5_drops_multi_noaa_harps():
    y = np.array([0, 1, 0, 1]); run = _run(0, y, y.astype(float), np.array([1, 1, 2, 2]), noaa_num=[1, 1, 2, 2])
    assert r5_sensitivity([run])["n_mean"] == 2


def test_r5_drops_the_whole_harp_when_one_row_has_several_ars():
    y = np.array([0, 1, 1, 1]); harps = np.array([1, 1, 1, 2])
    run = _run(0, y, y.astype(float), harps, noaa_num=[1, 1, 2, 1])
    assert r5_sensitivity([run])["n_mean"] == 1                                      # HARP 1 is gone, HARP 2 stays


def test_r5_keeps_zero_noaa_and_filters_every_seed_alike():
    y = np.array([0, 1, 0, 1]); harps = np.array([1, 1, 2, 2])
    first = _run(0, y, y.astype(float), harps, noaa_num=[0, 1, 1, 1])               # 0 counts as a single AR
    second = _run(1, y, y.astype(float), harps, noaa_num=[1, 1, 1, 3])              # HARP 2 is multi-AR in seed 1 only
    assert r5_sensitivity([first])["n_mean"] == 4
    assert r5_sensitivity([first, second])["n_mean"] == 2                            # both seeds keep HARP 1 only


def test_cutoff_by_class_counts_and_means():
    ek = np.array([1.0, 1.0, 2.5, 4.0, 4.0, 3.0])
    rank = np.array([0, 0, 1, 2, 2, 2])                                             # no X sample
    run = _run(0, np.zeros(6, dtype=int), np.zeros(6), np.arange(6), expected_cutoff=ek)
    run.test["label_rank"] = rank
    out = cutoff_by_class(run)
    assert out["class"].unique().tolist() == ["NF", "C", "M", "X"] and len(out) == 4 * 20
    nf, m, x = (out[out["class"] == c] for c in ("NF", "M", "X"))
    assert nf["count"].tolist()[0] == 2 and nf["count"].sum() == 2 and nf["mean_ek"].iloc[0] == 1.0
    assert m["count"].tolist()[-1] == 2 and m["count"].sum() == 3 and m["median_ek"].iloc[0] == 4.0   # 4.0 in last bin
    assert x["n"].iloc[0] == 0 and x["count"].sum() == 0 and np.isnan(x["mean_ek"].iloc[0])
    with pytest.raises(ValueError, match="expected_cutoff"):
        cutoff_by_class(_run(0, np.zeros(2, dtype=int), np.zeros(2), np.arange(2)))


def _pack_meta(n, scale):
    return pd.DataFrame({"harpnum": np.arange(n) // 4 + 1, "t_rec": [f"2022.01.01_{i:02d}:00:00_TAI" for i in range(n)],
                         "scale": scale})


def test_cutoff_spearman_refuses_rows_of_another_test_pack():
    n = 12
    meta = _pack_meta(n, scale=np.ones(n))
    rows = np.arange(n)
    run = _run(0, np.zeros(n, dtype=int), np.zeros(n), meta["harpnum"].to_numpy(), expected_cutoff=np.linspace(1, 4, n),
               row=rows, t_rec=meta["t_rec"].to_numpy())
    descriptors = np.ones((n, 4, 16), np.float32)
    cutoff_spearman(run, meta, descriptors)                                           # aligned: no error
    shifted = replace(run, test=run.test.assign(t_rec=np.roll(meta["t_rec"].to_numpy(), 1)))
    with pytest.raises(ValueError, match="t_rec does not match the test pack"):
        cutoff_spearman(shifted, meta, descriptors)
    other = replace(run, test=run.test.assign(harpnum=run.test["harpnum"] + 100))
    with pytest.raises(ValueError, match="harpnum does not match the test pack"):
        cutoff_spearman(other, meta, descriptors)
    with pytest.raises(ValueError, match="test pack has 6 rows"):
        cutoff_spearman(run, meta.iloc[:6], descriptors)


def test_cutoff_spearman_uses_the_rescaled_descriptors_of_the_run_rows():
    rng = np.random.default_rng(0)
    n = 30
    descriptors = rng.uniform(1.0, 5.0, size=(n, 4, 16)).astype(np.float32)
    meta = _pack_meta(n, scale=np.ones(n))
    rows = np.arange(n)[::-1][:20]                                                   # a subset, in another order
    ek = np.linspace(1.0, 4.0, 20)
    descriptors[rows, 0, 5] = np.arange(20)                                          # tier 1 mpil_unsigned_flux
    descriptors[rows, 1, 2] = 100 - np.arange(20)                                       # tier 2 ropi_area_px
    descriptors[:, 3, 5] = 7.0                                                       # constant column -> NaN rho
    run = _run(0, np.zeros(20, dtype=int), np.zeros(20), meta["harpnum"].to_numpy()[rows], expected_cutoff=ek,
               row=rows, t_rec=meta["t_rec"].to_numpy()[rows])
    out = cutoff_spearman(run, meta, descriptors).set_index(["tier", "descriptor"])
    assert len(out) == 8
    assert out.loc[(1, "mpil_unsigned_flux"), "rho"] == pytest.approx(1.0)
    assert out.loc[(2, "ropi_area_px"), "rho"] == pytest.approx(-1.0)
    assert np.isnan(out.loc[(4, "mpil_unsigned_flux"), "rho"])


def test_cutoff_spearman_scales_descriptors_by_the_sample_scale():
    n = 20
    descriptors = np.ones((n, 4, 16), np.float32)
    descriptors[:, 0, 2] = 1.0                                                       # same raw area everywhere
    meta = _pack_meta(n, scale=np.linspace(1.0, 3.0, n))                             # the rescaled area grows with it
    run = _run(0, np.zeros(n, dtype=int), np.zeros(n), meta["harpnum"].to_numpy(), expected_cutoff=np.linspace(1, 4, n),
               row=np.arange(n), t_rec=meta["t_rec"].to_numpy())
    out = cutoff_spearman(run, meta, descriptors).set_index(["tier", "descriptor"])
    assert out.loc[(1, "ropi_area_px"), "rho"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- end to end on written runs

N_TEST = 240
N_VAL = 120


def _meta(n, rng):
    harps = np.repeat(np.arange(n // 10), 10)
    return pd.DataFrame({
        "harpnum": harps, "t_rec": [f"2022.01.01_{i % 10:02d}:00:00_TAI" for i in range(n)],
        "label_rank": rng.choice(4, size=n, p=[0.5, 0.2, 0.2, 0.1]),
        "total_unsigned_flux": rng.lognormal(10.0, 1.0, size=n), "noaa_num": rng.choice([1, 1, 1, 2], size=n)})


def _extras(rng, n, gate):
    if not gate:
        return {}
    p = rng.dirichlet(np.ones(4), size=n)
    w = p[:, ::-1].cumsum(axis=1)[:, ::-1]
    return {"expected_cutoff": (p * np.arange(1, 5)).sum(axis=1), **{f"w{k + 1}": w[:, k] for k in range(4)}}


def _write_fake_run(root, name, seed, skill, gate=False):
    """A finished run written through the real helpers; every seed of a model shares one set of test rows."""
    cfg = load_config(CONFIGS_DIR / f"{name}.yaml")
    paths = RunPaths(root, f"{cfg.name}_s{seed}")
    frames = {}
    for split, n, split_seed in (("val", N_VAL, 1000), ("test", N_TEST, 2000)):
        meta = _meta(n, np.random.default_rng(split_seed))                           # same rows for every seed
        rng = np.random.default_rng([seed, split_seed, len(name)])
        y = meta["label_rank"].to_numpy() >= 2
        prob = np.clip(skill * y + rng.uniform(0.0, 1.0, size=n) * (1.0 - skill / 2), 0.0, 1.0)
        frames[split] = write_predictions(paths.predictions(split), np.arange(n), meta, prob, _extras(rng, n, gate))
    return finalize_run(paths, cfg, frames["val"], frames["test"], {"best_epoch": 1, "epochs": 1})


def _write_test_pack(cache):
    pack = cache / "test"
    pack.mkdir(parents=True)
    rng = np.random.default_rng(3)
    np.save(pack / "membership.npy", rng.integers(0, 16, size=(N_TEST, 3, 128, 128), dtype=np.uint8))
    np.save(pack / "raw.npy", np.zeros((N_TEST, 128, 128), np.float16))
    np.save(pack / "descriptors.npy", rng.uniform(0.0, 50.0, size=(N_TEST, 4, 16)).astype(np.float32))
    meta = _meta(N_TEST, np.random.default_rng(2000))[["harpnum", "t_rec"]]       # the rows every fake run saw
    meta.assign(scale=2.0).to_csv(pack / "meta.csv", index=False)
    (pack / "pack.json").write_text("{}")


def test_load_runs_reads_finished_seeds_only(tmp_path):
    for seed in (0, 2):
        _write_fake_run(tmp_path, "B7", seed, skill=0.5)
    runs = load_runs(tmp_path, "B7")
    assert [r.seed for r in runs] == [0, 2] and all(r.task == "m1" for r in runs)
    final = json.loads(RunPaths(tmp_path, "B7_s0").final.read_text())
    assert runs[0].threshold == final["threshold"] and len(runs[0].test) == N_TEST and len(runs[0].val) == N_VAL
    assert load_runs(tmp_path, "B8") == []


def test_load_runs_carries_the_config_task_and_labels_follow_it(tmp_path):
    _write_fake_run(tmp_path, "B7_c1", 0, skill=0.5)
    (run,) = load_runs(tmp_path, "B7_c1")
    assert run.task == "c1"
    final = json.loads(RunPaths(tmp_path, "B7_c1_s0").final.read_text())
    assert summary_row([run])["base_rate_mean"] == pytest.approx(final["test"]["base_rate"])


def _fake_results_root(tmp_path, with_pack=True):
    root, cache = tmp_path / "root", tmp_path / "cache"
    for name, skill, gate in (("B7", 0.5, False), ("B8", 0.3, False), ("A5", 0.55, True), ("A9", 0.6, True)):
        for seed in range(3):
            _write_fake_run(root, name, seed, skill, gate)
    if with_pack:
        _write_test_pack(cache)
    return root, cache


def _analyze(root, cache):
    return subprocess.run([sys.executable, str(ANALYZE), "--root", str(root), "--cache", str(cache)],
                          capture_output=True, text=True, timeout=300)


def test_analyze_script_on_fake_runs(tmp_path):
    root, cache = _fake_results_root(tmp_path)
    done = _analyze(root, cache)
    assert done.returncode == 0, done.stderr
    results = root / "reports" / "results"
    for name in ("main_table.csv", "flux_binned.csv", "go_no_go.json", "r5_sensitivity.csv", "cutoff_by_class.csv",
                 "cutoff_spearman.csv", "cutoff_hist.pdf", "band_weight_maps.pdf", "reliability.pdf"):
        assert (results / name).exists(), f"{name} missing\n{done.stderr}"
    decision = json.loads((results / "go_no_go.json").read_text())
    assert decision["decision"] in ("go", "go_reframed", "no_go") and decision["reason"]
    main = pd.read_csv(results / "main_table.csv")
    assert main["model"].tolist() == ["B7", "B8", "A5", "A9"] and (main["n_seeds"] == 3).all()
    flux = pd.read_csv(results / "flux_binned.csv")
    assert set(flux["model"]) == {"B7", "B8", "A5", "A9"} and len(flux) == 20
    assert flux.groupby("quintile")["flux_low"].nunique().max() == 1             # shared edges
    assert not (results / "synthetic.json").exists() and not (results / "supplementary_table.csv").exists()
    assert "WARNING" in done.stderr and "synthetic" in done.stderr

    before = (results / "main_table.csv").read_text()
    again = _analyze(root, cache)                                                  # rerunning rewrites the same table
    assert again.returncode == 0 and (results / "main_table.csv").read_text() == before


def test_analyze_skips_items_with_unfinished_runs_and_missing_cache(tmp_path):
    root, cache = _fake_results_root(tmp_path, with_pack=False)
    for path in (root / "runs" / "A9_s2" / "final.json", root / "runs" / "B8_s1" / "final.json"):
        path.unlink()
    done = _analyze(root, cache)
    assert done.returncode == 0, done.stderr
    results = root / "reports" / "results"
    assert not (results / "go_no_go.json").exists()                                # A9 is not complete
    flux = pd.read_csv(results / "flux_binned.csv")
    assert set(flux["model"]) == {"B7", "A5"}                                      # the complete models only
    assert (results / "reliability.pdf").exists() and (results / "cutoff_hist.pdf").exists()
    assert not (results / "cutoff_spearman.csv").exists() and not (results / "band_weight_maps.pdf").exists()
    warned = " ".join(line for line in done.stderr.splitlines() if "WARNING" in line)
    assert "go_no_go" in warned and "cutoff_spearman" in warned and "band_weight_maps" in warned


def test_analyze_synthetic_section(tmp_path):
    root = tmp_path / "root"
    for name, skill in (("SYN2_A4", 0.6), ("SYN2_A3", 0.4)):
        for seed in range(3):
            _write_fake_run(root, name, seed, skill, gate=name.endswith("A4"))
    done = _analyze(root, tmp_path / "cache")
    assert done.returncode == 0, done.stderr
    synthetic = json.loads((root / "reports" / "results" / "synthetic.json").read_text())
    assert list(synthetic) == ["band2"]
    assert {"modal_cutoff_accuracy", "a4_acc", "a3_acc", "passed"} <= set(synthetic["band2"])


def _analyze_module():
    spec = importlib.util.spec_from_file_location("analyze_script", ANALYZE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_one_failing_item_does_not_stop_the_others(tmp_path, monkeypatch, caplog):
    analyze = _analyze_module()
    root, cache = _fake_results_root(tmp_path)

    def main_table(self):
        raise RuntimeError("boom")

    monkeypatch.setattr(analyze.Analysis, "main_table", main_table)
    failed = analyze.Analysis(root, cache).run_all()
    results = root / "reports" / "results"
    assert failed == ["main_table"] and "main_table failed" in caplog.text
    assert not (results / "main_table.csv").exists()
    for name in ("flux_binned.csv", "go_no_go.json", "r5_sensitivity.csv", "reliability.pdf", "band_weight_maps.pdf"):
        assert (results / name).exists()

    monkeypatch.setattr(analyze.Analysis, "run_all", lambda self: failed)
    assert analyze.main(["--root", str(root), "--cache", str(cache)]) == 1


def test_misaligned_models_fail_flux_binned_only(tmp_path):
    analyze = _analyze_module()
    root, cache = _fake_results_root(tmp_path)
    for seed in range(3):                                                            # B8 saw other test rows
        path = RunPaths(root, f"B8_s{seed}").predictions("test")
        frame = pd.read_csv(path)
        frame["harpnum"] += 100
        frame.to_csv(path, index=False)
    analysis = analyze.Analysis(root, cache)
    analysis.out.mkdir(parents=True)
    with pytest.raises(ValueError, match="B7 and B8 were not evaluated on the same test rows"):
        analysis.flux_binned()
    assert not (analysis.out / "flux_binned.csv").exists()
    with pytest.raises(ValueError, match="B7 and B8 were not evaluated on the same test rows"):
        analysis.main_table()
    assert not (analysis.out / "main_table.csv").exists()
    assert analyze.Analysis(root, cache).run_all() == ["main_table", "flux_binned"]
    assert (root / "reports" / "results" / "go_no_go.json").exists()


def test_a_probability_read_back_is_bit_identical(tmp_path):
    _write_fake_run(tmp_path, "B7", 0, skill=0.5)
    path = RunPaths(tmp_path, "B7_s0").predictions("test")
    probs = np.array([0.1 + 0.2, 1 / 3, np.nextafter(0.5, 1.0), 7.000000000000001e-05, 0.123456789012345678])
    frame = pd.read_csv(path, float_precision="round_trip")
    frame.loc[: len(probs) - 1, "prob"] = probs
    frame.to_csv(path, index=False)
    (run,) = load_runs(tmp_path, "B7", seeds=(0,))
    read = run.test["prob"].to_numpy()[: len(probs)]
    assert read.tobytes() == probs.tobytes()


def test_a_run_trained_under_another_config_fails_its_items(tmp_path):
    root, cache = _fake_results_root(tmp_path)
    path = RunPaths(root, "B7_s1").final
    final = json.loads(path.read_text())
    final["config"]["epochs"] = 20                                                   # trained before an epoch change
    path.write_text(json.dumps(final))
    with pytest.raises(ValueError, match=r"B7_s1 was trained under another config: field\(s\) \['epochs'\]"):
        load_runs(root, "B7")
    done = _analyze(root, cache)
    assert done.returncode == 1
    assert "B7_s1 was trained under another config" in done.stderr
    failed = done.stderr.splitlines()[-1]
    assert "main_table" in failed and "go_no_go" in failed and "cutoff_by_class" not in failed


def test_band_weight_maps_refuse_another_test_pack(tmp_path):
    analyze = _analyze_module()
    root, cache = _fake_results_root(tmp_path)
    meta = pd.read_csv(cache / "test" / "meta.csv")
    meta["harpnum"] += 1
    meta.to_csv(cache / "test" / "meta.csv", index=False)
    analysis = analyze.Analysis(root, cache)
    analysis.out.mkdir(parents=True)
    with pytest.raises(ValueError, match="harpnum does not match the test pack"):
        analysis.band_weight_maps()
    assert sorted(analysis.run_all()) == ["band_weight_maps", "cutoff_spearman"]
