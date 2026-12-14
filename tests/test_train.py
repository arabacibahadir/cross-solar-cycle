import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from mtfsolarnet import train
from mtfsolarnet.config import load_config
from mtfsolarnet.models import ModelOutput
from mtfsolarnet.runs import RunPaths, finalize_run, is_done, run_id, write_predictions
from mtfsolarnet.train import train_run

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _cfg(name, **overrides):
    return replace(load_config(CONFIGS / f"{name}.yaml"), batch_size=8, **overrides)


def _epochs(paths):
    return [json.loads(line)["epoch"] for line in paths.metrics.read_text().splitlines()]


def _checkpoint_epochs(paths):
    return sorted(int(p.stem.split("_")[1]) for p in paths.checkpoint_dir.glob("epoch_*.pt"))


def test_run_paths_and_ids(tmp_path):
    cfg = _cfg("A5")
    assert run_id(cfg, 2) == "A5_s2" and run_id(cfg, 0, fold=3) == "A5_s0_cv3"
    paths = RunPaths(tmp_path, "A5_s2")
    assert paths.checkpoint_dir == tmp_path / "checkpoints" / "A5_s2"
    assert paths.run_dir == tmp_path / "runs" / "A5_s2"
    assert paths.metrics == paths.run_dir / "metrics.jsonl" and paths.final == paths.run_dir / "final.json"
    assert paths.predictions("val") == paths.run_dir / "predictions_val.csv"
    assert not is_done(paths)


def test_run_writes_checkpoints_metrics_predictions_and_final(tiny_data, tmp_path):
    cfg = _cfg("A4", epochs=2)
    paths = RunPaths(tmp_path, run_id(cfg, 0))
    assert train_run(cfg, 0, tiny_data, paths, "cpu") == "done"
    assert is_done(paths)
    assert _epochs(paths) == [1, 2]
    line = json.loads(paths.metrics.read_text().splitlines()[0])
    assert set(line) == {"epoch", "train_loss", "val_loss", "val_tss", "val_pr_auc", "seconds"}
    final = json.loads(paths.final.read_text())
    assert set(final["test"]) >= {"tss", "hss", "pr_auc"} and 0 <= final["threshold"] <= 1
    assert final["run_id"] == "A4_s0" and final["config"]["name"] == "A4"
    assert final["best_epoch"] in (1, 2) and final["epochs"] == 2
    pred = pd.read_csv(paths.predictions("test"))
    assert {"prob", "expected_cutoff", "w1", "w4", "harpnum"} <= set(pred.columns)
    assert list(pred.columns[:7]) == ["row", "harpnum", "t_rec", "label_rank", "total_unsigned_flux", "noaa_num",
                                      "prob"]
    assert len(pred) == len(tiny_data.test()) and pred["prob"].between(0, 1).all()
    w = pred[["w1", "w2", "w3", "w4"]].to_numpy()        # ordinal gate: w_b = P(cutoff >= b)
    assert np.allclose(w[:, 0], 1.0, atol=1e-5) and (np.diff(w, axis=1) <= 1e-6).all()
    assert np.allclose(w.sum(axis=1), pred["expected_cutoff"], atol=1e-5)
    assert len(pd.read_csv(paths.predictions("val"))) == len(tiny_data.val)


def test_resume_matches_uninterrupted_run(tiny_data, tmp_path):
    cfg = _cfg("A4", epochs=3, max_train_samples=16)    # 2 batches per epoch
    full = RunPaths(tmp_path / "a", "r")
    train_run(cfg, 0, tiny_data, full, "cpu")
    part = RunPaths(tmp_path / "b", "r")
    assert train_run(cfg, 0, tiny_data, part, "cpu", deadline=0.0) == "stopped"   # stops after epoch 1
    assert _epochs(part) == [1] and not is_done(part)
    assert train_run(cfg, 0, tiny_data, part, "cpu") == "done"
    best = json.loads(full.final.read_text())["best_epoch"]   # only the best epoch's checkpoint is kept
    assert json.loads(part.final.read_text())["best_epoch"] == best
    a = torch.load(full.checkpoint_dir / f"epoch_{best:02d}.pt", weights_only=False)["model"]
    b = torch.load(part.checkpoint_dir / f"epoch_{best:02d}.pt", weights_only=False)["model"]
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert _epochs(part) == [1, 2, 3]
    assert pd.read_csv(full.predictions("test")).equals(pd.read_csv(part.predictions("test")))


def test_partial_checkpoint_is_ignored(tiny_data, tmp_path):
    cfg = _cfg("A4", epochs=2, max_train_samples=8)
    paths = RunPaths(tmp_path, "r")
    train_run(cfg, 0, tiny_data, paths, "cpu", deadline=0.0)
    # Killed while writing epoch 2: its metrics line is out, a second append was torn mid-line,
    # and its checkpoint is only a partial temp file.
    with paths.metrics.open("a") as fh:
        fh.write(json.dumps({"epoch": 2, "train_loss": -1.0}) + "\n" + '{"epoch": 3, "train_lo')
    (paths.checkpoint_dir / "epoch_02.pt.tmp").write_bytes(b"garbage")
    assert train_run(cfg, 0, tiny_data, paths, "cpu") == "done"
    assert _epochs(paths) == [1, 2]
    assert json.loads(paths.metrics.read_text().splitlines()[1])["train_loss"] != -1.0
    assert not list(paths.checkpoint_dir.glob("*.tmp"))
    assert _checkpoint_epochs(paths) == [json.loads(paths.final.read_text())["best_epoch"]]


def test_done_needs_final_json_and_both_prediction_csvs(tmp_path):
    paths = RunPaths(tmp_path, "r")
    paths.run_dir.mkdir(parents=True)
    paths.final.write_text("{}")
    paths.predictions("val").write_text("row\n")
    assert not is_done(paths)
    paths.predictions("test").write_text("row\n")
    assert is_done(paths)


def test_a_lost_prediction_csv_is_redone_without_training(tiny_data, tmp_path, monkeypatch):
    cfg = _cfg("A4", epochs=2, max_train_samples=8)
    paths = RunPaths(tmp_path, "r")
    assert train_run(cfg, 0, tiny_data, paths, "cpu") == "done"
    metrics, test_csv = paths.metrics.read_text(), pd.read_csv(paths.predictions("test"))
    paths.predictions("test").unlink()                       # final.json reached Drive, the test CSV did not
    assert not is_done(paths)
    monkeypatch.setattr(train, "train_one_epoch", lambda *args: pytest.fail("a finished run was trained again"))
    assert train_run(cfg, 0, tiny_data, paths, "cpu") == "done"
    assert paths.metrics.read_text() == metrics              # no new epoch lines
    assert paths.predictions("val").exists() and paths.predictions("test").exists() and is_done(paths)
    pd.testing.assert_frame_equal(pd.read_csv(paths.predictions("test")), test_csv)


def test_a_lost_best_checkpoint_names_the_run_to_redo(tiny_data, tmp_path):
    cfg = _cfg("A4", epochs=1, max_train_samples=8)
    paths = RunPaths(tmp_path, "r")
    train_run(cfg, 0, tiny_data, paths, "cpu")
    paths.predictions("val").unlink()
    (paths.checkpoint_dir / "epoch_01.pt").unlink()
    with pytest.raises(FileNotFoundError, match=r"epoch_01.pt, the best checkpoint of run r.*delete"):
        train_run(cfg, 0, tiny_data, paths, "cpu")


def test_a9_with_a_missing_init_checkpoint_names_the_source_run(tiny_data, tmp_path):
    missing = RunPaths(tmp_path, "A5_s0").checkpoint_dir / "epoch_03.pt"
    sources = {"a5": missing, "b7": missing}
    with pytest.raises(FileNotFoundError, match=r"epoch_03.pt, the best checkpoint of run A5_s0.*delete .*A5_s0"):
        train_run(_cfg("A9", epochs=1), 0, tiny_data, RunPaths(tmp_path, "A9_s0"), "cpu", init_paths=sources)


def test_resume_refuses_a_changed_config(tiny_data, tmp_path):
    cfg = _cfg("A4", epochs=2, max_train_samples=8)
    paths = RunPaths(tmp_path, "r")
    assert train_run(cfg, 0, tiny_data, paths, "cpu", deadline=0.0) == "stopped"
    with pytest.raises(ValueError, match="epochs"):
        train_run(replace(cfg, epochs=3), 0, tiny_data, paths, "cpu")
    assert _epochs(paths) == [1] and _checkpoint_epochs(paths) == [1]


def test_keeps_newest_two_and_best_then_only_best(tiny_data, tmp_path, monkeypatch):
    real_scores, real_finalize = train._val_scores, train.finalize_run
    calls, before_finalize = [], []

    def falling_scores(*args):
        scores = real_scores(*args)
        calls.append(None)
        return {**scores, "val_tss": 1.0 - 0.1 * len(calls)}     # epoch 1 is the best

    def spy_finalize(paths, *args, **kwargs):
        before_finalize.append(_checkpoint_epochs(paths))
        return real_finalize(paths, *args, **kwargs)

    monkeypatch.setattr(train, "_val_scores", falling_scores)
    monkeypatch.setattr(train, "finalize_run", spy_finalize)
    cfg = _cfg("A4", epochs=4, max_train_samples=8)
    paths = RunPaths(tmp_path, "r")
    assert train_run(cfg, 0, tiny_data, paths, "cpu") == "done"
    assert before_finalize == [[1, 3, 4]]
    assert json.loads(paths.final.read_text())["best_epoch"] == 1
    assert _checkpoint_epochs(paths) == [1] and sorted(p.name for p in paths.checkpoint_dir.iterdir()) == ["epoch_01.pt"]

    final = paths.final.read_text()

    def fail(*args, **kwargs):
        raise AssertionError("a finished run was trained again")

    monkeypatch.setattr(train, "train_one_epoch", fail)
    monkeypatch.setattr(train, "predict", fail)
    assert train_run(cfg, 0, tiny_data, paths, "cpu") == "done"
    assert paths.final.read_text() == final


def test_training_uses_autocast_and_predict_does_not(tiny_data, monkeypatch):
    # On CUDA `_autocast` is bf16 autocast; stand it in on the CPU and record where autocast is on.
    monkeypatch.setattr(train, "_autocast", lambda device: torch.autocast("cpu", dtype=torch.bfloat16))
    seen = []

    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(112))

        def forward(self, batch):
            seen.append((self.training, torch.is_autocast_enabled("cpu")))
            return ModelOutput(batch["last_features"] @ self.w)

    model = Probe()
    loader = list(train.batches(tiny_data.val, torch.arange(8), 8))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    alpha = torch.ones(2)
    train.train_one_epoch(model, loader, optimizer, scheduler, alpha, _cfg("A4"), "cpu")
    pred = train.predict(model, loader, "cpu")
    assert seen == [(True, True), (False, False)]
    assert pred["logits"].dtype == np.float32 and pred["prob"].dtype == np.float32


def test_a9_trains_its_trunk_and_keeps_b7_frozen(tiny_data, tmp_path):
    small = dict(epochs=1, max_train_samples=8)
    sources = {}
    for key, name in (("a5", "A5"), ("b7", "B7")):
        paths = RunPaths(tmp_path, run_id(_cfg(name), 0))
        assert train_run(_cfg(name, **small), 0, tiny_data, paths, "cpu") == "done"
        sources[key] = paths.checkpoint_dir / f"epoch_{json.loads(paths.final.read_text())['best_epoch']:02d}.pt"
    paths = RunPaths(tmp_path, "A9_s0")
    assert train_run(_cfg("A9", **small), 0, tiny_data, paths, "cpu", init_paths=sources) == "done"
    a9 = torch.load(paths.checkpoint_dir / "epoch_01.pt", weights_only=False)["model"]
    b7 = torch.load(sources["b7"], weights_only=False)["model"]
    a5 = torch.load(sources["a5"], weights_only=False)["model"]
    assert all(torch.equal(a9[f"b7.{k}"], v) for k, v in b7.items())
    assert not all(torch.equal(a9[f"a5.{k}"], v) for k, v in a5.items())


@pytest.mark.parametrize("name, used", [("A6", True), ("A5", False)])
def test_kl_term_is_used_for_a6(tiny_data, tmp_path, monkeypatch, name, used):
    calls = []
    real = train.cross_tier_kl

    def spy(band_logits, fused_logits):
        calls.append(band_logits.shape)
        return real(band_logits, fused_logits)

    monkeypatch.setattr(train, "cross_tier_kl", spy)
    cfg = _cfg(name, epochs=1, max_train_samples=8)
    assert train_run(cfg, 0, tiny_data, RunPaths(tmp_path, "r"), "cpu") == "done"
    assert bool(calls) is used
    assert all(shape == (8, 4) for shape in calls)


def test_subsample_is_drawn_with_seed_zero(tiny_data, tmp_path, monkeypatch):
    seen = []

    def spy(model, loader, *args, **kwargs):
        batches = list(loader)
        seen.append(sorted(torch.cat([b["row"] for b in batches]).tolist()))
        return 0.0                                        # no training needed to see the samples

    monkeypatch.setattr(train, "train_one_epoch", spy)
    cfg = _cfg("A4", epochs=2, max_train_samples=10)
    train_run(cfg, 1, tiny_data, RunPaths(tmp_path / "a", "r"), "cpu")
    train_run(cfg, 2, tiny_data, RunPaths(tmp_path / "b", "r"), "cpu")
    assert len(seen) == 4 and all(len(rows) == 10 for rows in seen)
    assert seen[0] == seen[1] == seen[2] == seen[3]       # same subsample for every epoch and seed


def test_split_without_required_inputs_is_rejected(tiny_data, tmp_path):
    tiny_data.train.need_seq = False
    with pytest.raises(ValueError, match="seq"):
        train_run(_cfg("A5", epochs=1), 0, tiny_data, RunPaths(tmp_path, "r"), "cpu")


def test_predict_class4_prob_is_p_m_plus_p_x(tiny_data):
    class FourClass(torch.nn.Module):
        def forward(self, batch):
            n = len(batch["row"])
            return ModelOutput(torch.log(torch.tensor([[0.4, 0.3, 0.2, 0.1]])).expand(n, 4))

    idx = torch.arange(len(tiny_data.val))
    pred = train.predict(FourClass(), train.batches(tiny_data.val, idx, 8), "cpu")
    assert np.allclose(pred["prob"], 0.3) and pred["p"].shape == (len(idx), 4)
    assert pred["row"].tolist() == tiny_data.val.windows[:, -1].tolist()
    assert "expected_cutoff" not in pred and "weights" not in pred


def test_write_predictions_class4_columns(tmp_path):
    meta = pd.DataFrame({"harpnum": [7, 7, 8], "t_rec": ["a", "b", "c"], "label_rank": [0, 3, 2],
                         "total_unsigned_flux": [1.0, 2.0, 3.0], "noaa_num": [1, 1, 2], "scale": [1.0] * 3})
    p = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.2, 0.3, 0.4]], np.float32)
    extras = {f"p{k}": p[:, k] for k in range(4)}
    df = write_predictions(tmp_path / "pred.csv", np.array([2, 1]), meta, p[:, 2:].sum(1), extras)
    read = pd.read_csv(tmp_path / "pred.csv")
    assert list(read.columns) == ["row", "harpnum", "t_rec", "label_rank", "total_unsigned_flux", "noaa_num", "prob",
                                  "p0", "p1", "p2", "p3"]
    assert read["harpnum"].tolist() == [8, 7] and read["label_rank"].tolist() == [2, 3]
    assert np.allclose(read["prob"], [0.2, 0.7]) and len(df) == 2


@pytest.mark.parametrize("task, positives", [("m1", [0, 0, 1, 1]), ("class4", [0, 0, 1, 1]), ("c1", [0, 1, 1, 1])])
def test_finalize_run_binarises_label_rank_by_task(tmp_path, task, positives):
    cfg = replace(_cfg("A5"), task=task)
    pred = pd.DataFrame({"harpnum": [1, 2, 3, 4], "label_rank": [0, 1, 2, 3], "prob": [0.1, 0.4, 0.6, 0.9]})
    paths = RunPaths(tmp_path, "r")
    result = finalize_run(paths, cfg, pred, pred, {"best_epoch": 3})
    expected_threshold = 0.6 if task != "c1" else 0.4
    assert result["threshold"] == pytest.approx(expected_threshold)
    assert result["test"]["tss"] == 1.0 and result["test"]["base_rate"] == np.mean(positives)
    assert json.loads(paths.final.read_text()) == result and result["best_epoch"] == 3


def test_the_cpu_path_never_empties_the_cuda_cache(tiny_data, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(None))
    assert train_run(_cfg("A4", epochs=1, max_train_samples=8), 0, tiny_data, RunPaths(tmp_path, "r"), "cpu") == "done"
    assert calls == []


def test_final_json_and_checkpoints_record_provenance(tiny_data, tmp_path):
    cfg = _cfg("A4", epochs=1, max_train_samples=8)
    paths = RunPaths(tmp_path, "r")
    train_run(cfg, 0, tiny_data, paths, "cpu")
    final = json.loads(paths.final.read_text())["provenance"]
    digest = tiny_data.train.pack_digest
    assert digest is not None and len(digest) == 64
    assert final["splits"] == {name: {"pack_sha256": digest, "rows": 42, "samples": 27}
                               for name in ("train", "val", "test")}
    assert set(final["versions"]) == {"python", "torch", "numpy", "pandas", "sklearn", "xgboost"}
    assert final["versions"]["torch"] and final["versions"]["python"].count(".") == 2
    assert "cuda" not in final                                                       # CPU run
    state = torch.load(paths.checkpoint_dir / "epoch_01.pt", weights_only=False)
    assert set(state["provenance"]["splits"]) == {"train", "val"}


def test_resume_refuses_a_different_pack(tiny_data, tmp_path):
    cfg = _cfg("A4", epochs=2, max_train_samples=8)
    paths = RunPaths(tmp_path, "r")
    assert train_run(cfg, 0, tiny_data, paths, "cpu", deadline=0.0) == "stopped"
    tiny_data.train.pack_digest = "0" * 64                                            # the train split was repacked
    with pytest.raises(ValueError, match="train pack differs from the one checkpoint epoch_01.pt"):
        train_run(cfg, 0, tiny_data, paths, "cpu")
    assert _epochs(paths) == [1]


def test_compile_model_uses_static_shapes(monkeypatch):
    # Inductor's dynamic-shape GroupNorm backward kernel hit "misaligned address" on an A100 once the last,
    # smaller batch made it recompile with a symbolic batch size; static shapes compile one graph per shape.
    from mtfsolarnet import train

    seen = {}
    monkeypatch.setattr(torch, "compile", lambda model, **kwargs: seen.update(kwargs) or model)
    model = torch.nn.Linear(2, 1)
    assert train.compile_model(model) is model
    assert seen == {"dynamic": False}
