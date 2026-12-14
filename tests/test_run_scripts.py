import dataclasses
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from mtfsolarnet import queue
from mtfsolarnet.config import load_config
from mtfsolarnet.features import FeatureStats, descriptor_features
from mtfsolarnet.pack import PackedSplit
from mtfsolarnet.queue import (
    QUEUE_ORDER,
    a9_init_paths,
    blocked_runs,
    epoch_seconds,
    load_split_data,
    pending_runs,
    queue_names,
    resolve_b5,
    run_queue,
)
from mtfsolarnet.runs import RunPaths
from mtfsolarnet.windows import harp_folds

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _script(name):
    spec = importlib.util.spec_from_file_location(f"{name}_script", _SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_final(root, rid, val_tss, test_tss=0.4, best_epoch=1):
    paths = RunPaths(root, rid)
    paths.run_dir.mkdir(parents=True, exist_ok=True)
    paths.final.write_text(json.dumps({"run_id": rid, "val": {"tss": val_tss}, "test": {"tss": test_tss},
                                       "best_epoch": best_epoch}))
    for split in ("val", "test"):
        paths.predictions(split).write_text("row,prob\n")
    return paths


def _run_lines(root):
    """The queue.log lines of runs (the disk-space lines left out)."""
    lines = (root / "reports" / "queue.log").read_text().splitlines()
    return [line for line in lines if "disk_free_bytes=" not in line]


def _fake_metrics(root, rid, seconds):
    paths = RunPaths(root, rid)
    paths.run_dir.mkdir(parents=True, exist_ok=True)
    paths.metrics.write_text("".join(json.dumps({"epoch": i + 1, "seconds": s}) + "\n" for i, s in enumerate(seconds)))
    return paths


def test_done_runs_are_skipped(tmp_path):
    _fake_final(tmp_path, "B1_s0", val_tss=0.5)
    assert ("B1", 0) not in pending_runs(tmp_path, ["B1"]) and ("B1", 1) in pending_runs(tmp_path, ["B1"])


def test_b5_waits_for_candidates_then_takes_the_winner(tmp_path):
    assert resolve_b5(tmp_path) is None and not [r for r in pending_runs(tmp_path, ["B5"])]
    for name, tss in [("B5_t1", 0.40), ("B5_t3", 0.55), ("B5_t4", 0.30)]:
        _fake_final(tmp_path, f"{name}_s0", val_tss=tss)
    assert resolve_b5(tmp_path) == "B5_t3"
    assert pending_runs(tmp_path, ["B5"]) == [("B5_t3", 1), ("B5_t3", 2)]


def test_b5_is_unresolved_while_one_candidate_is_unfinished(tmp_path):
    for name in ("B5_t1", "B5_t3"):
        _fake_final(tmp_path, f"{name}_s0", val_tss=0.5)
    assert resolve_b5(tmp_path) is None


def test_a9_waits_for_its_seed_sources(tmp_path):
    _fake_final(tmp_path, "A5_s0", val_tss=0.5); _fake_final(tmp_path, "B7_s0", val_tss=0.5)
    assert pending_runs(tmp_path, ["A9"]) == [("A9", 0)]


def test_seed_filter_and_unknown_names(tmp_path):
    assert pending_runs(tmp_path, ["B1", "B4"], seeds=[2]) == [("B1", 2), ("B4", 2)]
    with pytest.raises(ValueError, match="Z9"):
        pending_runs(tmp_path, ["B1", "Z9"])


def test_cv_folds_add_seed_zero_fold_entries_for_a5_and_b7_only(tmp_path):
    _fake_final(tmp_path, "A5_s0_cv2", val_tss=0.5)
    pending = pending_runs(tmp_path, ["A5", "B7"], folds=5)
    assert [r for r in pending if len(r) == 3] == [("A5", 0, k) for k in (0, 1, 3, 4)] + [("B7", 0, k) for k in range(5)]
    assert ("A5", 1) in pending and ("B7", 2) in pending
    with pytest.raises(ValueError, match="A1"):
        pending_runs(tmp_path, ["A5", "A1"], folds=5)


def _anchor_harps(split):
    return set(split.meta["harpnum"].to_numpy()[split.windows[:, -1].numpy()].tolist())


def test_cv_folds_are_disjoint_by_harp(trainval_cache):
    pack = PackedSplit.open(trainval_cache / "trainval")
    harps = set(pack.meta["harpnum"].tolist())
    folds = harp_folds(pack.meta["harpnum"].to_numpy(), k=5)
    cfg = load_config("configs/B7.yaml")   # B7 reads raw fields, so the raw subset is checked too
    tested = []
    for k in range(5):
        data = load_split_data(cfg, trainval_cache, fold=k, device="cpu")
        test = data.test()
        sets = {name: set(split.meta["harpnum"].tolist()) for name, split in
                (("train", data.train), ("val", data.val), ("test", test))}
        assert all(_anchor_harps(split) == sets[name] for name, split in
                   (("train", data.train), ("val", data.val), ("test", test)))
        assert not sets["train"] & sets["val"] and not sets["train"] & sets["test"] and not sets["val"] & sets["test"]
        assert sets["train"] | sets["val"] | sets["test"] == harps
        assert sets["test"] == {h for h, f in folds.items() if f == k}
        assert sets["val"] == {h for h, f in folds.items() if f == (k + 1) % 5}
        tested.extend(sets["test"])
        # each subset row holds the trainval pack's data of the same record
        original = {(h, t): i for i, (h, t) in enumerate(zip(pack.meta["harpnum"], pack.meta["t_rec"]))}
        rows = [original[(h, t)] for h, t in zip(test.meta["harpnum"], test.meta["t_rec"])]
        np.testing.assert_array_equal(test.membership.numpy(), pack.membership[rows])
        np.testing.assert_array_equal(test.raw.numpy(), pack.raw[rows])
    assert sorted(tested) == sorted(harps)


def test_load_split_data_reads_real_and_synthetic_packs(tmp_path, packed_split):
    pack_dir = tmp_path / "pack"
    real, synthetic = tmp_path / "cache", tmp_path / "cache" / "syn_band2"
    for directory in (real, synthetic):
        directory.mkdir(parents=True, exist_ok=True)
        for split in ("train", "val", "test"):
            (directory / split).symlink_to(pack_dir, target_is_directory=True)
    raw_features = descriptor_features(packed_split.descriptors, packed_split.meta["scale"].to_numpy())
    FeatureStats(mean=np.zeros(raw_features.shape[1]), std=np.ones(raw_features.shape[1])).save(
        real / "feature_stats.json")

    cfg = load_config("configs/A4.yaml")
    data = load_split_data(cfg, real, device="cpu")
    np.testing.assert_allclose(data.train.features.numpy(), raw_features, rtol=1e-6)
    assert len(data.train) == len(data.val) == len(data.test()) == 7

    data = load_split_data(dataclasses.replace(cfg, dataset="syn_band2"), real, device="cpu")
    np.testing.assert_allclose(data.val.features.numpy(), FeatureStats.fit(raw_features).apply(raw_features),
                               rtol=1e-5, atol=1e-5)


def test_a9_init_paths_are_the_same_seed_best_checkpoints(tmp_path):
    with pytest.raises(FileNotFoundError, match="A5_s1, which is not finished"):
        a9_init_paths(load_config("configs/A9.yaml"), tmp_path, 1)
    a5 = _fake_final(tmp_path, "A5_s1", val_tss=0.5, best_epoch=7)
    b7 = _fake_final(tmp_path, "B7_s1", val_tss=0.5, best_epoch=12)
    cfg = load_config("configs/A9.yaml")
    with pytest.raises(FileNotFoundError, match="epoch_07.pt.*best checkpoint of A5_s1.*delete"):
        a9_init_paths(cfg, tmp_path, 1)
    for paths, epoch in ((a5, 7), (b7, 12)):
        paths.checkpoint_dir.mkdir(parents=True)
        (paths.checkpoint_dir / f"epoch_{epoch:02d}.pt").write_bytes(b"")
    assert a9_init_paths(cfg, tmp_path, 1) == {"a5": a5.checkpoint_dir / "epoch_07.pt",
                                               "b7": b7.checkpoint_dir / "epoch_12.pt"}


def test_epoch_seconds_comes_from_the_config_s_own_runs_only(tmp_path):
    assert epoch_seconds(tmp_path, "A5") == 3600.0
    for rid in ("smoke_s0", "B3_s0"):                       # other configs' runs never set A5's time
        _fake_metrics(tmp_path, rid, [50.0, 70.0]); _fake_final(tmp_path, rid, val_tss=0.5)
    assert epoch_seconds(tmp_path, "A5") == 3600.0
    _fake_metrics(tmp_path, "A5_s1", [100.0, 200.0])
    _fake_final(tmp_path, "A5_s1", val_tss=0.5)
    assert epoch_seconds(tmp_path, "A5") == 150.0


def test_epoch_seconds_counts_the_epochs_of_an_unfinished_run(tmp_path):
    paths = _fake_metrics(tmp_path, "A5_s0", [1000.0, 2000.0])     # interrupted after 2 epochs, no final.json
    assert not paths.final.exists()
    assert epoch_seconds(tmp_path, "A5") == 1500.0
    _fake_metrics(tmp_path, "A5_s1", [3000.0]); _fake_final(tmp_path, "A5_s1", val_tss=0.5)
    assert epoch_seconds(tmp_path, "A5") == 2000.0                   # every epoch line of A5, finished or not


def test_an_unfinished_run_s_epochs_drive_the_budget_gate(tmp_path, monkeypatch):
    clock = _FakeClock()
    _, runs = _fake_execution(monkeypatch, clock)
    _fake_metrics(tmp_path, "A1_s0", [3600.0, 3600.0])            # 1 h epochs, run stopped mid-way
    result = run_queue(tmp_path, tmp_path / "cache", ["A1"], budget_hours=1.1, clock=clock)
    assert runs == [] and result["skipped"] == 3 and result["pending"] == 3


def test_blocked_runs_name_what_they_wait_for(tmp_path):
    assert pending_runs(tmp_path, ["A9"]) == []
    assert blocked_runs(tmp_path, ["A9"]) == [(f"A9_s{s}", [f"A5_s{s}", f"B7_s{s}"]) for s in range(3)]
    _fake_final(tmp_path, "A5_s0", val_tss=0.5)
    assert blocked_runs(tmp_path, ["A9"], seeds=[0]) == [("A9_s0", ["B7_s0"])]
    _fake_final(tmp_path, "B5_t3_s0", val_tss=0.5)
    assert blocked_runs(tmp_path, ["B5"]) == [("B5_s1", ["B5_t1_s0", "B5_t4_s0"]), ("B5_s2", ["B5_t1_s0", "B5_t4_s0"])]


@pytest.mark.parametrize("only, waits", [
    ("A9", ["A9_s0 blocked waits for A5_s0, B7_s0", "A9_s2 blocked waits for A5_s2, B7_s2"]),
    ("B5", ["B5_s1 blocked waits for B5_t1_s0, B5_t3_s0, B5_t4_s0", "B5_s2 blocked waits for B5_t1_s0"]),
])
def test_a_queue_of_blocked_runs_exits_3_and_logs_the_wait(tmp_path, monkeypatch, only, waits):
    clock = _FakeClock()
    loads, runs = _fake_execution(monkeypatch, clock)
    script = _script("run_queue")
    assert script.main(["--root", str(tmp_path), "--cache", str(tmp_path / "cache"), "--only", only]) == 3
    assert loads == [] and runs == []
    log = (tmp_path / "reports" / "queue.log").read_text()
    assert all(wait in log for wait in waits)
    assert len(_run_lines(tmp_path)) == (3 if only == "A9" else 2)


def test_cpu_queue_keeps_tabular_configs_and_refuses_named_neural_ones():
    assert queue_names(None, "cpu") == ["B1", "B2", "B8"]
    assert queue_names(None, "cuda") == list(QUEUE_ORDER)
    with pytest.raises(ValueError, match="A5, B5"):
        queue_names(["B1", "A5", "B5"], "cpu")


class _FakeClock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


def _fake_execution(monkeypatch, clock, statuses=None, seconds=600.0):
    loads, runs = [], []

    def fake_load(cfg, cache, fold=None, device="cuda", placement="auto"):
        loads.append((cfg.name, fold))
        return object()

    def fake_execute(cfg, seed, root, data, device, fold=None, deadline=None, compile=None):
        rid = f"{cfg.name}_s{seed}" + ("" if fold is None else f"_cv{fold}")
        runs.append((rid, deadline))
        clock.now += seconds
        status = (statuses or {}).get(rid, "done")
        if status == "done":
            _fake_final(root, rid, val_tss={"B5_t1": 0.4, "B5_t3": 0.6}.get(cfg.name, 0.5), test_tss=0.3)
        return status

    monkeypatch.setattr(queue, "load_split_data", fake_load)
    monkeypatch.setattr(queue, "execute_run", fake_execute)
    return loads, runs


def test_queue_resolves_b5_in_one_session_and_reuses_the_loaded_data(tmp_path, monkeypatch):
    clock = _FakeClock()
    loads, runs = _fake_execution(monkeypatch, clock)
    result = run_queue(tmp_path, tmp_path / "cache", ["B5_t1", "B5_t3", "B5_t4", "B5"], clock=clock)
    assert [r for r, _ in runs] == ["B5_t1_s0", "B5_t3_s0", "B5_t4_s0", "B5_t3_s1", "B5_t3_s2"]
    assert {deadline for _, deadline in runs} == {1_000_000.0 + 11 * 3600}
    assert len(loads) == 1                                   # every B5 run reads the same split data
    assert result == {"done": 5, "stopped": 0, "skipped": 0, "failed": 0, "pending": 0}
    lines = _run_lines(tmp_path)
    assert len(lines) == 5 and "B5_t3_s2 done" in lines[-1] and "val_tss=0.6000 test_tss=0.3000" in lines[-1]


def test_first_neural_run_starts_on_a_fresh_root(tmp_path, monkeypatch):
    clock = _FakeClock()
    _, runs = _fake_execution(monkeypatch, clock)
    result = run_queue(tmp_path, tmp_path / "cache", ["A4"], budget_hours=11.0, clock=clock)
    assert [r for r, _ in runs] == ["A4_s0", "A4_s1", "A4_s2"]   # 1.2 x the 1 h default fits in 11 h
    assert result == {"done": 3, "stopped": 0, "skipped": 0, "failed": 0, "pending": 0}


def test_no_run_starts_when_an_epoch_does_not_fit(tmp_path, monkeypatch):
    clock = _FakeClock()
    _, runs = _fake_execution(monkeypatch, clock)
    _fake_metrics(tmp_path, "A1_s0", [3600.0]); _fake_final(tmp_path, "A1_s0", val_tss=0.5)   # 1 h per epoch
    result = run_queue(tmp_path, tmp_path / "cache", ["A1"], budget_hours=1.1, clock=clock)
    assert runs == []                                        # an epoch needs 1.2 h, only 1.1 h is left
    assert result == {"done": 0, "stopped": 0, "skipped": 2, "failed": 0, "pending": 2}
    log = (tmp_path / "reports" / "queue.log").read_text()
    assert "A1_s1 skipped" in log and "A1_s2 skipped" in log and "an epoch needs 1.20 h" in log


def test_a_stopped_run_ends_the_session(tmp_path, monkeypatch):
    clock = _FakeClock()
    _, runs = _fake_execution(monkeypatch, clock, statuses={"A4_s0": "stopped"})
    result = run_queue(tmp_path, tmp_path / "cache", ["A4", "B1"], clock=clock)
    assert [r for r, _ in runs] == ["A4_s0"]
    assert result == {"done": 0, "stopped": 1, "skipped": 0, "failed": 0, "pending": 6}
    assert "A4_s0 stopped" in (tmp_path / "reports" / "queue.log").read_text()


def test_queue_logs_a_failed_run_and_goes_on(tmp_path, monkeypatch):
    clock = _FakeClock()
    _fake_execution(monkeypatch, clock)

    def failing_execute(cfg, seed, root, data, device, fold=None, deadline=None, compile=None):
        if seed == 0:
            raise RuntimeError("boom")
        _fake_final(root, f"{cfg.name}_s{seed}", val_tss=0.5)
        return "done"

    monkeypatch.setattr(queue, "execute_run", failing_execute)
    result = run_queue(tmp_path, tmp_path / "cache", ["B1"], device="cpu", clock=clock)
    assert result == {"done": 2, "stopped": 0, "skipped": 0, "failed": 1, "pending": 1}
    assert "B1_s0 failed" in (tmp_path / "reports" / "queue.log").read_text()


def _checkpoint_files(paths, epochs):
    paths.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for epoch in epochs:
        (paths.checkpoint_dir / f"epoch_{epoch:02d}.pt").write_bytes(b"")


def _checkpoint_names(paths):
    return sorted(p.name for p in paths.checkpoint_dir.iterdir())


def test_queue_start_prunes_done_runs_to_their_best_checkpoint(tmp_path, monkeypatch):
    clock = _FakeClock()
    _fake_execution(monkeypatch, clock)
    done = _fake_final(tmp_path, "A4_s0", val_tss=0.5, best_epoch=2)
    _checkpoint_files(done, [1, 2, 3])
    running = RunPaths(tmp_path, "A4_s1")                    # not done: its checkpoints are kept for the resume
    _checkpoint_files(running, [4, 5])
    run_queue(tmp_path, tmp_path / "cache", ["B1"], device="cpu", clock=clock)
    assert _checkpoint_names(done) == ["epoch_02.pt"] and _checkpoint_names(running) == ["epoch_04.pt", "epoch_05.pt"]
    run_queue(tmp_path, tmp_path / "cache", ["B1"], device="cpu", clock=clock)     # idempotent
    assert _checkpoint_names(done) == ["epoch_02.pt"]


def test_run_experiment_prunes_a_done_run_without_loading_data(tmp_path, monkeypatch):
    clock = _FakeClock()
    loads, runs = _fake_execution(monkeypatch, clock)
    done = _fake_final(tmp_path, "A4_s0", val_tss=0.5, best_epoch=3)
    _checkpoint_files(done, [2, 3])
    assert queue.run_experiment(load_config("configs/A4.yaml"), 0, tmp_path, tmp_path / "cache", device="cpu") == "done"
    assert _checkpoint_names(done) == ["epoch_03.pt"] and loads == [] and runs == []


def test_a_failed_run_is_logged_even_when_freeing_its_data_raises(tmp_path, monkeypatch):
    clock = _FakeClock()
    _fake_execution(monkeypatch, clock)

    def failing_execute(cfg, seed, root, data, device, fold=None, deadline=None, compile=None):
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    def sticky_clear(self):
        if self.key is not None:
            raise RuntimeError("sticky CUDA error")

    monkeypatch.setattr(queue, "execute_run", failing_execute)
    monkeypatch.setattr(queue._DataCache, "clear", sticky_clear)
    with pytest.raises(RuntimeError, match="sticky"):
        run_queue(tmp_path, tmp_path / "cache", ["B1"], device="cpu", clock=clock)
    lines = _run_lines(tmp_path)
    assert len(lines) == 1 and "B1_s0 failed" in lines[0]    # the queue aborted after the failed line


def test_queue_logs_the_free_disk_space_and_warns_below_5_gb(tmp_path, monkeypatch):
    clock = _FakeClock()
    _fake_execution(monkeypatch, clock)
    usage = type(shutil.disk_usage(tmp_path))
    monkeypatch.setattr(queue.shutil, "disk_usage", lambda path: usage(100 * 10**9, 90 * 10**9, 10 * 10**9))
    run_queue(tmp_path, tmp_path / "cache", ["B1"], device="cpu", clock=clock)
    first = (tmp_path / "reports" / "queue.log").read_text().splitlines()[0]
    assert f"disk_free_bytes={10 * 10**9} (10.0 GB)" in first
    assert "WARNING" not in (tmp_path / "reports" / "queue.log").read_text()

    monkeypatch.setattr(queue.shutil, "disk_usage", lambda path: usage(100 * 10**9, 96 * 10**9, 4 * 10**9))
    result = run_queue(tmp_path, tmp_path / "cache", ["B1"], device="cpu", clock=clock)
    log = (tmp_path / "reports" / "queue.log").read_text()
    assert f"disk_free_bytes={4 * 10**9}" in log and "WARNING only 4.0 GB free" in log
    assert result["failed"] == 0                             # a warning only: the queue does not abort


def test_cuda_run_lines_carry_the_memory_in_use_and_cpu_lines_do_not(tmp_path, monkeypatch):
    clock = _FakeClock()
    _fake_execution(monkeypatch, clock, statuses={"A4_s1": "stopped"})
    monkeypatch.setattr(queue.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(queue.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(queue.torch.cuda, "memory_allocated", lambda: 3 * 2**20)
    monkeypatch.setattr(queue.torch.cuda, "memory_reserved", lambda: 5 * 2**20)
    run_queue(tmp_path / "gpu", tmp_path / "cache", ["A4"], device="cuda", clock=clock)
    lines = _run_lines(tmp_path / "gpu")
    assert [line.split()[1:3] for line in lines] == [["A4_s0", "done"], ["A4_s1", "stopped"]]
    assert all(line.endswith("cuda_alloc_mb=3 cuda_reserved_mb=5") for line in lines)
    run_queue(tmp_path / "cpu", tmp_path / "cache", ["B1"], device="cpu", clock=clock)
    log = (tmp_path / "cpu" / "reports" / "queue.log").read_text()
    assert "cuda_alloc_mb" not in log and "cuda_reserved_mb" not in log


def test_placement_reaches_the_device_splits_and_the_data_key(tmp_path, packed_split):
    cache = tmp_path / "cache"
    cache.mkdir()
    for split in ("train", "val", "test"):
        (cache / split).symlink_to(tmp_path / "pack", target_is_directory=True)
    raw = descriptor_features(packed_split.descriptors, packed_split.meta["scale"].to_numpy())
    FeatureStats.fit(raw).save(cache / "feature_stats.json")
    cfg = load_config("configs/A4.yaml")
    for placement, host in (("host", True), ("device", False), ("auto", False)):
        data = load_split_data(cfg, cache, device="cpu", placement=placement)
        assert data.train.pin_fallback is host and data.val.pin_fallback is host and data.test().pin_fallback is host
    assert queue.data_key(cfg, None, "host") != queue.data_key(cfg, None, "auto")


def test_scripts_pass_placement_and_no_compile(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(queue, "run_experiment", lambda *args, **kwargs: seen.append(kwargs) or "done")
    monkeypatch.setattr(queue, "run_queue", lambda *args, **kwargs: seen.append(kwargs) or {"failed": 0, "pending": 0})
    common = ["--root", str(tmp_path), "--cache", str(tmp_path / "cache"), "--device", "cpu"]
    run_experiment, run_queue_script = _script("run_experiment"), _script("run_queue")
    assert run_experiment.main([*common, "--config", "configs/A4.yaml", "--seed", "0"]) == 0
    assert run_experiment.main([*common, "--config", "configs/A4.yaml", "--seed", "0", "--placement", "host",
                                "--no-compile"]) == 0
    assert run_queue_script.main([*common, "--only", "B1"]) == 0
    assert run_queue_script.main([*common, "--only", "B1", "--placement", "device", "--no-compile"]) == 0
    assert [(k["placement"], k["compile"]) for k in seen] == [("auto", None), ("host", False), ("auto", None),
                                                              ("device", False)]
    with pytest.raises(SystemExit):
        run_experiment.main([*common, "--config", "configs/A4.yaml", "--seed", "0", "--placement", "pinned"])


def test_compile_parity_script_prints_the_difference_and_both_tss(tmp_path, packed_split, capsys):
    from mtfsolarnet.train import train_run

    cache = tmp_path / "cache"
    cache.mkdir()
    for split in ("train", "val", "test"):
        (cache / split).symlink_to(tmp_path / "pack", target_is_directory=True)
    raw = descriptor_features(packed_split.descriptors, packed_split.meta["scale"].to_numpy())
    FeatureStats.fit(raw).save(cache / "feature_stats.json")
    config = tmp_path / "tiny.yaml"
    config.write_text(Path("configs/A4.yaml").read_text().replace("name: A4", "name: tiny") + "epochs: 1\n")
    cfg = load_config(config)
    root = tmp_path / "root"
    script = _script("check_compile_parity")
    args = ["--config", str(config), "--seed", "0", "--root", str(root), "--cache", str(cache), "--device", "cpu"]
    assert script.main(args) == 2                             # not finished yet
    assert train_run(cfg, 0, load_split_data(cfg, cache, device="cpu"), RunPaths(root, "tiny_s0"), "cpu") == "done"
    capsys.readouterr()
    assert script.main(args) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("run=tiny_s0 best_epoch=1 val_samples=7 device=cpu")
    assert out[1] == "max_abs_prob_diff=0.000e+00 tolerance=1e-04"
    assert out[2].startswith("threshold=") and "tss_eager=" in out[2] and "tss_compiled=" in out[2]
    assert out[3] == "PASS"


def test_scripts_print_usage(capsys):
    for name in ("run_experiment", "run_queue", "check_compile_parity"):
        with pytest.raises(SystemExit) as exit_info:
            _script(name).main(["--help"])
        assert exit_info.value.code == 0 and "usage" in capsys.readouterr().out


def test_run_experiment_exits_3_when_stopped(tmp_path, monkeypatch):
    clock = _FakeClock()
    _fake_execution(monkeypatch, clock, statuses={"A4_s0": "stopped"})
    script = _script("run_experiment")
    args = ["--root", str(tmp_path), "--cache", str(tmp_path / "cache"), "--config", "configs/A4.yaml",
            "--device", "cpu"]
    assert script.main([*args, "--seed", "0"]) == 3
    assert script.main([*args, "--seed", "1"]) == 0


def test_run_queue_script_exit_codes(tmp_path, monkeypatch):
    clock = _FakeClock()
    _fake_execution(monkeypatch, clock)
    script = _script("run_queue")
    args = ["--root", str(tmp_path), "--cache", str(tmp_path / "cache"), "--device", "cpu"]
    assert script.main([*args, "--only", "B1,A5"]) == 2      # neural config refused on the CPU
    assert script.main([*args, "--only", "B1"]) == 0


def test_queue_order_has_every_main_config():
    names = {p.stem for p in Path("configs").glob("*.yaml")}
    assert set(QUEUE_ORDER) - {"B5"} <= names
