import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
import torch

from mtfsolarnet import tabular
from mtfsolarnet.config import load_config
from mtfsolarnet.runs import RunPaths, run_id
from mtfsolarnet.tabular import run_tabular, tabular_features


def _anchor_rows(split):
    return split.windows[:, -1].cpu().numpy()


def test_feature_sets(tiny_data):
    assert tabular_features(load_config("configs/B1.yaml"), tiny_data.train).shape[1] == 64
    assert tabular_features(load_config("configs/B2.yaml"), tiny_data.train).shape[1] == 112
    assert tabular_features(load_config("configs/B8.yaml"), tiny_data.train).shape[1] == 3


def test_features_are_read_at_the_anchor_rows(tiny_data):
    split = tiny_data.train
    rows = _anchor_rows(split)
    z = split.features.cpu().numpy()
    np.testing.assert_array_equal(tabular_features(load_config("configs/B1.yaml"), split), z[rows, :64])
    np.testing.assert_array_equal(tabular_features(load_config("configs/B2.yaml"), split), z[rows])


def test_size_features_are_log1p_of_height_width_and_flux(tiny_data):
    split = tiny_data.train
    rows = _anchor_rows(split)
    meta = split.meta.iloc[rows]
    expected = np.log1p(meta[["height", "width", "total_unsigned_flux"]].to_numpy(dtype=np.float64))
    got = tabular_features(load_config("configs/B8.yaml"), split)
    np.testing.assert_allclose(got, expected)
    assert np.isfinite(got).all()


def test_non_tabular_config_is_rejected(tiny_data):
    with pytest.raises(ValueError, match="tabular"):
        tabular_features(load_config("configs/B3.yaml"), tiny_data.train)


@pytest.mark.parametrize("name", ["B1", "B2", "B8"])
def test_tabular_run_writes_final_and_predictions(tiny_data, tmp_path, name):
    cfg = load_config(f"configs/{name}.yaml")
    paths = RunPaths(tmp_path, run_id(cfg, 0))
    assert run_tabular(cfg, 0, tiny_data, paths) == "done"
    assert paths.final.exists()
    for split, expected in (("val", len(tiny_data.val)), ("test", len(tiny_data.test()))):
        pred = pd.read_csv(paths.predictions(split))
        assert len(pred) == expected
        assert list(pred.columns) == ["row", "harpnum", "t_rec", "label_rank", "total_unsigned_flux", "noaa_num",
                                      "prob"]
        assert pred["prob"].between(0.0, 1.0).all()
    final = json.loads(paths.final.read_text())
    assert final["run_id"] == f"{name}_s0"
    assert final["config"]["tabular"] == cfg.tabular
    assert {"threshold", "val", "test"} <= final.keys()


def test_logistic_runs_are_deterministic_and_seed_independent(tiny_data, tmp_path):
    cfg = load_config("configs/B1.yaml")
    probs = []
    for seed in (0, 1):
        paths = RunPaths(tmp_path, run_id(cfg, seed))
        run_tabular(cfg, seed, tiny_data, paths)
        assert json.loads(paths.final.read_text())["deterministic"] is True
        probs.append(pd.read_csv(paths.predictions("test"))["prob"].to_numpy())
    np.testing.assert_array_equal(probs[0], probs[1])


def test_size_logreg_is_marked_deterministic(tiny_data, tmp_path):
    cfg = load_config("configs/B8.yaml")
    paths = RunPaths(tmp_path, run_id(cfg, 0))
    run_tabular(cfg, 0, tiny_data, paths)
    assert json.loads(paths.final.read_text())["deterministic"] is True


def test_xgboost_records_best_iteration_and_is_not_deterministic(tiny_data, tmp_path):
    cfg = load_config("configs/B2.yaml")
    paths = RunPaths(tmp_path, run_id(cfg, 0))
    run_tabular(cfg, 0, tiny_data, paths)
    final = json.loads(paths.final.read_text())
    assert final["deterministic"] is False
    assert 0 <= final["best_iteration"] < 2000


def test_finished_run_is_not_refitted(tiny_data, tmp_path, monkeypatch):
    cfg = load_config("configs/B1.yaml")
    paths = RunPaths(tmp_path, run_id(cfg, 0))
    run_tabular(cfg, 0, tiny_data, paths)
    before = paths.final.read_bytes()
    monkeypatch.setattr(tabular, "tabular_features", lambda *args: pytest.fail("a finished run was refitted"))
    assert run_tabular(cfg, 0, tiny_data, paths) == "done"
    assert paths.final.read_bytes() == before


def test_a_lost_prediction_csv_refits_the_run(tiny_data, tmp_path):
    cfg = load_config("configs/B1.yaml")
    paths = RunPaths(tmp_path, run_id(cfg, 0))
    run_tabular(cfg, 0, tiny_data, paths)
    before = pd.read_csv(paths.predictions("test"))
    paths.predictions("test").unlink()                      # final.json synced to Drive, the CSV did not
    assert run_tabular(cfg, 0, tiny_data, paths) == "done"
    pd.testing.assert_frame_equal(pd.read_csv(paths.predictions("test")), before)


def test_one_class_training_split_is_an_error(tiny_data, tmp_path):
    cfg = load_config("configs/B1.yaml")
    tiny_data.train.target.zero_()
    with pytest.raises(ValueError, match="both classes"):
        run_tabular(cfg, 0, tiny_data, RunPaths(tmp_path, run_id(cfg, 0)))


class _UnreadableStore:
    """A memory map stand-in that fails on any read: the tabular path must never touch the image store."""

    def __len__(self):
        raise AssertionError("the membership store was read")

    def __getitem__(self, key):
        raise AssertionError("the membership store was read")


@pytest.mark.parametrize("name", ["B1", "B2", "B8"])
def test_tabular_splits_never_read_or_allocate_membership(tmp_path, packed_split, monkeypatch, name):
    from mtfsolarnet import queue
    from mtfsolarnet.features import FeatureStats, descriptor_features
    from mtfsolarnet.pack import PackedSplit

    cache = tmp_path / "cache"
    cache.mkdir()
    for split in ("train", "val", "test"):
        (cache / split).symlink_to(tmp_path / "pack", target_is_directory=True)
    FeatureStats.fit(descriptor_features(packed_split.descriptors, packed_split.meta["scale"].to_numpy())).save(
        cache / "feature_stats.json")
    cfg = load_config(f"configs/{name}.yaml")
    full = queue.load_split_data(load_config("configs/B3.yaml"), cache, device="cpu")   # a neural split of the pack
    expected = tabular_features(cfg, full.train)

    real_open = PackedSplit.open
    monkeypatch.setattr(queue.PackedSplit, "open",
                        lambda directory: dataclasses.replace(real_open(directory), membership=_UnreadableStore()))
    data = queue.load_split_data(cfg, cache, device="cpu")
    for split in (data.train, data.val, data.test()):
        assert split.membership is None and "membership" not in split.batch(torch.arange(len(split)))
    np.testing.assert_array_equal(tabular_features(cfg, data.train), expected)
    np.testing.assert_array_equal(_anchor_rows(data.train), _anchor_rows(full.train))
    assert queue.data_key(cfg, None) != queue.data_key(load_config("configs/B3.yaml"), None)


def test_neural_training_refuses_a_split_without_membership(tiny_data, tmp_path):
    from dataclasses import replace

    from mtfsolarnet.train import train_run

    tiny_data.train.membership = None
    with pytest.raises(ValueError, match="membership"):
        train_run(replace(load_config("configs/A4.yaml"), epochs=1), 0, tiny_data, RunPaths(tmp_path, "r"), "cpu")


def test_tabular_final_json_records_provenance(tiny_data, tmp_path):
    cfg = load_config("configs/B2.yaml")
    paths = RunPaths(tmp_path, run_id(cfg, 0))
    run_tabular(cfg, 0, tiny_data, paths)
    provenance = json.loads(paths.final.read_text())["provenance"]
    assert set(provenance["splits"]) == {"train", "val", "test"}
    assert provenance["splits"]["test"]["pack_sha256"] == tiny_data.train.pack_digest
    assert provenance["versions"]["xgboost"] and provenance["versions"]["sklearn"]
