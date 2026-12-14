import dataclasses
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from mtfsolarnet import synthetic
from mtfsolarnet.constants import IMAGE_SIZE, RAW_CLIP_G, THRESHOLDS_G
from mtfsolarnet.pack import META_COLUMNS, PACK_FILES, PackedSplit
from mtfsolarnet.synthetic import NOISE_G, SIGNAL_AMPLITUDE, synthetic_field, write_synthetic
from mtfsolarnet.tiers import compute_all_tiers


def test_signal_never_reaches_the_next_tier():
    for band in (2, 3):
        lo, hi = SIGNAL_AMPLITUDE[band]
        assert THRESHOLDS_G[band - 1] < lo and hi + 3 * NOISE_G < THRESHOLDS_G[band]


def test_labels_are_roughly_balanced():
    rng = np.random.default_rng(1)
    labels = [synthetic_field(rng, 2)[1] for _ in range(400)]
    assert 0.35 < np.mean(labels) < 0.65                # P(n_sig >= 2) = 0.5


@pytest.mark.parametrize("band", [2, 3])
def test_planted_band_structure(band):
    # one signal bipole and no distractor: the mask pipeline sees it at tier k* but never at tier k*+1
    rng = np.random.default_rng(band)
    seen, above = 0, 0
    n = 25
    for _ in range(n):
        field, label = synthetic_field(rng, band, n_signal=1, n_distractor=0)
        assert label == 0
        tiers = compute_all_tiers(field)
        seen += int(tiers[band - 1].mpil.any())
        above += int(tiers[band].ropi.any() or tiers[band].mpil.any())
    assert seen / n >= 0.7
    assert above == 0


@pytest.mark.parametrize("band", [2, 3])
def test_signal_survives_the_flux_cut_beside_distractors(band):
    # full fields: a signal bipole shows up at tier k* even next to 1-3 distractors (95 % flux rule of the pipeline),
    # never reaches tier k*+1, and the distractors give MPIL at every tier
    rng = np.random.default_rng(10 + band)
    seen, signals, above, all_tiers, n = 0, 0, 0, 0, 50
    for _ in range(n):
        field, layout, n_signal = synthetic.draw_field(rng, band)
        tiers = compute_all_tiers(field)
        all_tiers += int(all(t.mpil.any() for t in tiers))
        for center, _, length, width in layout[:n_signal]:
            near = np.hypot(synthetic._YY - center[0], synthetic._XX - center[1]) <= synthetic._extent(length, width)
            signals += 1
            seen += int((tiers[band - 1].mpil & near).any())
            above += int(((tiers[band].ropi | tiers[band].mpil) & near).any())
    assert seen / signals >= 0.75       # measured 0.89 (band 2) and 0.93 (band 3) on 200 fields
    assert above == 0
    assert all_tiers / n >= 0.85        # measured 0.94 and 0.935


def test_distractors_reach_the_top_tier_and_bipoles_do_not_overlap():
    rng = np.random.default_rng(3)
    field, label = synthetic_field(rng, 2, n_signal=0, n_distractor=3)
    assert label == 0 and field.shape == (IMAGE_SIZE, IMAGE_SIZE) and field.dtype == np.float32
    assert compute_all_tiers(field)[-1].ropi.any()
    layout = synthetic._draw_layout(np.random.default_rng(4), 3, 3)
    assert len(layout) == 6
    for i, (c1, _, l1, w1) in enumerate(layout):
        assert synthetic.CENTER_MARGIN_PX <= min(c1) and max(c1) <= IMAGE_SIZE - synthetic.CENTER_MARGIN_PX
        for c2, _, l2, w2 in layout[:i]:
            assert np.hypot(*(c1 - c2)) >= synthetic._extent(l1, w1) + synthetic._extent(l2, w2)


def test_flat_bipole_is_antisymmetric_and_flat_topped():
    field = synthetic.flat_bipole((64, 64), 0.0, 20.0, 7.0, 300.0)
    # at angle 0 the shared edge runs along x, so the two rectangles lie above and below it
    assert field[64 - 3, 64] == pytest.approx(300.0, abs=1.0) and field[64 + 3, 64] == pytest.approx(-300.0, abs=1.0)
    assert field[64 + 12, 64] == pytest.approx(0.0, abs=1.0)    # beyond the width of 7 px
    assert field[64, 64 + 14] == pytest.approx(0.0, abs=1.0)    # beyond half the length of 20 px


def test_write_synthetic_layout(tmp_path):
    write_synthetic(tmp_path / "syn", 2, n=30, split_sizes=(20, 5, 5), chunk_size=10)
    p = PackedSplit.open(tmp_path / "syn" / "val")
    assert p.membership.shape == (5, 3, 128, 128) and set(p.meta["label_rank"]) <= {0, 2}
    assert p.membership.dtype == np.uint8 and p.raw.dtype == np.float16 and p.descriptors.shape == (5, 4, 16)
    assert list(p.meta.columns) == list(META_COLUMNS)
    assert p.meta["harpnum"].tolist() == [20, 21, 22, 23, 24]
    assert (p.meta["noaa_num"] == 1).all() and (p.meta["scale"] == 1.0).all()
    assert np.array_equal(p.meta["label_peak_flux"] > 0, p.meta["label_rank"] == 2)
    assert np.abs(np.asarray(p.raw, dtype=np.float32)).max() <= RAW_CLIP_G
    assert len(PackedSplit.open(tmp_path / "syn" / "train")) == 20
    assert len(PackedSplit.open(tmp_path / "syn" / "test")) == 5
    assert not (tmp_path / "syn" / "chunks").exists()


def _read_packs(directory):
    return {(split, name): (directory / split / name).read_bytes()
            for split in ("train", "val", "test") for name in PACK_FILES}


def test_make_synthetic_resumes_from_chunks(tmp_path, monkeypatch):
    real = synthetic.synthetic_field
    seen = []

    def spy(rng, band, *args, **kwargs):
        seen.append(len(seen))
        if fail_at is not None and len(seen) - 1 == fail_at:
            raise RuntimeError("killed")
        return real(rng, band, *args, **kwargs)

    monkeypatch.setattr(synthetic, "synthetic_field", spy)
    fail_at = 15
    kwargs = dict(n=30, split_sizes=(14, 8, 8), chunk_size=10, seed=7)
    with pytest.raises(RuntimeError, match="killed"):
        write_synthetic(tmp_path / "resumed", 3, **kwargs)
    assert sorted(p.name for p in (tmp_path / "resumed" / "chunks").glob("chunk_*.npz")) == ["chunk_000.npz"]
    assert not (tmp_path / "resumed" / "train").exists()

    fail_at, seen[:] = None, []
    write_synthetic(tmp_path / "resumed", 3, **kwargs)
    assert len(seen) == 20                                  # chunks 001 and 002 only
    write_synthetic(tmp_path / "uninterrupted", 3, **kwargs)
    assert _read_packs(tmp_path / "resumed") == _read_packs(tmp_path / "uninterrupted")

    seen[:] = []
    write_synthetic(tmp_path / "resumed", 3, **kwargs)      # a finished directory is left alone
    assert seen == []


def _interrupt_after_first_chunk(monkeypatch, directory, band, **kwargs):
    """Start a 20-sample run in `directory` that dies in the second chunk, leaving a finished chunk_000."""
    real = synthetic.synthetic_field
    calls = []

    def dying(rng, planted_band, *args, **kw):
        calls.append(1)
        if len(calls) == 12:
            raise RuntimeError("killed")
        return real(rng, planted_band, *args, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(synthetic, "synthetic_field", dying)
        with pytest.raises(RuntimeError, match="killed"):
            write_synthetic(directory, band, n=20, split_sizes=(10, 5, 5), chunk_size=10, **kwargs)
    assert (directory / "chunks" / "chunk_000.npz").exists()


def test_stale_chunk_of_another_seed_is_regenerated(tmp_path, monkeypatch):
    _interrupt_after_first_chunk(monkeypatch, tmp_path / "stale", 2, seed=1)
    write_synthetic(tmp_path / "stale", 2, n=20, split_sizes=(10, 5, 5), chunk_size=10, seed=2)
    write_synthetic(tmp_path / "fresh", 2, n=20, split_sizes=(10, 5, 5), chunk_size=10, seed=2)
    assert _read_packs(tmp_path / "stale") == _read_packs(tmp_path / "fresh")


def test_stale_chunk_of_another_generator_setting_is_regenerated(tmp_path, monkeypatch):
    _interrupt_after_first_chunk(monkeypatch, tmp_path / "stale", 2, seed=1)
    monkeypatch.setitem(synthetic.SIGNAL_AMPLITUDE, 2, (140.0, 210.0))
    write_synthetic(tmp_path / "stale", 2, n=20, split_sizes=(10, 5, 5), chunk_size=10, seed=1)
    write_synthetic(tmp_path / "fresh", 2, n=20, split_sizes=(10, 5, 5), chunk_size=10, seed=1)
    assert _read_packs(tmp_path / "stale") == _read_packs(tmp_path / "fresh")


def test_chunk_with_wrong_shapes_is_regenerated(tmp_path, monkeypatch):
    _interrupt_after_first_chunk(monkeypatch, tmp_path / "run", 2, seed=1)
    path = tmp_path / "run" / "chunks" / "chunk_000.npz"
    with np.load(path) as z:
        arrays = {key: z[key] for key in z.files}
    arrays["raw"] = arrays["raw"][:5]
    np.savez_compressed(path, **arrays)
    params = str(arrays["params"])
    assert not synthetic._chunk_is_current(path, params, 10)
    write_synthetic(tmp_path / "run", 2, n=20, split_sizes=(10, 5, 5), chunk_size=10, seed=1)
    write_synthetic(tmp_path / "fresh", 2, n=20, split_sizes=(10, 5, 5), chunk_size=10, seed=1)
    assert _read_packs(tmp_path / "run") == _read_packs(tmp_path / "fresh")


def test_leftover_chunk_dir_of_a_finished_pack_is_removed(tmp_path):
    write_synthetic(tmp_path / "syn", 2, n=4, split_sizes=(2, 1, 1), chunk_size=2)
    (tmp_path / "syn" / "chunks").mkdir()
    (tmp_path / "syn" / "chunks" / "chunk_000.npz").write_bytes(b"")
    write_synthetic(tmp_path / "syn", 2, n=4, split_sizes=(2, 1, 1), chunk_size=2)
    assert not (tmp_path / "syn" / "chunks").exists()


def test_the_bands_draw_independent_fields(tmp_path):
    kwargs = dict(n=2, split_sizes=(1, 1, 0), chunk_size=2, seed=5)
    write_synthetic(tmp_path / "b2", 2, **kwargs)
    write_synthetic(tmp_path / "b3", 3, **kwargs)
    assert not np.array_equal(PackedSplit.open(tmp_path / "b2" / "train").membership,
                              PackedSplit.open(tmp_path / "b3" / "train").membership)


def test_distractor_layout_carries_no_information_on_the_label():
    # the layout of all six slots is drawn before the counts are applied, so where and how large the distractors
    # are must not depend on n_sig (an earlier redraw scheme pushed them outwards by about 8 px as n_sig grew)
    rng = np.random.default_rng(21)
    centre = np.array([IMAGE_SIZE / 2, IMAGE_SIZE / 2])
    distance = {False: [], True: []}
    size = {False: [], True: []}
    for _ in range(300):
        n_signal, n_distractor = int(rng.integers(0, 4)), int(rng.integers(1, 4))
        layout = synthetic._draw_layout(rng, n_signal, n_distractor)
        for c, _, length, width in layout[n_signal:]:
            distance[n_signal >= 2].append(np.hypot(*(c - centre)))
            size[n_signal >= 2].append(synthetic._extent(length, width))
    assert abs(np.mean(distance[True]) - np.mean(distance[False])) < 4.0
    assert abs(np.mean(size[True]) - np.mean(size[False])) < 0.7


def test_worker_pool_gives_the_same_packs(tmp_path):
    kwargs = dict(n=4, split_sizes=(2, 1, 1), chunk_size=2, seed=3)
    write_synthetic(tmp_path / "one", 2, **kwargs)
    write_synthetic(tmp_path / "two", 2, workers=2, **kwargs)
    assert _read_packs(tmp_path / "one") == _read_packs(tmp_path / "two")


def test_rejects_bad_arguments(tmp_path):
    with pytest.raises(ValueError, match="planted_band"):
        write_synthetic(tmp_path, 1, n=3, split_sizes=(1, 1, 1))
    with pytest.raises(ValueError, match="split_sizes"):
        write_synthetic(tmp_path, 2, n=4, split_sizes=(1, 1, 1))


@pytest.mark.parametrize("band", [2, 3])
def test_synthetic_configs_mirror_a4_and_a3(band):
    from mtfsolarnet.config import load_config
    from mtfsolarnet.runs import run_id

    configs = Path(__file__).resolve().parents[1] / "configs"
    for model in ("A4", "A3"):
        real, syn = load_config(configs / f"{model}.yaml"), load_config(configs / f"SYN{band}_{model}.yaml")
        assert syn.dataset == f"syn_band{band}" and (syn.window, syn.min_valid) == (1, 1)
        assert dataclasses.replace(syn, name=real.name, dataset="real", window=real.window,
                                   min_valid=real.min_valid) == real
        assert run_id(syn, 0) != run_id(real, 0)


def test_make_synthetic_script_writes_packs_the_queue_loads(tmp_path):
    from mtfsolarnet.config import load_config
    from mtfsolarnet.queue import load_split_data

    spec = importlib.util.spec_from_file_location("make_synthetic_script",
                                                  Path(__file__).resolve().parents[1] / "scripts" / "make_synthetic.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    script.main(["--cache", str(tmp_path), "--bands", "3", "--n", "20", "--chunk-size", "10"])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["syn_band3"]
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "SYN3_A4.yaml")
    data = load_split_data(cfg, tmp_path, device="cpu")
    assert len(data.train) == 14 and len(data.val) == 3 and len(data.test()) == 3
