import numpy as np
import pytest
import torch

from mtfsolarnet.constants import RAW_CLIP_G
from mtfsolarnet.data import DeviceSplit, build_input, needs_pin_fallback
from mtfsolarnet.features import FeatureStats, descriptor_features
from mtfsolarnet.tiers import band_masks
from mtfsolarnet.windows import build_windows


def _stats(p):
    return FeatureStats.fit(descriptor_features(p.descriptors, p.meta["scale"].to_numpy()))


def test_bands_match_numpy_band_masks():
    rng = np.random.default_rng(0)
    m = rng.integers(0, 16, size=(2, 1, 3, 128, 128), dtype=np.uint8)
    out = build_input("bands", torch.from_numpy(m))
    assert out.shape == (2, 4, 3, 128, 128) and out.dtype == torch.float32
    for sample in range(2):
        for channel in range(3):
            for b, ref in enumerate(band_masks(m[sample, 0, channel])):
                assert torch.equal(out[sample, b, channel].bool(), torch.from_numpy(ref))


def test_bits_0011_are_band_2_only():
    m = torch.zeros(1, 1, 3, 128, 128, dtype=torch.uint8)
    m[0, 0, 0, 5, 5] = 0b0011
    out = build_input("bands", m)
    assert out[0, :, 0, 5, 5].tolist() == [0, 1, 0, 0]
    assert build_input("tiers", m)[0, :, 0, 5, 5].tolist() == [1, 1, 0, 0]


def test_top_bit_is_band_4_and_tier_4():
    m = torch.zeros(1, 1, 3, 128, 128, dtype=torch.uint8)
    m[0, 0, 2, 7, 9] = 0b1111
    assert build_input("bands", m)[0, :, 2, 7, 9].tolist() == [0, 0, 0, 1]
    assert build_input("tiers", m)[0, :, 2, 7, 9].tolist() == [1, 1, 1, 1]


def test_concat_and_single_tier_shapes():
    m = torch.zeros(3, 3, 3, 128, 128, dtype=torch.uint8)
    assert build_input("concat", m).shape == (3, 36, 128, 128)
    assert build_input("tier2", m).shape == (3, 9, 128, 128)
    with pytest.raises(ValueError):
        build_input("tier5", m)
    with pytest.raises(ValueError):
        build_input("nonsense", m)


def test_channel_order_is_tier_major_then_frame_major():
    m = torch.zeros(1, 2, 3, 128, 128, dtype=torch.uint8)
    m[0, 1, 2, 0, 0] = 0b0100          # frame 1, channel 2 (CH), tier 3 only
    flat = build_input("concat", m)[0, :, 0, 0]
    assert flat.nonzero().flatten().tolist() == [2 * 6 + 1 * 3 + 2]
    assert build_input("tier3", m)[0, :, 0, 0].nonzero().flatten().tolist() == [1 * 3 + 2]
    assert build_input("tiers", m)[0, 2, :, 0, 0].nonzero().flatten().tolist() == [1 * 3 + 2]


def test_batch_gathers_window(packed_split):
    p = packed_split
    ds = DeviceSplit(p, build_windows(p.meta), "m1", _stats(p), "cpu", frames=3, need_raw=True, need_seq=True)
    assert len(ds) == 7 and ds.pin_fallback is False
    b = ds.batch(torch.tensor([len(ds) - 1]))
    assert b["membership"].shape == (1, 3, 3, 128, 128) and b["target"].tolist() == [1.0]
    for frame, row in enumerate((9, 10, 11)):
        assert torch.equal(b["membership"][0, frame], torch.from_numpy(np.array(p.membership[row])))
    assert b["seq"].shape == (1, 12, 112) and b["valid"].all() and b["seq"].dtype == torch.float32
    assert b["last_features"].shape == (1, 112) and torch.equal(b["last_features"], b["seq"][:, -1])
    assert b["row"].tolist() == [11] and b["row"].dtype == torch.int64
    assert b["raw"].shape == (1, 1, 128, 128) and b["raw"].dtype == torch.float32 and b["raw"].abs().max() <= 1.0
    expected = np.asarray(p.raw[11], np.float32) / RAW_CLIP_G
    assert np.allclose(b["raw"][0, 0].numpy(), expected)


def test_features_are_z_scored_train_features(packed_split):
    p = packed_split
    stats = _stats(p)
    ds = DeviceSplit(p, build_windows(p.meta), "m1", stats, "cpu", need_seq=True)
    expected = stats.apply(descriptor_features(p.descriptors, p.meta["scale"].to_numpy()))
    b = ds.batch(torch.arange(len(ds)))
    assert np.allclose(b["last_features"].numpy(), expected[b["row"].numpy()], atol=1e-6)


def test_leading_window_slots_are_invalid(packed_split):
    p = packed_split
    ds = DeviceSplit(p, build_windows(p.meta), "m1", _stats(p), "cpu", frames=12, need_seq=True)
    b = ds.batch(torch.tensor([0]))                     # anchor hour 5: hours -6 .. -1 are missing
    assert b["valid"][0].tolist() == [False] * 6 + [True] * 6
    assert b["seq"][0, :6].abs().sum() == 0 and b["membership"][0, :6].sum() == 0
    assert torch.equal(b["membership"][0, 6], torch.from_numpy(np.array(p.membership[0])))


def test_missing_frames_are_zero(packed_split_with_gap):
    p = packed_split_with_gap
    ds = DeviceSplit(p, build_windows(p.meta), "m1", _stats(p), "cpu", frames=3, need_seq=True)
    b = ds.batch(torch.tensor([len(ds) - 1]))           # anchor hour 11, hour 10 missing
    assert b["row"].tolist() == [10]
    assert b["membership"][0, 1].sum() == 0
    assert torch.equal(b["membership"][0, 0], torch.from_numpy(np.array(p.membership[9])))
    assert torch.equal(b["membership"][0, 2], torch.from_numpy(np.array(p.membership[10])))
    assert b["seq"][0, 10].abs().sum() == 0 and not b["valid"][0, 10] and b["valid"][0, 11]


def test_raw_is_not_loaded_unless_needed(packed_split):
    p = packed_split
    ds = DeviceSplit(p, build_windows(p.meta), "m1", _stats(p), "cpu")
    b = ds.batch(torch.tensor([0]))
    assert "raw" not in b and ds.raw is None
    assert "seq" not in b and "valid" not in b
    assert b["membership"].shape == (1, 1, 3, 128, 128)


def test_rows_are_chunk_copied_exactly(packed_split, monkeypatch):
    import mtfsolarnet.data as data

    monkeypatch.setattr(data, "COPY_CHUNK_ROWS", 5)       # 12 rows -> chunks of 5, 5, 2
    p = packed_split
    ds = DeviceSplit(p, build_windows(p.meta), "m1", _stats(p), "cpu", need_raw=True)
    assert torch.equal(ds.membership, torch.from_numpy(np.array(p.membership)))
    assert torch.equal(ds.raw, torch.from_numpy(np.array(p.raw)))
    assert ds.features.shape == (12, 112) and ds.features.dtype == torch.float32


def test_targets_follow_the_task(packed_split):
    p = packed_split
    w = build_windows(p.meta)
    assert DeviceSplit(p, w, "c1", _stats(p), "cpu").batch(torch.tensor([6]))["target"].tolist() == [1.0]
    b = DeviceSplit(p, w, "class4", _stats(p), "cpu").batch(torch.tensor([0, 6]))
    assert b["target"].tolist() == [0, 2] and b["target"].dtype == torch.int64


def test_pin_fallback_threshold_is_85_percent_of_free_memory():
    assert needs_pin_fallback(required=851, free=1000)
    assert not needs_pin_fallback(required=850, free=1000)


def test_host_placement_matches_default_batches(packed_split):
    p = packed_split
    w, stats = build_windows(p.meta), _stats(p)
    kwargs = dict(frames=3, need_raw=True, need_seq=True)
    default = DeviceSplit(p, w, "m1", stats, "cpu", **kwargs)
    host = DeviceSplit(p, w, "m1", stats, "cpu", placement="host", **kwargs)
    assert default.pin_fallback is False and host.pin_fallback is True
    idx = torch.tensor([6, 0, 3])
    expected, got = default.batch(idx), host.batch(idx)
    assert expected.keys() == got.keys()
    for key in expected:
        assert torch.equal(expected[key], got[key]), key


def test_device_placement_never_falls_back_and_bad_placement_is_rejected(packed_split):
    p = packed_split
    w, stats = build_windows(p.meta), _stats(p)
    assert DeviceSplit(p, w, "m1", stats, "cpu", placement="device").pin_fallback is False
    with pytest.raises(ValueError):
        DeviceSplit(p, w, "m1", stats, "cpu", placement="gpu")


def test_windows_and_targets_do_not_alias_the_callers_array(packed_split):
    p = packed_split
    w = build_windows(p.meta)
    ds = DeviceSplit(p, w, "m1", _stats(p), "cpu")
    w[:] = -1
    assert (ds.windows >= 0).any()


def test_missing_slot_stays_zero_when_row_zero_is_not_finite(packed_split):
    p = packed_split
    ds = DeviceSplit(p, build_windows(p.meta), "m1", _stats(p), "cpu", frames=12, need_seq=True)
    ds.features[0] = float("nan")
    b = ds.batch(torch.tensor([0]))                     # slots 0-5 are missing and read the clamped row 0
    assert torch.isfinite(b["seq"][0, :6]).all() and b["seq"][0, :6].abs().sum() == 0
