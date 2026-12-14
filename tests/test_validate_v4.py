import io

import h5py
import numpy as np

from mtfsolarnet import validate_v4 as v4


def _v4_file(pos: np.ndarray, neg: np.ndarray, **extra: np.ndarray) -> io.BytesIO:
    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        f["pos"] = pos.astype(np.uint8)
        f["neg"] = neg.astype(np.uint8)
        f["pos_neg"] = pos.astype(np.int8) - neg.astype(np.int8)
        for name, mask in extra.items():
            f[name] = mask.astype(np.uint8)
    buf.seek(0)
    return buf


def test_dice_and_iou_basic():
    a = np.zeros((4, 4), bool)
    a[:2] = True
    b = np.zeros((4, 4), bool)
    b[1:3] = True
    assert v4.dice(a, b) == 0.5 and v4.iou(a, b) == 1 / 3
    e = np.zeros((4, 4), bool)
    assert v4.dice(e, e) == 1.0 and v4.iou(e, e) == 1.0


def test_tolerant_dice_forgives_a_one_pixel_shift_only():
    line = np.zeros((20, 20), bool)
    line[10, 2:18] = True
    assert v4.tolerant_dice(line, np.roll(line, 1, axis=0)) == 1.0
    assert v4.tolerant_dice(line, np.roll(line, 2, axis=0)) == 0.0
    e = np.zeros((20, 20), bool)
    assert v4.tolerant_dice(e, e) == 1.0 and v4.tolerant_dice(line, e) == 0.0


def test_parse_v4_member_matches_the_archive_layout():
    name = "6677/hmi.sharp_cea_720s.6677.20160713_014800_TAI.magnetogram.h5"
    assert v4.parse_v4_member(name) == (6677, "20160713_014800")
    assert v4.parse_v4_member("6677") is None
    assert v4.parse_v4_member("6677/hmi.sharp_cea_720s.6678.20160713_014800_TAI.magnetogram.h5") is None
    assert v4.parse_v4_member("6677/hmi.sharp_cea_720s.6677.20160713_014800_TAI.RoPI.png") is None


def test_load_v4_native_reads_pos_and_neg_as_bool():
    pos = np.zeros((55, 112), bool)
    pos[10:20, 30:40] = True
    neg = np.zeros((55, 112), bool)
    neg[30:40, 60:80] = True
    out = v4.load_v4_native(_v4_file(pos, neg))
    assert set(out) == {"pos", "neg"}
    assert out["pos"].dtype == bool and out["pos"].shape == (55, 112)
    np.testing.assert_array_equal(out["pos"], pos)
    np.testing.assert_array_equal(out["neg"], neg)


def test_resample_v4_returns_a_model_resolution_mask():
    native = np.zeros((64, 32), bool)
    native[10:31, 5:26] = True
    out = v4.resample_v4(native)
    assert out.dtype == bool and out.shape == (128, 128)
    assert out.sum() > 0
    assert not out[0, 0] and not out[-1, -1]


def test_our_polarity_thresholds_and_drops_small_components():
    raw = np.zeros((128, 128), np.float16)
    raw[10:20, 10:20] = 150      # 100 px positive region: kept
    raw[50:60, 50:60] = -300     # 100 px negative region: kept
    raw[90:92, 90:92] = 500      # 4 px positive speck: below the 14-px filter
    raw[100:110, 100:110] = 99   # below the 100 G threshold
    out = v4.our_polarity(raw)
    assert out["pos"].sum() == 100 and out["pos"][10:20, 10:20].all()
    assert out["neg"].sum() == 100 and out["neg"][50:60, 50:60].all()


def test_compare_record_perfect_match_and_flip_check():
    pos = np.zeros((128, 128), bool)
    pos[10:30, 10:20] = True
    neg = np.zeros((128, 128), bool)
    neg[10:30, 40:60] = True
    ours = {"pos": pos, "neg": neg}
    assert v4.compare_record(ours, {"pos": pos, "neg": neg}) == {
        "pos_dice": 1.0, "pos_iou": 1.0, "neg_dice": 1.0, "neg_iou": 1.0, "union_dice": 1.0}
    flipped = {"pos": np.flipud(pos), "neg": np.flipud(neg)}
    assert v4.compare_record(ours, flipped)["union_dice"] < 1.0
    assert v4.compare_record(ours, flipped, flip=True)["union_dice"] == 1.0


def test_load_v4_native_reads_region_masks_when_present():
    pos = np.zeros((40, 60), bool)
    pos[5:15, 5:15] = True
    ropi = np.zeros((40, 60), bool)
    ropi[10:20, 10:30] = True
    out = v4.load_v4_native(_v4_file(pos, ~pos, ropi=ropi))
    assert set(out) == {"pos", "neg", "ropi"}
    np.testing.assert_array_equal(out["ropi"], ropi)


def test_resample_v4_keeps_a_thin_line_only_in_line_mode():
    native = np.zeros((173, 342), bool)
    native[86, 50:300] = True    # a 1-px PIL; downsampling by ~2.7 averages it to ~0.37
    assert not v4.resample_v4(native).any()
    line = v4.resample_v4(native, line=True)
    assert line.any() and line.sum() < 3 * 128


def _membership(ropi, mpil, hull) -> np.ndarray:
    """A membership stack with only the θ=100 bit set."""
    return np.stack([m.astype(np.uint8) << v4.TIER_100_BIT for m in (ropi, mpil, hull)])


def test_compare_masks_reads_the_100g_bit_and_marks_missing_v4_masks():
    ropi = np.zeros((128, 128), bool)
    ropi[20:40, 20:60] = True
    pil = np.zeros((128, 128), bool)
    pil[30, 25:55] = True
    hull = np.zeros((128, 128), bool)
    hull[28:33, 25:55] = True
    membership = _membership(ropi, pil, hull) | 1  # bit 0 (another tier) must be ignored
    out = v4.compare_masks(membership, {"ropi": ropi, "pil": np.roll(pil, 1, axis=0)})
    assert out["ropi_dice"] == 1.0 and out["ropi_v4"] and out["ropi_ours"]
    assert out["mpil_dice"] == 0.0 and out["mpil_dice_tol1"] == 1.0
    assert np.isnan(out["hull_dice"]) and not out["hull_v4"] and out["hull_ours"]
