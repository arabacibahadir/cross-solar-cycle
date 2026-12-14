import numpy as np
import pytest

from mtfsolarnet import tiers


def test_polarity_masks_are_disjoint_and_signed(dipole_field):
    pos, neg = tiers.polarity_masks(dipole_field, 100)
    assert pos.dtype == bool and neg.dtype == bool
    assert not (pos & neg).any()
    assert pos[64, 48] and not pos[64, 80]
    assert neg[64, 80] and not neg[64, 48]


def test_remove_small_components_drops_below_14_px():
    mask = np.zeros((32, 32), bool)
    mask[2:4, 2:8] = True          # 12 px -> removed
    mask[10:14, 10:14] = True      # 16 px -> kept
    out = tiers.remove_small_components(mask)
    assert not out[2:4, 2:8].any()
    assert out[10:14, 10:14].all()


def test_remove_small_components_on_empty_mask_returns_empty():
    out = tiers.remove_small_components(np.zeros((8, 8), bool))
    assert not out.any()


def test_dilate_grows_a_point_to_a_4x4_block():
    mask = np.zeros((16, 16), bool)
    mask[8, 8] = True
    out = tiers.dilate(mask)
    assert out.sum() == 16


def test_ropi_exists_at_50_and_not_at_500(dipole_field):
    assert tiers.region_of_polarity_inversion(dipole_field, 50).any()
    assert not tiers.region_of_polarity_inversion(dipole_field, 500).any()


def test_ropi_sits_on_the_inversion_line(dipole_field):
    ropi = tiers.region_of_polarity_inversion(dipole_field, 50)
    cols = np.where(ropi.any(axis=0))[0]
    assert abs(cols.mean() - 64) < 2.0


def test_fill_gaps_closes_a_one_pixel_hole():
    mask = np.ones((9, 9), bool)
    mask[4, 4] = False
    assert tiers.fill_gaps(mask)[4, 4]


def test_keep_flux_fraction_drops_the_weakest_component():
    field = np.zeros((20, 20), np.float32)
    mask = np.zeros((20, 20), bool)
    mask[2:6, 2:6] = True
    field[2:6, 2:6] = 1000.0       # 16 px * 1000 = 16000 (99%)
    mask[12:14, 12:14] = True
    field[12:14, 12:14] = 10.0     # 4 px * 10 = 40 (<1%)
    out = tiers.keep_flux_fraction(mask, field, fraction=0.95)
    assert out[2:6, 2:6].all()
    assert not out[12:14, 12:14].any()


def test_keep_flux_fraction_keeps_everything_when_needed():
    field = np.ones((20, 20), np.float32)
    mask = np.zeros((20, 20), bool)
    mask[2:6, 2:6] = True
    mask[12:16, 12:16] = True
    out = tiers.keep_flux_fraction(mask, field, fraction=0.95)
    assert out.sum() == 32


def test_mpil_is_thin_and_inside_ropi(dipole_field):
    ropi = tiers.fill_gaps(tiers.region_of_polarity_inversion(dipole_field, 50))
    mpil = tiers.polarity_inversion_line(ropi)
    assert mpil.any()
    assert (mpil & ~ropi).sum() == 0
    assert mpil.sum() < 0.5 * ropi.sum()


def test_convex_hull_contains_mpil_and_is_empty_for_empty(dipole_field):
    tier = tiers.compute_tier(dipole_field, 50)
    assert (tier.mpil & ~tier.hull).sum() == 0
    assert not tiers.convex_hull(np.zeros((8, 8), bool)).any()


def test_empty_tier_is_all_false(dipole_field):
    tier = tiers.compute_tier(dipole_field, 500)
    assert tier.threshold == 500
    assert not tier.ropi.any() and not tier.mpil.any() and not tier.hull.any()


def test_compute_tier_ignores_nan(dipole_field):
    field = dipole_field.copy()
    field[:4, :] = np.nan
    tier = tiers.compute_tier(field, 50)
    assert tier.ropi.dtype == bool and tier.ropi.any()


def test_compute_all_tiers_is_ordered_and_roughly_nested(dipole_field):
    out = tiers.compute_all_tiers(dipole_field)
    assert [t.threshold for t in out] == [50, 100, 250, 500]
    assert out[1].ropi.sum() <= out[0].ropi.sum()


def test_fill_gaps_does_not_erode_masks_touching_the_border():
    mask = np.zeros((10, 10), bool)
    mask[:, 0:4] = True
    out = tiers.fill_gaps(mask)
    assert out.sum() == 40
    assert np.array_equal(out, mask)


def _masks_from_bits(bits):
    """bits: list of 4 ints (0/1) for a single pixel -> 4 masks of shape (1, 1)."""
    return [np.array([[bool(b)]]) for b in bits]


def test_pack_unpack_roundtrip():
    masks = _masks_from_bits([1, 1, 0, 1])
    packed = tiers.pack_membership(masks)
    assert packed.dtype == np.uint8 and packed[0, 0] == 0b1011
    back = tiers.unpack_membership(packed)
    assert [m[0, 0] for m in back] == [True, True, False, True]


def test_survival_and_onset_maps():
    packed = tiers.pack_membership(_masks_from_bits([0, 1, 1, 0]))
    assert tiers.survival_map(packed)[0, 0] == 3
    assert tiers.onset_map(packed)[0, 0] == 2
    empty = tiers.pack_membership(_masks_from_bits([0, 0, 0, 0]))
    assert tiers.survival_map(empty)[0, 0] == 0 and tiers.onset_map(empty)[0, 0] == 0


def test_band_masks_are_disjoint_and_cover_membership():
    packed = tiers.pack_membership(_masks_from_bits([1, 1, 0, 0]))
    bands = tiers.band_masks(packed)
    assert [b[0, 0] for b in bands] == [False, True, False, False]
    packed = tiers.pack_membership(_masks_from_bits([1, 1, 1, 1]))
    assert [b[0, 0] for b in tiers.band_masks(packed)] == [False, False, False, True]


def test_nonnested_fraction():
    packed = np.array([[0b0101, 0b0011, 0b0000, 0b1000]], dtype=np.uint8)
    assert tiers.nonnested_fraction(packed) == pytest.approx(1 / 3)


def test_membership_stack_shape_and_nesting(dipole_field):
    stack = tiers.membership_stack(tiers.compute_all_tiers(dipole_field))
    assert stack.shape == (3, 128, 128) and stack.dtype == np.uint8
    for i in range(3):
        assert 0.0 <= tiers.nonnested_fraction(stack[i]) <= 1.0


def test_remove_small_components_keeps_a_diagonal_line():
    mask = np.zeros((32, 32), bool)
    for i in range(20):
        mask[i, i] = True
    out = tiers.remove_small_components(mask)
    assert np.array_equal(out, mask)
