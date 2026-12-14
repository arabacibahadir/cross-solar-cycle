import numpy as np

from mtfsolarnet import descriptors, tiers


def test_descriptor_names_has_16_unique_entries():
    assert len(descriptors.DESCRIPTOR_NAMES) == 16
    assert len(set(descriptors.DESCRIPTOR_NAMES)) == 16


def test_descriptors_zero_for_empty_tier(dipole_field):
    tier = tiers.compute_tier(dipole_field, 500)
    d = descriptors.tier_descriptors(dipole_field, tier)
    assert d.shape == (16,) and d.dtype == np.float32
    assert np.all(d == 0)


def test_descriptors_consistent_with_masks(dipole_field):
    tier = tiers.compute_tier(dipole_field, 50)
    d = descriptors.tier_descriptors(dipole_field, tier)
    names = descriptors.DESCRIPTOR_NAMES
    assert d[names.index("mpil_px")] == tier.mpil.sum()
    assert d[names.index("ropi_area_px")] == tier.ropi.sum()
    assert d[names.index("mpil_count")] >= 1
    assert 0 < d[names.index("convexity_ratio")] <= 1.0
    assert 0 < d[names.index("ropi_bbox_ratio")] <= 1.0
    assert 0 < d[names.index("aspect_ratio")] <= 1.0
    assert d[names.index("ropi_unsigned_flux")] >= d[names.index("mpil_unsigned_flux")]


def test_descriptors_finite_for_nan_field(dipole_field):
    field = dipole_field.copy()
    field[::7, ::5] = np.nan
    tier = tiers.compute_tier(field, 50)
    assert np.all(np.isfinite(descriptors.tier_descriptors(field, tier)))


def test_all_tier_descriptors_shape(dipole_field):
    out = descriptors.all_tier_descriptors(dipole_field, tiers.compute_all_tiers(dipole_field))
    assert out.shape == (4, 16)


def test_mpil_count_is_one_for_a_diagonal_line():
    shape = (16, 16)
    mpil = np.zeros(shape, dtype=bool)
    for i in range(7):
        mpil[4 + i, 4 + i] = True
    ropi = mpil.copy()
    hull = np.zeros(shape, dtype=bool)
    tier = tiers.TierMasks(threshold=50, ropi=ropi, mpil=mpil, hull=hull)
    d = descriptors.tier_descriptors(np.zeros(shape, dtype=np.float32), tier)
    assert d[descriptors.DESCRIPTOR_NAMES.index("mpil_count")] == 1
