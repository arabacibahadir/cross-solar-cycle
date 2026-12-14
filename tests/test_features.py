import numpy as np
import pytest

from mtfsolarnet.features import FEATURE_DIM, FeatureStats, descriptor_features


def test_extensive_descriptors_are_rescaled_then_log1p():
    desc = np.zeros((1, 4, 16), np.float32)
    desc[0, 0, 2] = 10.0
    desc[0, 0, 3] = 4.0
    out = descriptor_features(desc, np.array([2.0]))
    assert out.shape == (1, 112) and out.dtype == np.float32
    assert out[0, 2] == pytest.approx(np.log1p(40.0))  # area x scale^2
    assert out[0, 3] == pytest.approx(np.log1p(8.0))  # perimeter x scale
    assert out[0, 64 + 2] == pytest.approx(np.log1p(40.0))  # t1 - t2 difference, t2 is zero


def test_every_extensive_index_uses_its_scale_power():
    desc = np.zeros((1, 4, 16), np.float32)
    desc[0, 0, :6] = 5.0
    out = descriptor_features(desc, np.array([3.0]))
    powers = [0, 1, 2, 1, 2, 1]
    for index, power in enumerate(powers):
        assert out[0, index] == pytest.approx(np.log1p(5.0 * 3.0**power)), index


def test_intensive_descriptors_are_unchanged():
    desc = np.zeros((1, 4, 16), np.float32)
    desc[0, 1, 6] = 0.8
    desc[0, 1, 9] = 0.3
    out = descriptor_features(desc, np.array([3.0]))
    assert out[0, 16 + 6] == pytest.approx(0.8) and out[0, 16 + 9] == pytest.approx(0.3)


def test_differences_are_adjacent_tiers_of_the_transformed_values():
    rng = np.random.default_rng(1)
    desc = rng.uniform(0, 5, size=(7, 4, 16)).astype(np.float32)
    out = descriptor_features(desc, rng.uniform(1, 3, size=7))
    tiers = out[:, :64].reshape(7, 4, 16)
    for k in range(3):
        assert np.allclose(out[:, 64 + 16 * k: 80 + 16 * k], tiers[:, k] - tiers[:, k + 1], atol=1e-6)
    assert FEATURE_DIM == 112


def test_constant_feature_scales_to_zero():
    x = np.ones((50, 112), np.float32)
    x[:, 0] = np.arange(50)
    z = FeatureStats.fit(x).apply(x)
    assert np.isfinite(z).all() and np.all(z[:, 1:] == 0) and z[:, 0].std() == pytest.approx(1.0, rel=1e-3)


def test_stats_round_trip(tmp_path):
    s = FeatureStats.fit(np.random.default_rng(0).normal(size=(20, 112)).astype(np.float32))
    s.save(tmp_path / "s.json")
    t = FeatureStats.load(tmp_path / "s.json")
    assert np.array_equal(s.mean, t.mean) and np.array_equal(s.std, t.std)
