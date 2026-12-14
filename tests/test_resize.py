import numpy as np

from mtfsolarnet import resize


def test_output_is_square_and_float32():
    field = np.random.default_rng(0).normal(size=(200, 320)).astype(np.float32)
    out, geo = resize.to_model_resolution(field, size=128)
    assert out.shape == (128, 128) and out.dtype == np.float32
    assert (geo.height, geo.width) == (200, 320)
    assert geo.pad_top == 60 and geo.pad_left == 0
    assert np.isclose(geo.scale, 320 / 128)


def test_sign_and_location_preserved():
    field = np.zeros((64, 128), np.float32)
    field[:, :64] = 800.0
    field[:, 64:] = -800.0
    out, _ = resize.to_model_resolution(field, size=32)
    assert out[16, 4] > 0 and out[16, 27] < 0


def test_nan_becomes_zero():
    field = np.full((50, 50), np.nan, np.float32)
    field[10:20, 10:20] = 300.0
    reference = np.nan_to_num(field, nan=0.0)
    out, _ = resize.to_model_resolution(field, size=16)
    expected, _ = resize.to_model_resolution(reference, size=16)
    assert np.array_equal(out, expected)
    all_nan, _ = resize.to_model_resolution(np.full((8, 8), np.nan, np.float32), size=4)
    assert not all_nan.any()


def test_total_unsigned_flux_ignores_nan():
    field = np.array([[1.0, -2.0], [np.nan, 3.0]], np.float32)
    assert resize.total_unsigned_flux(field) == 6.0


def test_total_unsigned_flux_treats_inf_as_zero():
    field = np.array([[1.0, np.inf], [-np.inf, 3.0]], np.float32)
    assert resize.total_unsigned_flux(field) == 4.0
