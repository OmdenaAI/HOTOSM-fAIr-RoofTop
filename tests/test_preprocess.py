import numpy as np

from fair_rooftop.preprocess import roof_weights, to_input


def test_to_input_shape_dtype():
    rgb = np.random.default_rng(0).integers(0, 256, (161, 161, 3), dtype=np.uint8)
    x = to_input(rgb)
    assert x.shape == (3, 224, 224) and x.dtype == np.float32


def test_to_input_is_normalised_not_0_255():
    rgb = np.random.default_rng(1).integers(0, 256, (300, 300, 3), dtype=np.uint8)
    assert np.abs(to_input(rgb)).max() < 3


def test_to_input_known_pixel():
    rgb = np.empty((100, 100, 3), np.uint8)
    rgb[:] = (124, 116, 104)  # about the ImageNet mean
    np.testing.assert_allclose(to_input(rgb), 0.0, atol=2e-2)


def test_roof_weights_full_and_empty():
    np.testing.assert_array_equal(roof_weights(np.ones((160, 160), bool)), np.ones((16, 16), np.float32))
    one = np.zeros((160, 160), bool)
    one[37, 91] = True
    w = roof_weights(one)
    assert w.shape == (16, 16) and w.dtype == np.float32
    assert w.sum() > 0
    assert np.count_nonzero(w) == 1


def test_roof_weights_left_half():
    mask = np.zeros((224, 224), bool)
    mask[:, :112] = True
    w = roof_weights(mask)
    np.testing.assert_allclose(w[:, :8], 1.0)
    np.testing.assert_allclose(w[:, 8:], 0.0)
