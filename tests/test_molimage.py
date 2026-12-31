import numpy as np
import molimage as m


def test_dice_bounds_and_empty_masks():
    a = np.array([True, False])
    assert m.dice(a, a) == 1.0
    assert m.dice(a, ~a) == 0.0
    empty = np.zeros(2, dtype=bool)
    assert m.dice(empty, empty) == 1.0


def test_phantom_shape_and_mask_type():
    clean, mask = m.phantom(np.random.default_rng(0))
    assert clean.shape == (m.SIZE, m.SIZE)
    assert mask.shape == clean.shape
    assert mask.dtype == np.bool_
    assert mask.any()


def test_feature_matrix_has_six_maps():
    clean, _ = m.phantom(np.random.default_rng(1))
    assert m.features(clean).shape == (m.SIZE * m.SIZE, 6)


def test_lower_dose_is_noisier():
    clean, _ = m.phantom(np.random.default_rng(0))
    error = lambda dose: np.abs(m.acquire(clean, dose, np.random.default_rng(1)) - clean).mean()
    assert error(0.1) > error(1.0)
