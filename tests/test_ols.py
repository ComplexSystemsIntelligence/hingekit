import numpy as np
import pytest

from hingekit.ols import error_reduction_ratios, forward_selection


def test_orthogonal_regressors_give_exact_shares(rng):
    Q, _ = np.linalg.qr(rng.normal(size=(60, 3)))
    y = 3.0 * Q[:, 0] + 1.0 * Q[:, 1]
    err = error_reduction_ratios(Q, y)
    assert err == pytest.approx([0.9, 0.1, 0.0], abs=1e-12)
    result = forward_selection(Q, y)
    assert list(result.order[:2]) == [0, 1]
    assert result.cumulative[-1] == pytest.approx(1.0)


def test_error_reduction_ratios_sum_to_explained_share(rng):
    P = rng.normal(size=(80, 5))
    y = P @ np.array([1.0, -2.0, 0.5, 0.0, 3.0]) + 0.1 * rng.normal(size=80)
    residual = y - P @ np.linalg.lstsq(P, y, rcond=None)[0]
    explained = 1.0 - (residual @ residual) / (y @ y)
    assert error_reduction_ratios(P, y).sum() == pytest.approx(explained)
    assert forward_selection(P, y).err.sum() == pytest.approx(explained)


def test_forward_selection_is_order_independent(rng):
    P = rng.normal(size=(100, 6))
    y = P @ rng.normal(size=6)
    perm = rng.permutation(6)
    base = forward_selection(P, y)
    shuffled = forward_selection(P[:, perm], y)
    assert list(perm[shuffled.order]) == list(base.order)
    assert np.allclose(shuffled.err, base.err)


def test_forward_selection_skips_dependent_columns(rng):
    a = rng.normal(size=50)
    b = rng.normal(size=50)
    P = np.column_stack([a, 2.0 * a, b])
    result = forward_selection(P, a + b)
    assert len(result.order) == 2
    assert 2 in result.order


def test_centering_ignores_a_constant_regressor(rng):
    x = rng.normal(size=70)
    P = np.column_stack([np.ones(70), x])
    y = 10.0 + 0.1 * x
    assert np.argmax(error_reduction_ratios(P, y)) == 0
    centered = forward_selection(P, y, center=True)
    assert list(centered.order) == [1]


def test_n_select_and_validation(rng):
    P = rng.normal(size=(30, 4))
    y = rng.normal(size=30)
    assert len(forward_selection(P, y, 2).order) == 2
    with pytest.raises(ValueError, match="n_select"):
        forward_selection(P, y, 9)
    with pytest.raises(ValueError, match="rows"):
        forward_selection(P, y[:-1])
    assert np.all(error_reduction_ratios(P, np.zeros(30)) == 0)
