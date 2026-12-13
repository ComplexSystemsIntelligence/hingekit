import numpy as np
import pytest

from hingekit import datasets, free_run, narx_regressors


def test_narx_regressors_layout():
    y = np.arange(10.0)
    u = 100.0 + np.arange(10.0)
    X, target = narx_regressors(y, u, n_y=2, n_u=2, delay=2)
    # lag = max(2, 2 + 2 - 1) = 3, so the first target is y(3)
    assert target[0] == 3.0
    assert list(X[0]) == [2.0, 1.0, 101.0, 100.0]
    assert X.shape == (7, 4)
    Xa, ta = narx_regressors(y, n_y=1)
    assert Xa.shape == (9, 1) and ta[0] == 1.0


def test_free_run_reproduces_a_linear_system():
    rng = np.random.default_rng(0)
    u = rng.normal(size=60)
    y = np.zeros(60)
    for k in range(2, 60):
        y[k] = 0.6 * y[k - 1] - 0.1 * y[k - 2] + 0.5 * u[k - 1]

    def model(row):
        return row @ np.array([0.6, -0.1, 0.5])

    simulated = free_run(model, y[:2], u, n_y=2, n_u=1, delay=1)
    assert np.allclose(simulated, y)
    clipped = free_run(model, y[:2], u, n_y=2, n_u=1, delay=1, clip=(-0.1, 0.1))
    assert clipped[2:].min() >= -0.1 and clipped[2:].max() <= 0.1


def test_dynamics_validation():
    y = np.arange(5.0)
    with pytest.raises(ValueError, match="delay"):
        narx_regressors(y, y, delay=0)
    with pytest.raises(ValueError, match="at least one"):
        narx_regressors(y, n_y=0)
    with pytest.raises(ValueError, match="samples"):
        narx_regressors(y, y[:-1])
    with pytest.raises(ValueError, match="more than"):
        narx_regressors(y, n_y=5)
    with pytest.raises(ValueError, match="y_init"):
        free_run(lambda r: r[:, 0], [], y, n_y=1)
    with pytest.raises(ValueError, match="n_steps"):
        free_run(lambda r: r[:, 0], [1.0], n_y=1)


def test_generators_are_reproducible():
    X1, y1 = datasets.make_hinge(50, random_state=3)
    X2, y2 = datasets.make_hinge(50, random_state=3)
    assert np.array_equal(X1, X2) and np.array_equal(y1, y2)
    Xs, ys = datasets.make_sinc_surface(100, random_state=0)
    assert Xs.shape == (100, 2) and np.all(np.abs(ys) <= 1.0)
    ham = datasets.make_hammerstein(100, random_state=0)
    assert np.allclose(ham.y[1:], 0.9 * ham.y[:-1] + 0.1 * ham.u[:-1] ** 2)


def test_rmse_and_intercept_helpers_validate_shapes():
    from hingekit import rmse
    from hingekit._utils import add_intercept

    assert rmse([1.0, 2.0], [1.0, 4.0]) == pytest.approx(np.sqrt(2.0))
    with pytest.raises(ValueError, match="Shape mismatch"):
        rmse([1.0, 2.0], [1.0])
    assert add_intercept(np.zeros((3, 2))).shape == (3, 3)
    with pytest.raises(ValueError, match="2-dimensional"):
        add_intercept(np.zeros(3))


def test_free_run_needs_room_for_its_starting_values():
    # QA L8: n_steps below the number of starting values ended in a broadcast error.
    with pytest.raises(ValueError, match="n_steps must be at least 3"):
        free_run(lambda row: [0.0], [1.0, 2.0, 3.0], np.zeros(2), n_y=2, n_u=1, delay=3)
    out = free_run(lambda row: [0.0], [1.0, 2.0, 3.0], np.zeros(3), n_y=2, n_u=1, delay=3)
    np.testing.assert_allclose(out, [1.0, 2.0, 3.0])
