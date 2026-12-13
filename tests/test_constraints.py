import numpy as np
import pytest

from hingekit import HingingHyperplaneTree, constraints, fit_hinge, narx_regressors
from hingekit.datasets import make_water_heater


def _planes(tree):
    return np.vstack([node.hinge.theta for node in tree.nodes_])


def test_coefficient_bounds_layout():
    A, b = constraints.coefficient_bounds(3, 1, lower=-1.0, upper=2.0)
    assert A.shape == (4, 8) and b.tolist() == [2.0, 2.0, 1.0, 1.0]
    theta = np.arange(8.0)
    # rows: upper bound for plane 1 and plane 2, then lower bound for both
    assert (A @ theta).tolist() == [1.0, 5.0, -1.0, -5.0]


def test_monotone_constraint_is_honoured_by_every_node():
    rng = np.random.default_rng(0)
    X = rng.uniform(-2.0, 2.0, size=(600, 2))
    # the true slope in x0 is negative on part of the range
    y = np.abs(X[:, 0]) + 0.5 * X[:, 1] + 0.05 * rng.standard_normal(600)
    free = HingingHyperplaneTree(max_depth=1, random_state=0).fit(X, y)
    assert _planes(free)[:, 0].min() < -0.5
    bound = HingingHyperplaneTree(
        max_depth=1, constraints=constraints.monotone(2, 0), random_state=0
    ).fit(X, y)
    assert _planes(bound)[:, 0].min() >= -1e-7
    decreasing = fit_hinge(X, y, constraints=constraints.monotone(2, 0, increasing=False))
    assert decreasing.hinge.theta[:, 0].max() <= 1e-7


def test_shared_coefficients_give_equal_columns():
    rng = np.random.default_rng(1)
    X = rng.uniform(-1.0, 1.0, size=(400, 3))
    y = np.maximum(X[:, 0], -X[:, 0]) + 0.3 * X[:, 1] - 0.2 * X[:, 2]
    fit = fit_hinge(X, y, equality_constraints=constraints.shared_coefficients(3, [1, 2]))
    assert np.allclose(fit.hinge.theta[0, 1:3], fit.hinge.theta[1, 1:3], atol=1e-8)
    assert abs(fit.hinge.theta[0, 0] - fit.hinge.theta[1, 0]) > 1.0


def test_gain_bounds_hold_for_every_local_model_of_a_narx_tree():
    record = make_water_heater(1500, random_state=0)
    X, y = narx_regressors(record.y, record.u, n_y=2, n_u=2, delay=3)
    free = HingingHyperplaneTree(max_depth=1, random_state=0).fit(X, y)

    def gains(tree):
        planes = _planes(tree)
        return planes[:, 2:4].sum(axis=1) / (1.0 - planes[:, :2].sum(axis=1))

    assert gains(free).max() > 25.0
    A, b = constraints.gain_bounds(2, 2, lower=5.0, upper=25.0)
    tree = HingingHyperplaneTree(max_depth=1, constraints=(A, b), random_state=0).fit(X, y)
    assert np.all(
        b[:, None] + 1e-6 >= A @ np.vstack([n.hinge.theta.ravel() for n in tree.nodes_]).T
    )
    assert gains(tree).min() >= 5.0 - 1e-4 and gains(tree).max() <= 25.0 + 1e-4


def test_combine_and_validation():
    A, b = constraints.combine(
        constraints.monotone(2, 0), constraints.coefficient_bounds(2, 1, upper=1.0)
    )
    assert A.shape == (4, 6) and b.shape == (4,)
    with pytest.raises(ValueError, match="at least one"):
        constraints.combine()
    with pytest.raises(ValueError, match="lower and upper"):
        constraints.coefficient_bounds(2, 0)
    with pytest.raises(ValueError, match="must not exceed"):
        constraints.coefficient_bounds(2, 0, lower=1.0, upper=0.0)
    with pytest.raises(ValueError, match="feature must lie"):
        constraints.monotone(2, 2)
    with pytest.raises(ValueError, match="n_features"):
        constraints.monotone(0, 0)
    with pytest.raises(ValueError, match="empty"):
        constraints.shared_coefficients(2, [])
    with pytest.raises(ValueError, match="past output"):
        constraints.gain_bounds(0, 1, upper=1.0)
    with pytest.raises(ValueError, match="lower and upper"):
        constraints.gain_bounds(1, 1)
    with pytest.raises(ValueError, match="must not exceed"):
        constraints.gain_bounds(1, 1, lower=2.0, upper=1.0)
    with pytest.raises(ValueError, match="margin"):
        constraints.gain_bounds(1, 1, upper=1.0, margin=0.0)


def _v_shape(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, size=(200, 1))
    return x, np.abs(x[:, 0]) + 0.02 * rng.standard_normal(200)


@pytest.mark.parametrize("init", ["gk", "random"])
def test_a_constraint_on_one_plane_does_not_depend_on_the_start(init):
    # Which cluster a start numbers first is arbitrary; the fit tries both numberings.
    x, y = _v_shape()
    first_plane_rises = (np.array([[-1.0, 0.0, 0.0, 0.0]]), np.zeros(1))
    for seed in range(8):
        fit = fit_hinge(x, y, constraints=first_plane_rises, init=init, random_state=seed)
        assert fit.hinge.theta[0, 0] >= -1e-9  # the constraint holds as written
        assert fit.rmse < 0.03  # and the hinge is found: without the fix some starts gave 0.24


@pytest.mark.parametrize("init", ["gk", "random"])
def test_a_constraint_that_orders_the_planes_does_not_depend_on_the_start(init):
    x, y = _v_shape()
    first_not_steeper = (np.array([[1.0, 0.0, -1.0, 0.0]]), np.zeros(1))
    for seed in range(8):
        fit = fit_hinge(x, y, constraints=first_not_steeper, init=init, random_state=seed)
        assert fit.hinge.theta[0, 0] <= fit.hinge.theta[1, 0] + 1e-9
        assert fit.rmse < 0.03


def test_only_constraints_that_tell_the_planes_apart_are_tried_both_ways():
    from hingekit.hinge import _treats_planes_differently

    alike = [
        (constraints.monotone(3, 1), None, 4),
        (constraints.coefficient_bounds(3, 0, lower=-1.0, upper=2.0), None, 4),
        (constraints.gain_bounds(2, 2, lower=0.0, upper=42.0), None, 5),
        (
            constraints.combine(
                constraints.monotone(3, 1),
                constraints.coefficient_bounds(3, 0, lower=-1.0, upper=2.0),
            ),
            None,
            4,
        ),
        (None, constraints.shared_coefficients(4, [0, 1]), 5),
        (None, None, 3),
    ]
    assert not any(_treats_planes_differently(*case) for case in alike)
    one_plane = (np.array([[-1.0, 0.0, 0.0, 0.0]]), np.zeros(1))
    ordering = (np.array([[1.0, 0.0, -1.0, 0.0]]), np.zeros(1))
    assert _treats_planes_differently(one_plane, None, 2)
    assert _treats_planes_differently(ordering, None, 2)
    assert _treats_planes_differently(None, one_plane, 2)


def test_constraints_that_treat_the_planes_alike_give_the_same_fit_as_before():
    # The second numbering is tried only when it can matter, so nothing else changes.
    x, y = _v_shape()
    plain = fit_hinge(x, y, random_state=3)
    bounded = fit_hinge(
        x,
        y,
        constraints=constraints.coefficient_bounds(1, 0, lower=-5.0, upper=5.0),
        random_state=3,
    )
    np.testing.assert_allclose(bounded.hinge.theta, plain.hinge.theta, atol=1e-8)


def test_nodes_with_very_few_samples_respect_the_constraints():
    # Fewer samples than two planes need: one plane used to be fitted without the constraints.
    x = np.linspace(0.0, 1.0, 5)[:, None]
    y = 1.0 - x[:, 0]
    fit = fit_hinge(x, y, constraints=constraints.monotone(1, 0))
    assert np.all(fit.hinge.theta[:, 0] >= -1e-9)
    np.testing.assert_allclose(fit.hinge.theta, [[0.0, 0.5], [0.0, 0.5]], atol=1e-6)
    np.testing.assert_allclose(fit_hinge(x, y).hinge.theta, [[-1.0, 1.0], [-1.0, 1.0]], atol=1e-9)

    rng = np.random.default_rng(0)
    X = rng.uniform(0.0, 4.0, size=(60, 1))
    target = 1.0 - np.exp(-1.5 * X[:, 0]) + 0.15 * rng.standard_normal(60)
    tree = HingingHyperplaneTree(
        max_depth=4, min_samples_leaf=2, constraints=constraints.monotone(1, 0), random_state=0
    ).fit(X, target)
    assert min(node.n_samples for node in tree.nodes_) < 6  # such nodes do occur here
    assert all(np.all(node.hinge.theta[:, 0] >= -1e-9) for node in tree.nodes_)


def test_constraints_that_cannot_be_satisfied_raise():
    # QA H1: contradictory constraints gave a model that broke them, without a word.
    rng = np.random.default_rng(0)
    X = rng.uniform(-1.0, 1.0, size=(200, 1))
    y = np.abs(X[:, 0])
    rising_and_falling = constraints.combine(
        constraints.monotone(1, 0), constraints.coefficient_bounds(1, 0, upper=-1.0)
    )
    with pytest.raises(ValueError, match="cannot all be satisfied"):
        HingingHyperplaneTree(max_depth=0, constraints=rising_and_falling, random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="cannot all be satisfied"):
        fit_hinge(X, y, constraints=rising_and_falling)
    two_values = (np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]), np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="cannot all be satisfied"):
        HingingHyperplaneTree(max_depth=0, equality_constraints=two_values).fit(X, y)
    # Bounds that leave exactly one value are satisfiable.
    flat = constraints.coefficient_bounds(1, 0, lower=0.0, upper=0.0)
    tree = HingingHyperplaneTree(max_depth=1, constraints=flat, random_state=0).fit(X, y)
    assert np.abs(np.vstack([node.hinge.theta[:, 0] for node in tree.nodes_])).max() <= 1e-12


def test_more_than_eight_rows_hold_to_rounding_error():
    # QA M1: eight user rows and the two crossing rows went to an unchecked SLSQP result,
    # and feasible constraints were violated by up to 2e-4.  Data of the review, seed 40.
    rng = np.random.default_rng(40)
    d, n = int(rng.integers(1, 5)), int(rng.integers(20, 300))
    scale = 10.0 ** rng.uniform(-3, 3, size=d)
    offset = rng.normal(size=d) * scale * rng.choice([0, 10])
    X = rng.uniform(-1, 1, size=(n, d)) * scale + offset
    Xs = (X - offset) / scale
    y = np.abs(Xs @ rng.normal(size=d)) + 0.5 * np.maximum(0, Xs[:, 0]) + 0.1 * rng.normal(size=n)
    y *= 10.0 ** rng.uniform(-2, 2)
    assert d == 3
    cons = constraints.combine(
        constraints.gain_bounds(1, 2, lower=0.0, upper=1.7414),
        constraints.monotone(3, 1, increasing=False),
    )
    assert cons[0].shape[0] + 2 > 8  # with the two rows of the crossing constraint
    tree = HingingHyperplaneTree(
        max_depth=2,
        growth="greedy",
        estimation="global",
        orientation="error",
        refine_steps=0,
        n_init=1,
        constraints=cons,
        random_state=40,
    ).fit(X, y)
    worst = max(float((cons[0] @ node.hinge.theta.ravel() - cons[1]).max()) for node in tree.nodes_)
    assert worst <= 1e-9


def test_bounds_have_to_be_finite_numbers():
    # QA L5.
    with pytest.raises(ValueError, match="lower must be a finite number or None"):
        constraints.coefficient_bounds(1, 0, lower=np.nan)
    with pytest.raises(ValueError, match="upper must be a finite number or None"):
        constraints.gain_bounds(1, 1, upper=np.inf)
