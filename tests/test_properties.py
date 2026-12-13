"""Properties that have to hold on any data, tried on random problems.

The problems come from the independent review of version 0.4.1: one to four inputs on
scales from 1e-3 to 1e3, with and without offsets, random constraints from
``hingekit.constraints`` and random settings of the estimator.  In that version the
first property failed for 11 of the 60 problems.
"""

import numpy as np
import pytest
from scipy.optimize import linprog

from hingekit import AdditiveHingeRegressor, HingingHyperplaneTree, constraints

SEEDS = range(60)


def random_problem(seed):
    """Data, constraints and tree settings for one seed."""
    rng = np.random.default_rng(seed)
    n_features = int(rng.integers(1, 5))
    n_samples = int(rng.integers(20, 300))
    scale = 10.0 ** rng.uniform(-3, 3, size=n_features)
    offset = rng.normal(size=n_features) * scale * rng.choice([0, 10])
    X = rng.uniform(-1, 1, size=(n_samples, n_features)) * scale + offset
    Xs = (X - offset) / scale
    y = np.abs(Xs @ rng.normal(size=n_features)) + 0.5 * np.maximum(0, Xs[:, 0])
    y = (y + 0.1 * rng.normal(size=n_samples)) * 10.0 ** rng.uniform(-2, 2)

    inequalities, equalities = [], None
    for _ in range(int(rng.integers(1, 4))):
        kind = rng.choice(["mono", "bounds", "gain", "shared"])
        feature = int(rng.integers(n_features))
        if kind == "mono":
            inequalities.append(
                constraints.monotone(n_features, feature, increasing=bool(rng.integers(2)))
            )
        elif kind == "bounds":
            lower = float(rng.uniform(-2, 0)) / scale[feature]
            upper = lower + float(rng.uniform(0.1, 3)) / scale[feature]
            inequalities.append(
                constraints.coefficient_bounds(n_features, feature, lower=lower, upper=upper)
            )
        elif kind == "gain" and n_features >= 2:
            n_y = int(rng.integers(1, n_features))
            inequalities.append(
                constraints.gain_bounds(
                    n_y, n_features - n_y, lower=0.0, upper=float(rng.uniform(0.5, 5))
                )
            )
        elif kind == "shared" and n_features >= 2:
            features = sorted(set(rng.integers(n_features, size=2).tolist()))
            equalities = constraints.shared_coefficients(n_features, features)
    settings = {
        "max_depth": int(rng.integers(0, 3)),
        "estimation": str(rng.choice(["local", "global"])),
        "orientation": str(rng.choice(["objective", "error"])),
        "init": str(rng.choice(["gk", "random"])),
        "refine_steps": int(rng.choice([0, 5])),
        "growth": str(rng.choice(["balanced", "greedy"])),
        "n_init": int(rng.integers(1, 3)),
        "random_state": seed,
    }
    return (
        X,
        y,
        (constraints.combine(*inequalities) if inequalities else None),
        equalities,
        settings,
    )


def _satisfiable(inequalities, equalities, n_parameters):
    """Whether any parameter vector fulfils the constraints, by linear programming."""
    result = linprog(
        np.zeros(n_parameters),
        A_ub=None if inequalities is None else inequalities[0],
        b_ub=None if inequalities is None else inequalities[1],
        A_eq=None if equalities is None else equalities[0],
        b_eq=None if equalities is None else equalities[1],
        bounds=[(None, None)] * n_parameters,
    )
    return result.status == 0


@pytest.mark.parametrize("seed", SEEDS)
def test_every_plane_of_every_node_satisfies_the_constraints(seed):
    X, y, inequalities, equalities, settings = random_problem(seed)
    if inequalities is None and equalities is None:
        pytest.skip("no constraint drawn for this seed")
    tree = HingingHyperplaneTree(
        constraints=inequalities, equality_constraints=equalities, **settings
    )
    if not _satisfiable(inequalities, equalities, 2 * (X.shape[1] + 1)):
        # Constraints that contradict each other are an error, not a model that breaks them.
        with pytest.raises(ValueError, match="cannot all be satisfied"):
            tree.fit(X, y)
        return
    tree.fit(X, y)
    worst = 0.0
    for node in tree.nodes_:
        theta = node.hinge.theta.ravel()
        if inequalities is not None:
            A, b = inequalities
            worst = max(worst, float(((A @ theta - b) / np.maximum(1.0, np.abs(b))).max()))
        if equalities is not None:
            A, b = equalities
            worst = max(worst, float((np.abs(A @ theta - b) / max(1.0, np.abs(theta).max())).max()))
    assert worst <= 1e-8, f"seed {seed}, settings {settings}: worst violation {worst:.3e}"


def test_the_random_problems_include_contradictory_constraints():
    # Otherwise the branch above that expects an error would never run.
    contradictory = []
    for seed in SEEDS:
        X, _, inequalities, equalities, _ = random_problem(seed)
        if inequalities is None and equalities is None:
            continue
        if not _satisfiable(inequalities, equalities, 2 * (X.shape[1] + 1)):
            contradictory.append(seed)
    assert contradictory == [0, 59]


@pytest.mark.parametrize("seed", SEEDS)
def test_tree_prediction_is_its_local_model(seed):
    X, y, _, _, settings = random_problem(seed)
    tree = HingingHyperplaneTree(**settings).fit(X, y)
    points = X[np.random.default_rng(seed + 1).permutation(len(X))] * 1.3  # also outside the data
    coef, intercept = tree.local_models(points)
    predicted = tree.predict(points)
    np.testing.assert_allclose(
        (coef * points).sum(axis=1) + intercept,
        predicted,
        rtol=1e-10,
        atol=1e-10 * np.abs(predicted).max(),
    )


@pytest.mark.parametrize("seed", SEEDS[:30])
def test_additive_model_is_its_local_model_and_the_sum_of_its_units(seed):
    X, y, *_ = random_problem(seed)
    rng = np.random.default_rng(seed)
    model = AdditiveHingeRegressor(
        n_hinges=int(rng.integers(0, 5)),
        n_restarts=int(rng.integers(1, 3)),
        init=str(rng.choice(["random", "tree"])),
        max_nfev=200,
        random_state=seed,
    ).fit(X, y)
    points = X * 1.2
    predicted = model.predict(points)
    size = np.abs(predicted).max()
    coef, intercept = model.local_models(points)
    np.testing.assert_allclose(
        (coef * points).sum(axis=1) + intercept, predicted, rtol=1e-10, atol=1e-10 * size
    )
    # The linear part plus the contribution of every hinge on its own.
    extended = np.hstack([points, np.ones((len(points), 1))])
    units = [
        np.where((extended @ w) * sign > 0, extended @ w, 0.0)
        for w, sign in zip(model.hinges_, model.signs_, strict=True)
    ]
    total = extended @ model.linear_ + (np.sum(units, axis=0) if units else 0.0)
    np.testing.assert_allclose(total, predicted, rtol=1e-12, atol=1e-12 * size)
    for sign, unit in zip(model.signs_, units, strict=True):
        assert np.all(unit * sign >= 0)  # a +1 unit adds max(0, .), a -1 unit adds min(0, .)
