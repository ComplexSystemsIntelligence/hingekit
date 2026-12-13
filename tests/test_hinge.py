import numpy as np
import pytest

from hingekit import HingeFunction, HingingHyperplaneTree, fit_hinge
from hingekit._qp import solve_qp as _solve_qp
from hingekit.datasets import make_hinge


def test_hinge_function_evaluation():
    hinge = HingeFunction(np.array([[1.0, 0.0], [-1.0, 0.0]]), "max")
    X = np.array([[-2.0], [0.5], [3.0]])
    assert np.allclose(hinge(X), [2.0, 0.5, 3.0])
    assert list(hinge.first_plane_active(X)) == [False, True, True]
    assert np.allclose(HingeFunction(hinge.theta, "min")(X), [-2.0, -0.5, -3.0])
    assert not hinge.is_linear
    with pytest.raises(ValueError, match="kind"):
        HingeFunction(hinge.theta, "sum")
    with pytest.raises(ValueError, match="shape"):
        HingeFunction(np.zeros((3, 2)))


def test_solve_qp_against_known_solution():
    H = np.eye(2)
    c = np.array([2.0, 1.0])  # unconstrained minimiser (2, 1)
    assert np.allclose(_solve_qp(H, c, None, None), [2.0, 1.0])
    A, b = np.array([[1.0, 0.0]]), np.array([1.0])  # x1 <= 1
    assert np.allclose(_solve_qp(H, c, A, b), [1.0, 1.0])
    A, b = np.array([[1.0, 1.0]]), np.array([1.0])  # x1 + x2 <= 1
    assert np.allclose(_solve_qp(H, c, A, b), [1.0, 0.0])


def test_solve_qp_falls_back_for_many_constraints(rng):
    n = 4
    M = rng.normal(size=(n, n))
    H = M @ M.T + n * np.eye(n)
    c = rng.normal(size=n)
    A = np.vstack([np.eye(n), -np.eye(n), np.ones((1, n)), -np.ones((1, n))])  # 10 rows
    b = np.full(10, 0.05)
    theta = _solve_qp(H, c, A, b)
    assert np.all(A @ theta <= b + 1e-6)
    unconstrained = np.linalg.solve(H, c)
    assert (
        0.5 * theta @ H @ theta - c @ theta
        >= 0.5 * unconstrained @ H @ unconstrained - c @ unconstrained
    )


@pytest.mark.parametrize("refine_steps", [0, 5])
def test_fit_hinge_recovers_a_convex_hinge(refine_steps):
    X, y = make_hinge(300, noise=0.05, random_state=0)
    fit = fit_hinge(X, y, refine_steps=refine_steps, random_state=0)
    assert fit.hinge.kind == "max"
    slopes = np.sort(fit.hinge.theta[:, 0])
    assert slopes == pytest.approx([-1.2, 0.8], abs=0.05)
    crossing = (fit.hinge.theta[1, 1] - fit.hinge.theta[0, 1]) / (
        fit.hinge.theta[0, 0] - fit.hinge.theta[1, 0]
    )
    assert crossing == pytest.approx(0.5, abs=0.05)
    assert fit.rmse < 0.07
    assert fit.condition > 0.95
    assert fit.membership.shape == (300, 2)
    assert np.allclose(fit.membership.sum(axis=1), 1.0)


def test_fit_hinge_recovers_a_concave_hinge():
    X, y = make_hinge(300, noise=0.0, random_state=1)
    fit = fit_hinge(X, -y, random_state=0)
    assert fit.hinge.kind == "min"
    assert fit.rmse < 1e-6


def test_fit_hinge_is_invariant_to_input_scaling():
    X, y = make_hinge(200, noise=0.05, random_state=2)
    a = fit_hinge(X, y, random_state=0)
    b = fit_hinge(1000.0 * X + 50.0, y, random_state=0)
    assert a.sse == pytest.approx(b.sse, rel=1e-6)
    assert np.allclose(a.hinge(X), b.hinge(1000.0 * X + 50.0), atol=1e-6)


def test_fit_hinge_honours_user_constraints():
    X, y = make_hinge(300, noise=0.05, random_state=3)
    # Both slopes forced to be non-negative: -slope_i <= 0.
    A = np.array([[-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0]])
    fit = fit_hinge(X, y, constraints=(A, np.zeros(2)), random_state=0)
    assert np.all(fit.hinge.theta[:, 0] >= -1e-8)
    free = fit_hinge(X, y, random_state=0)
    assert fit.sse > free.sse


def test_constrained_fit_does_not_collapse_to_a_single_plane():
    # With both slopes forced non-negative the best hinge is a flat piece joined to a
    # rising one.  The fit must find it and not settle on two coincident planes.
    X, y = make_hinge(300, noise=0.1, random_state=0)
    A = np.array([[-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0]])
    fit = fit_hinge(X, y, constraints=(A, np.zeros(2)), random_state=0)
    assert not fit.hinge.is_linear
    slopes = np.sort(fit.hinge.theta[:, 0])
    assert slopes[0] == pytest.approx(0.0, abs=1e-8)
    assert slopes[1] > 0.5
    constant = np.sqrt(np.mean((y - y.mean()) ** 2))
    assert fit.rmse < constant


def test_fit_hinge_small_sample_falls_back_to_a_plane(rng):
    X = rng.normal(size=(5, 2))
    y = X @ np.array([1.0, -2.0]) + 0.5
    fit = fit_hinge(X, y)
    assert fit.hinge.is_linear
    assert fit.rmse < 1e-10


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"m": 1.0}, "m must be"),
        ({"init": "kmeans"}, "init must be"),
        ({"estimation": "robust"}, "estimation must be"),
        ({"orientation": "both"}, "orientation must be"),
        ({"n_init": 0}, "at least 1"),
        ({"refine_steps": -1}, "refine_steps"),
        ({"constraints": (np.zeros((1, 3)), np.zeros(1))}, "columns"),
        ({"constraints": (np.zeros((2, 4)), np.zeros(1))}, "rows"),
    ],
)
def test_fit_hinge_validates_arguments(kwargs, match):
    X, y = make_hinge(50, random_state=0)
    with pytest.raises(ValueError, match=match):
        fit_hinge(X, y, **kwargs)


def _two_crease_surface(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(n, 2))
    y = np.maximum(X[:, 0] + X[:, 1], 0.5 - X[:, 0] + 0.5 * X[:, 1])
    y += np.maximum(0.0, X[:, 1] - 0.5 * X[:, 0] - 0.5)
    return X, y


def test_tree_error_decreases_with_depth():
    X, y = _two_crease_surface(600, 0)
    Xt, yt = _two_crease_surface(600, 1)
    errors = []
    for depth in (0, 1, 2):
        tree = HingingHyperplaneTree(max_depth=depth, random_state=0).fit(X, y)
        errors.append(float(np.sqrt(np.mean((tree.predict(Xt) - yt) ** 2))))
        assert tree.depth_ <= depth
        assert tree.n_leaves_ <= 2**depth
        assert tree.n_nodes_ == len(tree.nodes_) == 2 * tree.n_leaves_ - 1
    assert errors[2] < errors[0]
    assert errors[2] < 0.05


def test_tree_structure_and_helpers():
    X, y = _two_crease_surface(500, 2)
    tree = HingingHyperplaneTree(max_depth=2, random_state=0).fit(X, y)
    assert [node.node_id for node in tree.nodes_] == list(range(tree.n_nodes_))
    leaves = tree.apply(X)
    assert set(np.unique(leaves)) <= {leaf.node_id for leaf in tree.leaves_}
    coef, intercept = tree.local_models(X)
    assert np.allclose((coef * X).sum(axis=1) + intercept, tree.predict(X))
    table = tree.node_table()
    assert len(table) == tree.n_nodes_
    assert {"node", "depth", "leaf", "kind", "n_samples", "rmse", "condition"} <= set(table[0])
    assert sum(row["n_samples"] for row in table if row["leaf"]) == X.shape[0]
    text = tree.describe(["u", "v"])
    assert "node 0" in text and "*u" in text and "*v" in text
    with pytest.raises(ValueError, match="feature names"):
        tree.describe(["only_one"])


def test_greedy_growth_respects_leaf_budget():
    X, y = _two_crease_surface(800, 3)
    tree = HingingHyperplaneTree(max_depth=5, growth="greedy", max_leaves=3, random_state=0).fit(
        X, y
    )
    assert tree.n_leaves_ <= 3
    by_rmse = HingingHyperplaneTree(
        max_depth=5, growth="greedy", max_leaves=3, split_criterion="rmse", random_state=0
    ).fit(X, y)
    assert by_rmse.n_leaves_ <= 3


def test_tree_is_reproducible_and_seed_dependent_only_through_random_state():
    X, y = _two_crease_surface(400, 4)
    a = HingingHyperplaneTree(max_depth=2, random_state=7).fit(X, y).predict(X)
    b = HingingHyperplaneTree(max_depth=2, random_state=7).fit(X, y).predict(X)
    assert np.array_equal(a, b)


def test_min_samples_leaf_and_improvement_rule_limit_growth():
    X, y = _two_crease_surface(300, 5)
    stump = HingingHyperplaneTree(max_depth=4, min_samples_leaf=200, random_state=0).fit(X, y)
    assert stump.n_leaves_ == 1
    linear_X = np.random.default_rng(0).normal(size=(200, 2))
    linear_y = linear_X @ np.array([1.0, 2.0])
    flat = HingingHyperplaneTree(max_depth=3, random_state=0).fit(linear_X, linear_y)
    assert flat.score(linear_X, linear_y) > 0.999999


def test_alternative_estimation_settings_run():
    X, y = _two_crease_surface(400, 6)
    tree = HingingHyperplaneTree(
        max_depth=2,
        refine_steps=0,
        estimation="global",
        orientation="error",
        max_iter=20,
        require_improvement=False,
        split_criterion="rmse",
        random_state=0,
    ).fit(X, y)
    assert tree.n_leaves_ >= 2
    assert tree.score(X, y) > 0.8


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"growth": "random"}, "growth must be"),
        ({"split_criterion": "mae"}, "split_criterion must be"),
        ({"max_depth": -1}, "max_depth"),
        ({"min_samples_leaf": 0}, "min_samples_leaf"),
        ({"growth": "greedy", "max_leaves": 0}, "max_leaves"),
    ],
)
def test_tree_validates_parameters(kwargs, match):
    X, y = make_hinge(60, random_state=0)
    with pytest.raises(ValueError, match=match):
        HingingHyperplaneTree(**kwargs).fit(X, y)


# ------------------------------------------------------------ quadratic programme
def test_solve_qp_with_equality_constraints():
    H = np.eye(3)
    c = np.array([1.0, 2.0, 3.0])  # unconstrained minimiser (1, 2, 3)
    A_eq, b_eq = np.array([[1.0, -1.0, 0.0]]), np.array([0.0])  # x1 == x2
    theta = _solve_qp(H, c, None, None, A_eq, b_eq)
    assert np.allclose(theta, [1.5, 1.5, 3.0])
    A, b = np.array([[0.0, 0.0, 1.0]]), np.array([1.0])  # and x3 <= 1
    theta = _solve_qp(H, c, A, b, A_eq, b_eq)
    assert np.allclose(theta, [1.5, 1.5, 1.0])
    # equalities that fix every variable leave nothing to optimise
    assert np.allclose(_solve_qp(H, c, None, None, np.eye(3), np.array([4.0, 5.0, 6.0])), [4, 5, 6])


# ------------------------------------------------------------- total least squares
def test_total_least_squares_is_unbiased_when_the_input_is_noisy():
    rng = np.random.default_rng(0)
    x_true = rng.uniform(-2.0, 3.0, size=3000)
    y_true = np.maximum(0.8 * x_true, -1.2 * x_true + 1.0)
    # the same noise level on the input and on the output
    X = (x_true + 0.15 * rng.normal(size=3000))[:, None]
    y = y_true + 0.15 * rng.normal(size=3000)
    ordinary = fit_hinge(X, y, random_state=0).hinge.theta[:, 0]
    total = fit_hinge(X, y, estimation="tls", random_state=0).hinge.theta[:, 0]
    # errors in the regressor shrink least-squares slopes towards zero; TLS does not
    assert np.all(np.abs(np.sort(total)) > np.abs(np.sort(ordinary)))
    assert np.sort(total) == pytest.approx([-1.2, 0.8], abs=0.08)


def test_total_least_squares_in_a_tree_and_its_limits():
    X, y = _two_crease_surface(500, 2)
    tree = HingingHyperplaneTree(max_depth=2, estimation="tls", random_state=0).fit(X, y)
    assert tree.score(X, y) > 0.9
    A = np.zeros((1, 6))
    with pytest.raises(ValueError, match="tls"):
        fit_hinge(X, y, estimation="tls", constraints=(A, np.zeros(1)))
    with pytest.raises(ValueError, match="tls"):
        fit_hinge(X, y, estimation="tls", equality_constraints=(A, np.zeros(1)))


# ------------------------------------------------------------ equality constraints
def test_equality_constraints_share_coefficients_between_the_planes():
    rng = np.random.default_rng(1)
    X = rng.uniform(-1.0, 1.0, size=(600, 2)) * [1.0, 20.0] + [0.0, 100.0]
    # the first input acts through a hinge, the second one linearly with slope 0.05
    y = np.maximum(2.0 * X[:, 0], -X[:, 0]) + 0.05 * X[:, 1] + 0.02 * rng.normal(size=600)
    A_eq = np.array([[0.0, 1.0, 0.0, 0.0, -1.0, 0.0]])  # same coefficient of x2 in both planes
    fit = fit_hinge(X, y, equality_constraints=(A_eq, np.zeros(1)), random_state=0)
    theta = fit.hinge.theta
    assert theta[0, 1] == pytest.approx(theta[1, 1], abs=1e-9)
    assert theta[0, 1] == pytest.approx(0.05, abs=0.005)
    assert np.sort(theta[:, 0]) == pytest.approx([-1.0, 2.0], abs=0.1)

    tree = HingingHyperplaneTree(
        max_depth=1, equality_constraints=(A_eq, np.zeros(1)), random_state=0
    ).fit(X, y)
    for node in tree.nodes_:
        assert node.hinge.theta[0, 1] == pytest.approx(node.hinge.theta[1, 1], abs=1e-9)
    with pytest.raises(ValueError, match="equality_constraints"):
        fit_hinge(X, y, equality_constraints=(np.zeros((1, 4)), np.zeros(1)))
    with pytest.raises(ValueError, match="equality_constraints"):
        fit_hinge(X, y, equality_constraints=np.zeros(3))


def _saturation_sample(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 4.0, size=(60, 1))
    return X, 1.0 - np.exp(-1.5 * X[:, 0]) + 0.1 * rng.normal(size=60)


@pytest.mark.parametrize("seed", [3, 10, 15, 17])
@pytest.mark.parametrize("min_samples_leaf", [6, None])
@pytest.mark.parametrize("monotone", [False, True])
def test_no_plane_of_a_tree_rests_on_one_or_two_samples(seed, min_samples_leaf, monotone):
    # QA H2: a leaf hinge put a plane through one or two samples at the edge of its
    # region (slopes of 58 to 1215), and the tree reached 119.7 on a target in [-0.3, 1.3].
    from hingekit import constraints

    X, y = _saturation_sample(seed)
    tree = HingingHyperplaneTree(
        max_depth=2,
        min_samples_leaf=min_samples_leaf,
        constraints=constraints.monotone(1, 0) if monotone else None,
        random_state=seed,
    ).fit(X, y)
    grid = np.linspace(0.0, 4.0, 4001)[:, None]
    assert np.abs(tree.predict(grid)).max() < 2.0
    need = max(3, (8 if min_samples_leaf is None else min_samples_leaf) // 2)
    leaf_of = tree.apply(X)
    for leaf in tree.leaves_:
        if leaf.hinge.is_linear:
            continue
        first = leaf.hinge.first_plane_active(X[leaf_of == leaf.node_id])
        assert min(first.sum(), (~first).sum()) >= need
    if monotone:  # every local model rises; the tree itself may still step at a split
        assert all(np.all(node.hinge.theta[:, 0] >= -1e-9) for node in tree.nodes_)


def test_min_side_keeps_a_plane_from_resting_on_two_samples():
    # Fourteen samples on a flat line and two more, 0.001 apart, far above it at the
    # right end.  The best hinge in the least-squares sense runs through those two.
    rng = np.random.default_rng(0)
    x = np.r_[np.sort(rng.uniform(0.0, 1.0, size=14)), 1.300, 1.301]
    y = 0.06 * x + 0.07 + 0.01 * rng.standard_normal(16)
    y[-2:] = [0.5, 0.9]
    X = x[:, None]
    for seed in range(4):
        grabbed = fit_hinge(X, y, min_side=1, random_state=seed)
        first = grabbed.hinge.first_plane_active(X)
        assert min(first.sum(), (~first).sum()) == 2
        assert np.abs(grabbed.hinge.theta[:, 0]).max() > 100.0  # (0.9 - 0.5) / 0.001 = 400
        default = fit_hinge(X, y, random_state=seed)
        first = default.hinge.first_plane_active(X)
        assert default.hinge.is_linear or min(first.sum(), (~first).sum()) >= 4
        assert np.abs(default.hinge.theta[:, 0]).max() < 5.0
    with pytest.raises(ValueError, match="min_side must be at least 1"):
        fit_hinge(X, y, min_side=0)


def test_a_true_hinge_is_still_found_with_the_side_rule():
    X, y = make_hinge(200, noise=0.02, random_state=0)
    fit = fit_hinge(X, y, random_state=0)
    first = fit.hinge.first_plane_active(X)
    assert not fit.hinge.is_linear and min(first.sum(), (~first).sum()) >= 4
    # Fewer samples than two supported planes need: one plane.
    assert fit_hinge(X[:7], y[:7], random_state=0).hinge.is_linear
    assert not fit_hinge(X[:60], y[:60], random_state=0).hinge.is_linear


def test_arguments_that_are_not_whole_or_not_finite_are_rejected():
    # QA L3, L4: NaN in X ended in a warning from slogdet, and max_depth=1.5 was accepted.
    from hingekit import AdditiveHingeRegressor

    X, y = make_hinge(80, noise=0.05, random_state=0)
    bad = X.copy()
    bad[3, 0] = np.nan
    with pytest.raises(ValueError, match="must not contain NaN or infinite"):
        fit_hinge(bad, y)
    with pytest.raises(ValueError, match="must not contain NaN or infinite"):
        fit_hinge(X, np.where(np.arange(80) == 5, np.inf, y))
    with pytest.raises(ValueError, match="max_depth must be an integer"):
        HingingHyperplaneTree(max_depth=1.5).fit(X, y)
    with pytest.raises(ValueError, match="min_samples_leaf must be an integer"):
        HingingHyperplaneTree(min_samples_leaf=7.5).fit(X, y)
    with pytest.raises(ValueError, match="n_init must be an integer"):
        fit_hinge(X, y, n_init=2.0)
    with pytest.raises(ValueError, match="n_hinges must be an integer"):
        AdditiveHingeRegressor(n_hinges=2.5).fit(X, y)
    HingingHyperplaneTree(max_depth=np.int64(1)).fit(X, y)  # NumPy integers are integers


@pytest.mark.parametrize("seed", range(8))
def test_the_first_plane_is_the_one_active_at_the_first_sample(seed):
    # The two numberings of the planes are one model.  Which one a start reaches was
    # decided by rounding, differed between processors, and in a tree it decided which
    # child got which random starts: the same seed gave different trees on two machines.
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(200, 2))
    y = np.abs(X[:, 0] - 0.2 * X[:, 1]) + 0.05 * rng.standard_normal(200)
    for order in (np.arange(200), np.arange(200)[::-1]):
        fit = fit_hinge(X[order], y[order], random_state=seed)
        assert fit.hinge.first_plane_active(X[order][:1])[0]
        # the memberships are numbered like the planes
        first = fit.hinge.first_plane_active(X[order])
        assert fit.membership[first, 0].mean() > fit.membership[first, 1].mean()
    tree = HingingHyperplaneTree(max_depth=2, random_state=seed).fit(X, y)
    stack = [(tree.tree_, np.arange(200))]
    while stack:
        node, index = stack.pop()
        assert node.hinge.is_linear or node.hinge.first_plane_active(X[index[:1]])[0]
        if not node.is_leaf:
            mask = node.hinge.first_plane_active(X[index])
            assert mask[0]  # the left child holds the first sample of its parent
            stack += [(node.left, index[mask]), (node.right, index[~mask])]


def test_a_constraint_on_one_plane_keeps_its_numbering():
    # Here the numbering carries meaning and must not be normalised.
    rng = np.random.default_rng(0)
    x = rng.uniform(-1.0, 1.0, size=(200, 1))
    y = np.abs(x[:, 0]) + 0.02 * rng.standard_normal(200)
    for sign in (1.0, -1.0):
        row = np.zeros((1, 4))
        row[0, 0] = -sign  # the slope of the first plane has the sign asked for
        fit = fit_hinge(x, y, constraints=(row, np.zeros(1)), random_state=0)
        assert sign * fit.hinge.theta[0, 0] > 0.9
        assert sign * fit.hinge.theta[1, 0] < -0.9
