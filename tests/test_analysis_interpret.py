"""Regions, exact checks, ranking and merging, and the fuzzy view."""

import numpy as np
import pytest

from hingekit import (
    AdditiveHingeClassifier,
    AdditiveHingeRegressor,
    DCHingeRegressor,
    FuzzyHingeModel,
    HingingHyperplaneTree,
    constraints,
    extrema,
    feature_importance,
    linear_regions,
    merge_hinges,
    prune_hinges,
    rank_hinges,
    verify_monotone,
)
from hingekit.analysis import continuity_gaps, lipschitz_constant, region_ids, region_table
from hingekit.fuzzy import interactive_or_reduce
from hingekit.interpret import describe_additive, hinge_similarity, local_sensitivity

BOX = [[-2.0, 2.0], [-2.0, 2.0]]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (800, 2))
    return X, np.sin(X[:, 0]) * X[:, 1] + 0.05 * rng.normal(size=800)


@pytest.fixture(scope="module")
def tree(data):
    return HingingHyperplaneTree(max_depth=3, random_state=0).fit(*data)


@pytest.fixture(scope="module")
def additive(data):
    return AdditiveHingeRegressor(6, random_state=0).fit(*data)


def test_regions_of_a_tree_partition_the_data(tree, data):
    X, _ = data
    regions = linear_regions(tree, X)
    assert sum(r.n_samples for r in regions) == X.shape[0]
    for r in regions:
        inside = r.contains(X)
        assert np.allclose(tree.predict(X[inside]), X[inside] @ r.coef + r.intercept)
    assert len(region_table(regions, ["a", "b"])) == len(regions)
    assert len(np.unique(region_ids(tree, X))) == sum(r.n_samples > 0 for r in regions)


def test_exact_enumeration_finds_at_least_the_visited_regions(additive, data):
    X, _ = data
    exact = {r.label for r in linear_regions(additive, bounds=BOX)}
    visited = {r.label for r in linear_regions(additive, X)}
    assert visited <= exact
    with pytest.raises(ValueError, match="needs data"):
        linear_regions(additive)
    with pytest.raises(ValueError, match="shape"):
        linear_regions(additive, bounds=[[0, 1]])


@pytest.mark.parametrize("which", ["tree", "additive"])
def test_extrema_bound_every_sampled_value(which, tree, additive):
    model = tree if which == "tree" else additive
    result = extrema(model, BOX)
    grid = np.stack(np.meshgrid(np.linspace(-2, 2, 201), np.linspace(-2, 2, 201)), -1).reshape(
        -1, 2
    )
    values = model.predict(grid)
    assert result["exact"]
    assert result["min"] <= values.min() + 1e-9 and result["max"] >= values.max() - 1e-9
    if which == "additive":  # continuous: the value is taken at the point returned
        assert np.isclose(model.predict(result["argmax"][None, :])[0], result["max"], atol=1e-6)


def test_generalised_model_lists_regions_from_data(data):
    X, y = data
    model = DCHingeRegressor(3, 3, n_restarts=2, random_state=0).fit(X, y)
    regions = linear_regions(model, X)
    assert sum(r.n_samples for r in regions) == X.shape[0]
    r = max(regions, key=lambda r: r.n_samples)
    inside = r.contains(X)
    assert np.allclose(model.predict(X[inside]), X[inside] @ r.coef + r.intercept)


def test_additive_model_is_continuous_and_a_tree_reports_its_jumps(tree, data):
    X, _ = data
    gaps = continuity_gaps(tree, X)
    assert len(gaps) == tree.n_nodes_ - tree.n_leaves_
    assert max(g["max_gap"] for g in gaps) > 0
    assert lipschitz_constant(linear_regions(tree, X)) > 0


def test_monotone_check_tells_local_from_global():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 4, (200, 1))
    y = 1 - np.exp(-1.5 * X[:, 0]) + 0.1 * rng.normal(size=200)
    free = HingingHyperplaneTree(max_depth=2, min_samples_leaf=6, random_state=0).fit(X, y)
    bound = HingingHyperplaneTree(
        max_depth=2, min_samples_leaf=6, constraints=constraints.monotone(1, 0), random_state=0
    ).fit(X, y)
    assert verify_monotone(bound, 0, bounds=[[0, 4]])["local"]
    report = verify_monotone(free, 0, bounds=[[0, 4]])
    assert report["local"] == (report["worst_coefficient"] >= -1e-9)
    rising = AdditiveHingeRegressor(2, random_state=0).fit(
        X, 2 * X[:, 0] + np.maximum(0, X[:, 0] - 2)
    )
    ok = verify_monotone(rising, 0, bounds=[[0, 4]])
    assert ok["local"] and ok["global"] and ok["largest_violation"] == 0.0
    with pytest.raises(ValueError, match="bounds or X"):
        verify_monotone(rising, 0)


def test_ranking_orders_hinges_and_pruning_keeps_the_fit(additive, data):
    X, y = data
    ranking = rank_hinges(additive, X, y)
    assert sorted(ranking.order.tolist()) == list(range(6))
    assert ranking.err.sum() <= 1 + 1e-9
    smaller = prune_hinges(additive, X, y, n_keep=4)
    assert smaller.hinges_.shape[0] == 4 and additive.hinges_.shape[0] == 6
    assert smaller.score(X, y) > additive.score(X, y) - 0.05
    assert prune_hinges(additive, X, y, min_ratio=0.02).hinges_.shape[0] <= 6
    with pytest.raises(ValueError, match="exactly one"):
        prune_hinges(additive, X, y)
    coef, intercept = smaller.local_models(X)
    assert np.allclose((coef * X).sum(axis=1) + intercept, smaller.predict(X))


def test_duplicate_hinges_are_found_and_merged(data):
    X, y = data
    model = AdditiveHingeRegressor(2, random_state=0).fit(X, y)
    doubled = AdditiveHingeRegressor(4)
    doubled.n_features_in_ = 2
    doubled.linear_ = model.linear_.copy()
    doubled.hinges_ = np.vstack([model.hinges_ * 0.5, model.hinges_ * 0.5])
    doubled.signs_ = np.tile(model.signs_, 2)
    assert np.allclose(doubled.predict(X), model.predict(X))
    S = hinge_similarity(doubled, X)
    assert np.isclose(S[0, 2], 1.0) and np.isclose(S[1, 3], 1.0)
    merged, log = merge_hinges(doubled, X, y, threshold=0.95)
    assert merged.hinges_.shape[0] == 2 and len(log) == 2
    assert np.allclose(merged.predict(X), model.predict(X), atol=1e-6)


def test_importance_and_sensitivity(additive, data):
    X, _ = data
    importance = feature_importance(additive, X)
    assert np.isclose(importance.sum(), 1.0) and np.all(importance > 0.2)
    sens = local_sensitivity(additive, X)
    assert np.all(sens["min"] <= sens["mean"]) and np.all(sens["mean"] <= sens["max"])
    assert describe_additive(additive, ["a", "b"]).count("\n") == 6
    Xc = np.random.default_rng(0).uniform(-1, 1, (200, 2))
    clf = AdditiveHingeClassifier(2, random_state=0).fit(Xc, (Xc[:, 0] > 0).astype(int))
    assert feature_importance(clf, Xc)[0] > 0.7


def test_fuzzy_view_reproduces_the_crisp_models(tree, additive, data):
    X, _ = data
    crisp = FuzzyHingeModel.from_tree(tree, X, sharpness=np.inf)
    assert np.allclose(crisp.predict(X), tree.predict(X))
    assert np.allclose(crisp.rule_memberships(X).sum(axis=1), 1.0)
    crisp_sum = FuzzyHingeModel.from_additive(additive, X, sharpness=np.inf)
    assert np.allclose(crisp_sum.predict(X), additive.predict(X))


def test_soft_tree_is_continuous_and_not_worse_on_new_data(tree, data):
    X, y = data
    rng = np.random.default_rng(1)
    Xt = rng.uniform(-2, 2, (2000, 2))
    yt = np.sin(Xt[:, 0]) * Xt[:, 1]
    view = FuzzyHingeModel.from_tree(tree, X).fit_sharpness(X, y).refit_consequents(X, y)
    assert 0.5 <= view.sharpness <= 500
    soft = np.sqrt(np.mean((view.predict(Xt) - yt) ** 2))
    hard = np.sqrt(np.mean((tree.predict(Xt) - yt) ** 2))
    assert soft <= hard * 1.02
    line = np.column_stack([np.linspace(-2, 2, 4001), np.full(4001, 0.3)])
    assert np.abs(np.diff(view.predict(line))).max() < 0.02
    memberships = view.rule_memberships(X)
    assert np.allclose(memberships.sum(axis=1), 1.0)


def test_gates_factorise_into_univariate_sets(tree, data):
    X, _ = data
    view = FuzzyHingeModel.from_tree(tree, X, sharpness=4.0)
    for gate in range(view.gates.shape[0]):
        sets = view.univariate_sets(gate)
        assert np.isclose(sum(s["relevance"] for s in sets), 1.0)
        center = np.array([s["center"] for s in sets])
        assert abs(np.append(center, 1.0) @ view.gates[gate]) < 1e-9  # the centres lie on the hinge
        product = interactive_or_reduce(view.set_memberships(gate, X))
        assert np.allclose(product, view.gate_memberships(X)[:, gate], atol=1e-9)
    rules = view.rules(["a", "b"])
    assert len(rules) == len(view.paths) and rules[0].startswith("R1: IF")
    S = view.gate_similarity(X)
    assert np.allclose(np.diag(S), 1.0) and np.allclose(S, S.T)
    coords, share = view.gate_map(X)
    assert coords.shape == (view.gates.shape[0], 2) and 0 < share <= 1
