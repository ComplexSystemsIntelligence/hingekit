"""The hinge models added in 1.0: what each of them promises."""

import numpy as np
import pytest
from sklearn.datasets import load_iris, make_friedman1

from hingekit import (
    AdaptiveHingeRegressor,
    AdditiveHingeClassifier,
    DCHingeRegressor,
    GeneralizedHingeRegressor,
    HingeBoostingRegressor,
    HingeTreeClassifier,
    HingingHyperplaneTree,
    MaxAffineRegressor,
    fit_hinge,
    fit_hinge_classical,
    fit_hinges_global,
    rmse,
)
from hingekit.datasets import make_hinge, make_piecewise_classes


@pytest.fixture(scope="module")
def convex_data():
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (500, 2))
    planes = np.c_[X[:, 0] + X[:, 1], -X[:, 0], 0.5 * X[:, 1] - 1, 2 * X[:, 0] - 2]
    return X, planes.max(axis=1) + 0.05 * rng.normal(size=500)


@pytest.mark.parametrize("method", ["newton", "hfa"])
def test_classical_hinge_finding_recovers_a_hinge(method):
    X, y = make_hinge(300, noise=0.1, random_state=0)
    fit = fit_hinge_classical(X, y, method=method, random_state=0)
    assert fit.hinge.kind == "max"
    assert fit.rmse < 0.11
    kink = -(fit.hinge.theta[0, 1] - fit.hinge.theta[1, 1]) / (
        fit.hinge.theta[0, 0] - fit.hinge.theta[1, 0]
    )
    assert abs(kink - 0.5) < 0.1
    assert abs(fit.rmse - fit_hinge(X, y, random_state=0).rmse) < 0.01


def test_newton_search_never_increases_the_error_and_rejects_bad_method():
    X, y = make_hinge(200, noise=0.3, random_state=1)
    linear = np.sum((y - np.polyval(np.polyfit(X[:, 0], y, 1), X[:, 0])) ** 2)
    assert fit_hinge_classical(X, y, random_state=0).sse <= linear
    with pytest.raises(ValueError, match="method"):
        fit_hinge_classical(X, y, method="gradient")


@pytest.mark.parametrize("method", ["fcrm", "newton", "hfa"])
def test_tree_accepts_every_hinge_finder(method):
    X, y = make_friedman1(400, noise=0.5, random_state=0)
    tree = HingingHyperplaneTree(max_depth=1, method=method, random_state=0).fit(X, y)
    assert tree.score(X, y) > 0.8


def test_tree_with_classical_finder_refuses_constraints():
    from hingekit import constraints

    X, y = make_hinge(100, random_state=0)
    tree = HingingHyperplaneTree(method="newton", constraints=constraints.monotone(1, 0))
    with pytest.raises(ValueError, match="fcrm"):
        tree.fit(X, y)


def test_max_affine_is_convex_and_recovers_the_planes(convex_data):
    X, y = convex_data
    model = MaxAffineRegressor(4, random_state=0).fit(X, y)
    assert rmse(y, model.predict(X)) < 0.06
    rng = np.random.default_rng(1)
    a, b = rng.uniform(-3, 3, (200, 2)), rng.uniform(-3, 3, (200, 2))
    mid = model.predict((a + b) / 2)
    assert np.all(mid <= (model.predict(a) + model.predict(b)) / 2 + 1e-9)
    concave = MaxAffineRegressor(4, convex=False, random_state=0).fit(X, -y)
    assert rmse(-y, concave.predict(X)) < 0.06


@pytest.mark.parametrize(
    "model",
    [
        DCHingeRegressor(3, 3, n_restarts=2, random_state=0),
        GeneralizedHingeRegressor(2, order=3, n_restarts=2, random_state=0),
        MaxAffineRegressor(4, random_state=0),
        AdaptiveHingeRegressor(max_terms=11),
        HingeBoostingRegressor(8, random_state=0),
    ],
)
def test_local_models_reproduce_the_prediction(model, convex_data):
    X, y = convex_data
    model.fit(X, y)
    coef, intercept = model.local_models(X)
    assert np.allclose((coef * X).sum(axis=1) + intercept, model.predict(X))


def test_dc_model_fits_a_nonconvex_surface_and_exposes_its_parts():
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (600, 2))
    y = np.sin(X[:, 0]) * X[:, 1]
    model = DCHingeRegressor(4, 4, random_state=0).fit(X, y)
    assert model.score(X, y) > 0.97
    assert model.convex_.shape == (4, 3) and model.concave_.shape == (4, 3)
    assert model.signs_.tolist() == [1.0, -1.0]


def test_generalised_hinge_parameters_are_validated(convex_data):
    X, y = convex_data
    with pytest.raises(ValueError, match="signs"):
        GeneralizedHingeRegressor(2, signs=[1, 2]).fit(X, y)
    with pytest.raises(ValueError, match="n_units"):
        GeneralizedHingeRegressor(0).fit(X, y)
    auto = GeneralizedHingeRegressor(2, signs="auto", n_restarts=2, random_state=0).fit(X, y)
    assert set(np.abs(auto.signs_)) == {1.0}


def test_adaptive_model_selects_the_relevant_inputs():
    X, y = make_friedman1(1200, noise=1.0, random_state=0)
    model = AdaptiveHingeRegressor().fit(X, y)
    assert set(model.selected_features_) == {0, 1, 2, 3, 4}
    assert np.isclose(model.feature_importances_.sum(), 1.0)
    assert np.all(model.feature_importances_[5:] == 0)
    Xt, yt = make_friedman1(1000, noise=1.0, random_state=1)
    assert rmse(yt, model.predict(Xt)) < 1.25
    table = model.anova_table(X)
    assert table[0]["std"] >= table[-1]["std"]
    parts = sum(model.component(X, row["features"]) for row in table)
    assert np.allclose(parts + model.coef_[0], model.predict(X))
    assert model.describe().startswith("y = ")


def test_adaptive_model_with_degree_one_is_additive():
    X, y = make_friedman1(600, noise=0.5, random_state=0)
    model = AdaptiveHingeRegressor(max_degree=1).fit(X, y)
    assert max(b.degree for b in model.basis_) == 1
    constant = AdaptiveHingeRegressor().fit(X, np.ones(600))
    assert len(constant.basis_) == 1 and np.allclose(constant.predict(X), 1.0)


def test_boosting_improves_on_one_tree_and_can_stop_early():
    X, y = make_friedman1(900, noise=1.0, random_state=0)
    Xt, yt = make_friedman1(900, noise=1.0, random_state=1)
    one = HingingHyperplaneTree(max_depth=1, random_state=0).fit(X, y)
    boosted = HingeBoostingRegressor(40, random_state=0).fit(X, y)
    assert rmse(yt, boosted.predict(Xt)) < rmse(yt, one.predict(Xt))
    assert np.all(np.diff(boosted.train_score_) <= 1e-9)
    stages = list(boosted.staged_predict(Xt))
    assert len(stages) == 40 and np.allclose(stages[-1], boosted.predict(Xt))
    early = HingeBoostingRegressor(200, n_iter_no_change=3, subsample=0.7, random_state=0).fit(X, y)
    assert len(early.estimators_) < 200


def test_additive_classifier_follows_a_bent_boundary():
    X, y = make_piecewise_classes(800, noise=0.05, random_state=0)
    Xt, yt = make_piecewise_classes(800, noise=0.05, random_state=1)
    from sklearn.linear_model import LogisticRegression

    hinge = AdditiveHingeClassifier(3, random_state=0).fit(X, y)
    linear = LogisticRegression().fit(X, y)
    assert hinge.score(Xt, yt) > linear.score(Xt, yt) + 0.05
    proba = hinge.predict_proba(Xt)
    assert np.allclose(proba.sum(axis=1), 1.0)
    coef, intercept = hinge.local_models(Xt)
    scores = np.einsum("ncj,nj->nc", coef, Xt) + intercept
    assert np.allclose(scores[:, 1] - scores[:, 0], hinge.decision_function(Xt))


def test_classifiers_handle_several_classes_and_one_class():
    X, y = load_iris(return_X_y=True)
    for clf in (AdditiveHingeClassifier(3, random_state=0), HingeTreeClassifier(1, random_state=0)):
        clf.fit(X, y)
        assert clf.score(X, y) > 0.93
        assert clf.predict_proba(X).shape == (150, 3)
    labels = np.array(["a", "b", "c"])[y]
    assert set(AdditiveHingeClassifier(2, random_state=0).fit(X, labels).predict(X)) <= set(labels)
    single = AdditiveHingeClassifier(2).fit(X, np.zeros(150))
    assert np.all(single.predict(X) == 0)


def test_tree_classifier_splits_and_describes_itself():
    X, y = make_piecewise_classes(800, noise=0.05, random_state=0)
    tree = HingeTreeClassifier(2, random_state=0).fit(X, y)
    assert tree.n_leaves_ >= 2
    assert tree.score(X, y) > 0.9
    assert np.allclose(tree.predict_proba(X).sum(axis=1), 1.0)
    text = tree.describe(["a", "b"])
    assert "leaf" in text and "*a" in text


def test_global_fit_is_at_least_as_good_as_the_local_search():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (40, 1))
    y = np.maximum(0.8 * X[:, 0], -1.2 * X[:, 0] + 1) + 0.05 * rng.normal(size=40)
    best = fit_hinges_global(X, y, time_limit=30)
    local = fit_hinge(X, y, random_state=0)
    assert best.optimal
    assert best.sae <= np.sum(np.abs(y - local.hinge(X))) + 1e-6
    assert np.isclose(best.sae, np.sum(np.abs(y - best.predict(X))))
    with pytest.raises(ValueError, match="signs"):
        fit_hinges_global(X, y, signs=[2.0])
