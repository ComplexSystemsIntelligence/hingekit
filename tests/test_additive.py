import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from hingekit import AdditiveHingeRegressor, rmse


def test_one_hinge_recovers_the_absolute_value():
    X = np.linspace(-2.0, 2.0, 200)[:, None]
    y = np.abs(X[:, 0])
    model = AdditiveHingeRegressor(n_hinges=1, random_state=0).fit(X, y)
    assert model.score(X, y) > 0.9999
    assert model.linear_.shape == (2,)
    assert model.hinges_.shape == (1, 2)
    assert set(np.unique(model.signs_)) <= {-1.0, 1.0}
    # the kink is where the hinge switches on: at x = 0
    assert -model.hinges_[0, 1] / model.hinges_[0, 0] == pytest.approx(0.0, abs=0.02)


def test_without_hinges_the_model_is_linear_regression():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 3)) * [1.0, 50.0, 0.01] + [0.0, 300.0, 5.0]
    y = X @ np.array([1.0, -0.02, 30.0]) + 4.0 + 0.1 * rng.normal(size=120)
    model = AdditiveHingeRegressor(n_hinges=0).fit(X, y)
    reference = LinearRegression().fit(X, y)
    assert np.allclose(model.predict(X), reference.predict(X))
    assert np.allclose(model.linear_[:-1], reference.coef_)
    assert model.n_iter_ == 0


def test_local_models_cost_and_active_are_consistent():
    rng = np.random.default_rng(1)
    X = rng.uniform(-3.0, 3.0, size=(400, 2))
    y = 3.0 * np.sin(X[:, 0]) * np.sin(X[:, 1])
    model = AdditiveHingeRegressor(n_hinges=4, n_restarts=2, random_state=0).fit(X, y)
    coef, intercept = model.local_models(X)
    assert np.allclose((coef * X).sum(axis=1) + intercept, model.predict(X))
    assert model.active(X).shape == (400, 4)
    assert model.cost_ == pytest.approx(np.sum((y - model.predict(X)) ** 2), rel=1e-6)
    assert rmse(y, model.predict(X)) < rmse(y, LinearRegression().fit(X, y).predict(X))


def test_fit_is_reproducible_for_a_seed():
    rng = np.random.default_rng(2)
    X = rng.uniform(-1.0, 1.0, size=(150, 2))
    y = np.maximum(X[:, 0], X[:, 1])
    a = AdditiveHingeRegressor(2, random_state=3).fit(X, y).predict(X)
    b = AdditiveHingeRegressor(2, random_state=3).fit(X, y).predict(X)
    assert np.array_equal(a, b)


def test_more_parameters_than_samples_still_fits():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(8, 3))
    model = AdditiveHingeRegressor(n_hinges=4, n_restarts=1, random_state=0).fit(X, X[:, 0])
    assert np.all(np.isfinite(model.predict(X)))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_hinges": -1}, "n_hinges"),
        ({"n_restarts": 0}, "n_restarts"),
        ({"min_active": 0.5}, "min_active"),
    ],
)
def test_parameters_are_validated(kwargs, match):
    X = np.linspace(0.0, 1.0, 20)[:, None]
    with pytest.raises(ValueError, match=match):
        AdditiveHingeRegressor(**kwargs).fit(X, X[:, 0])


def test_tree_start_places_the_units_where_the_tree_put_its_hinges():
    rng = np.random.default_rng(0)
    X = rng.uniform(-2.0, 2.0, size=(500, 2))
    y = np.abs(X[:, 0]) + np.maximum(0.0, X[:, 1] - 0.5) + 0.02 * rng.standard_normal(500)
    model = AdditiveHingeRegressor(n_hinges=2, n_restarts=1, init="tree", random_state=0).fit(X, y)
    assert model.score(X, y) > 0.995
    # one unit bends along x0 = 0, the other along x1 = 0.5
    kinks = sorted(-w[2] / w[np.argmax(np.abs(w[:2]))] for w in model.hinges_)
    assert kinks == pytest.approx([0.0, 0.5], abs=0.05)


def test_tree_start_is_one_of_the_restarts_and_is_validated():
    X = np.linspace(-2.0, 2.0, 200)[:, None]
    y = np.abs(X[:, 0])
    both = AdditiveHingeRegressor(n_hinges=1, n_restarts=3, init="tree", random_state=0).fit(X, y)
    assert both.score(X, y) > 0.9999
    # more units than the tree can supply: the rest keep their random start
    wide = AdditiveHingeRegressor(n_hinges=6, n_restarts=1, init="tree", random_state=0).fit(X, y)
    assert wide.hinges_.shape == (6, 2) and wide.score(X, y) > 0.999
    with pytest.raises(ValueError, match="init"):
        AdditiveHingeRegressor(init="grid").fit(X, y)
