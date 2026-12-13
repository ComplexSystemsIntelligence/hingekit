"""scikit-learn estimator contract and optional plotting helpers."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.estimator_checks import parametrize_with_checks

import hingekit
from hingekit import (
    AdaptiveHingeRegressor,
    AdditiveHingeClassifier,
    AdditiveHingeRegressor,
    DCHingeRegressor,
    EHHRegressor,
    FuzzyHingeModel,
    GeneralizedHingeRegressor,
    HingeBoostingRegressor,
    HingeTreeClassifier,
    HingingHyperplaneTree,
    MaxAffineRegressor,
    MultiOutputHingeRegressor,
    PARCRegressor,
    rank_hinges,
)
from hingekit.datasets import make_hinge


@parametrize_with_checks(
    [
        HingingHyperplaneTree(max_depth=1, n_init=1, max_iter=20),
        AdditiveHingeRegressor(n_hinges=2, n_restarts=2),
        AdditiveHingeRegressor(n_hinges=2, n_restarts=1, init="tree"),
        HingingHyperplaneTree(max_depth=1, n_init=1, method="newton"),
        GeneralizedHingeRegressor(n_units=2, order=2, n_restarts=1, max_nfev=50),
        MaxAffineRegressor(n_pieces=2, n_restarts=1, max_nfev=50),
        DCHingeRegressor(n_convex=2, n_concave=2, n_restarts=1, max_nfev=50),
        AdaptiveHingeRegressor(max_terms=7, n_knots=5),
        HingeBoostingRegressor(n_estimators=5),
        AdditiveHingeClassifier(n_hinges=2, n_restarts=1, max_iter=200),
        HingeTreeClassifier(max_depth=1, n_init=1),
        AdaptiveHingeRegressor(max_terms=7, n_knots=5, pruning="lasso"),
        EHHRegressor(n_knots=3, n_intermediate=20, random_state=0),
        PARCRegressor(n_regions=2, n_init=1, random_state=0),
        MultiOutputHingeRegressor(n_hinges=2, n_restarts=1, max_nfev=50, random_state=0),
    ]
)
def test_sklearn_estimator_checks(estimator, check):
    check(estimator)


def test_estimators_work_in_pipelines_and_grid_search():
    X, y = make_hinge(150, random_state=0)
    pipe = make_pipeline(StandardScaler(), HingingHyperplaneTree(max_depth=1, random_state=0))
    assert pipe.fit(X, y).score(X, y) > 0.95
    search = GridSearchCV(
        AdditiveHingeRegressor(n_restarts=2, random_state=0), {"n_hinges": [1, 2]}, cv=3
    ).fit(X, y)
    assert search.best_params_["n_hinges"] in (1, 2)
    cloned = clone(HingingHyperplaneTree(max_depth=2, growth="greedy"))
    assert cloned.get_params()["growth"] == "greedy"


def test_public_api_is_importable():
    for name in hingekit.__all__:
        assert hasattr(hingekit, name), name
    assert hingekit.__version__


def test_feature_names_are_recorded_from_data_frames():
    pd = pytest.importorskip("pandas")
    X, y = make_hinge(120, random_state=0)
    frame = pd.DataFrame(X, columns=["load"])
    tree = HingingHyperplaneTree(max_depth=0, random_state=0).fit(frame, y)
    assert list(tree.feature_names_in_) == ["load"]
    assert tree.predict(frame).shape == (120,)


def test_plotting_helpers_return_matplotlib_objects():
    plt = pytest.importorskip("matplotlib.pyplot")
    from hingekit import plotting

    X, y = make_hinge(120, random_state=0)
    tree = HingingHyperplaneTree(max_depth=1, random_state=0).fit(X, y)
    assert plotting.plot_hinge_tree_1d(tree, X, y) is not None
    with pytest.raises(ValueError, match="one input"):
        plotting.plot_hinge_tree_1d(tree, X.repeat(2, axis=1), y)
    Xn = np.random.default_rng(0).uniform(-1, 1, size=(200, 2))
    yn = np.abs(Xn[:, 0]) + np.maximum(0.0, Xn[:, 1])
    model = AdditiveHingeRegressor(n_hinges=3, n_restarts=2, random_state=0).fit(Xn, yn)
    view = FuzzyHingeModel.from_additive(model, Xn, sharpness=5.0)
    assert plotting.plot_memberships(view, Xn) is not None
    coords, share = view.gate_map(Xn)
    assert plotting.plot_gate_map(coords, share=share) is not None
    assert plotting.plot_error_reduction(rank_hinges(model, Xn, yn)) is not None
    plt.close("all")
