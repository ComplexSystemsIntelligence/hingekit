"""Pruning and size selection, uncertainty, structured dynamics, EHH, PARC, shared hinges."""

import json
from itertools import pairwise

import numpy as np
import pytest
from sklearn.datasets import make_friedman1
from sklearn.linear_model import LinearRegression

import hingekit as hk
from hingekit.datasets import make_hammerstein, make_water_heater


def _surface(n, seed, noise=0.3):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-3, 3, (n, 2))
    return X, 3 * np.sin(X[:, 0]) * np.sin(X[:, 1]) + noise * rng.normal(size=n)


@pytest.fixture(scope="module")
def grown():
    X, y = _surface(1500, 0)
    tree = hk.HingingHyperplaneTree(4, random_state=0).fit(X[:800], y[:800])
    return tree, X, y


# ------------------------------------------------------------------ pruning and size
def test_pruning_path_is_nested_and_ends_in_one_hinge(grown):
    tree, X, y = grown
    path = hk.pruning_path(tree, X[800:1100], y[800:1100])
    leaves = [row["n_leaves"] for row in path]
    assert leaves[0] == tree.n_leaves_ and leaves[-1] == 1
    assert all(a > b for a, b in pairwise(leaves))
    sse = [row["train_sse"] for row in path]
    assert all(a <= b + 1e-9 for a, b in pairwise(sse))
    assert path[0]["rmse"] == pytest.approx(hk.rmse(y[800:1100], tree.predict(X[800:1100])))


def test_prune_tree_returns_a_working_copy(grown):
    tree, X, _ = grown
    before = tree.n_leaves_
    small = hk.prune_tree(tree, n_leaves=4)
    assert small.n_leaves_ <= 4 and tree.n_leaves_ == before
    assert [n.node_id for n in small.nodes_] == list(range(small.n_nodes_))
    assert small.predict(X[:5]).shape == (5,)
    coef, intercept = small.local_models(X[:20])
    assert np.allclose((coef * X[:20]).sum(axis=1) + intercept, small.predict(X[:20]))
    assert len(hk.linear_regions(small)) <= 8
    again = hk.mlops.from_dict(json.loads(json.dumps(hk.mlops.to_dict(small))))
    assert np.allclose(again.predict(X[:50]), small.predict(X[:50]))


def test_prune_tree_by_validation_does_not_hurt(grown):
    tree, X, y = grown
    chosen = hk.prune_tree(tree, X_val=X[800:1100], y_val=y[800:1100])
    one_se = hk.prune_tree(tree, X_val=X[800:1100], y_val=y[800:1100], one_se=True)
    val = lambda m: hk.rmse(y[800:1100], m.predict(X[800:1100]))  # noqa: E731
    assert val(chosen) <= val(tree) + 1e-12
    assert one_se.n_leaves_ <= chosen.n_leaves_
    assert hk.prune_tree(tree, alpha=0.0).n_leaves_ == tree.n_leaves_
    assert hk.prune_tree(tree, alpha=1e12).n_leaves_ == 1
    with pytest.raises(ValueError, match="exactly one"):
        hk.prune_tree(tree)
    with pytest.raises(ValueError, match="exactly one"):
        hk.prune_tree(tree, alpha=1.0, n_leaves=2)


def test_information_criteria_penalise_size(grown):
    tree, X, y = grown
    full = hk.information_criteria(tree, X[:800], y[:800])
    small = hk.information_criteria(hk.prune_tree(tree, n_leaves=2), X[:800], y[:800])
    assert full["n_parameters"] > small["n_parameters"]
    assert full["rmse"] < small["rmse"]
    assert set(full) == {"n_parameters", "rmse", "aic", "bic", "gcv"}
    net = hk.AdditiveHingeRegressor(3, n_restarts=1, random_state=0).fit(X[:300], y[:300])
    assert hk.selection.n_parameters(net) == 3 * 4


def test_select_size_finds_a_reasonable_number_of_hinges():
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (400, 1))
    y = np.abs(X[:, 0]) + 0.1 * rng.normal(size=400)
    result = hk.select_size(
        lambda k: hk.AdditiveHingeRegressor(k, n_restarts=2, random_state=0), X, y, [1, 2, 3], cv=3
    )
    assert result["best_one_se"] == 1
    assert result["mean"].shape == (3,) and result["best"] in (1, 2, 3)


# ------------------------------------------------------------------------ uncertainty
def test_conformal_intervals_cover(grown):
    tree, X, y = grown
    for by_region in (False, True):
        ci = hk.ConformalIntervals(tree, alpha=0.1, by_region=by_region).fit(
            X[800:1150], y[800:1150]
        )
        assert 0.84 <= ci.coverage(X[1150:], y[1150:]) <= 0.97
        centre, low, high = ci.predict(X[1150:1160])
        assert np.all(low < centre) and np.all(centre < high)
    assert len(ci.region_width_) >= 1
    with pytest.raises(ValueError, match="alpha"):
        hk.ConformalIntervals(tree, alpha=1.5)


def test_conformal_widths_follow_the_noise():
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, (3000, 1))
    y = np.abs(X[:, 0]) + np.where(X[:, 0] > 0, 0.5, 0.05) * rng.normal(size=3000)
    tree = hk.HingingHyperplaneTree(0, random_state=0).fit(X[:1000], y[:1000])
    ci = hk.ConformalIntervals(tree, min_region=50).fit(X[1000:2000], y[1000:2000])
    widths = ci.widths(np.array([[-0.5], [0.5]]))
    assert widths[1] > 3 * widths[0]


def test_local_confidence_band_shrinks_with_data():
    rng = np.random.default_rng(2)
    X = rng.uniform(-1, 1, (2000, 1))
    y = np.abs(X[:, 0]) + 0.2 * rng.normal(size=2000)
    grid = np.linspace(-0.9, 0.9, 30)[:, None]
    bands = []
    for n in (200, 2000):
        tree = hk.HingingHyperplaneTree(0, random_state=0).fit(X[:n], y[:n])
        bands.append(np.nanmean(hk.local_confidence_band(tree, X[:n], y[:n], grid)))
    assert bands[1] < 0.6 * bands[0]


def test_performance_monitor_flags_the_region_that_changed(grown):
    tree, X, y = grown
    monitor = hk.PerformanceMonitor(tree).fit(X[800:1150], y[800:1150])
    calm = monitor.check(X[1150:], y[1150:])
    assert not calm["degraded"]
    shifted = y[1150:] + 2.0 * (X[1150:, 0] > 0)
    report = monitor.check(X[1150:], shifted)
    assert report["degraded"] and report["flagged_regions"]
    touched = {r["region"] for r in report["regions"] if r["flag"]}
    ids = hk.analysis.region_ids(tree, X[1150:])
    assert all(np.mean(X[1150:][ids == key, 0] > 0) > 0.3 for key in touched)
    assert not monitor.update(X[1150:], y[1150:])
    assert monitor.update(X[1150:], y[1150:] + 2.0)
    assert monitor.alarm_at_ is not None and monitor.alarm_at_ > 350
    monitor.reset()
    assert monitor.alarm_at_ is None


# --------------------------------------------------------------- structured dynamics
def test_hammerstein_recovers_the_curve_and_the_dynamics():
    train, test = make_hammerstein(800, random_state=0), make_hammerstein(800, random_state=1)
    model = hk.HammersteinModel(4).fit(train.y, train.u)
    linear = hk.NARXModel(LinearRegression()).fit(train.y, train.u)
    assert model.free_run_rmse(test.y, test.u) < 0.1 * linear.free_run_rmse(test.y, test.u)
    assert model.a_[0] == pytest.approx(0.9, abs=0.02)
    grid = np.linspace(-1.8, 1.8, 9)
    assert np.allclose(model.static_curve(grid), grid**2, atol=0.25)
    assert model.linear_properties()["gain"] == pytest.approx(1.0, abs=1e-6)
    assert model.predict(test.y, test.u).shape == (800 - model.lag,)


def test_wiener_recovers_a_saturating_output():
    def record(seed):
        rng = np.random.default_rng(seed)
        u = np.repeat(rng.uniform(-2, 2, 160), 5)
        x = np.zeros(800)
        for k in range(799):
            x[k + 1] = 0.8 * x[k] + 0.2 * u[k]
        return u, np.tanh(1.5 * x) + 0.01 * rng.normal(size=800)

    (u, y), (u2, y2) = record(0), record(1)
    model = hk.WienerModel(4).fit(y, u)
    linear = hk.NARXModel(LinearRegression()).fit(y, u)
    assert model.free_run_rmse(y2, u2) < 0.3 * linear.free_run_rmse(y2, u2)
    assert model.linear_properties()["gain"] == pytest.approx(1.0, abs=1e-6)
    grid = np.array([-1.5, 0.0, 1.5])
    assert np.allclose(model.static_curve(grid), np.tanh(1.5 * grid), atol=0.1)


@pytest.mark.parametrize(
    "estimator",
    [hk.HingingHyperplaneTree(1, random_state=0), hk.AdditiveHingeRegressor(2, random_state=0)],
)
def test_fit_simulation_improves_the_free_run(estimator):
    train, test = make_water_heater(1000, random_state=0), make_water_heater(1000, random_state=1)
    model = hk.NARXModel(estimator, n_y=2, n_u=2, delay=3).fit(train.y, train.u)
    before = model.free_run_rmse(test.y, test.u, clip=(0, 60))
    report = hk.fit_simulation(model, train.y, train.u)
    assert report["after"] <= report["before"]
    assert model.free_run_rmse(test.y, test.u, clip=(0, 60)) < before
    with pytest.raises(TypeError):
        hk.fit_simulation(hk.NARXModel(LinearRegression()).fit(train.y, train.u), train.y, train.u)


# ------------------------------------------------------------ EHH, PARC, shared hinges
def test_ehh_selects_the_relevant_inputs_and_is_piecewise_linear():
    X, y = make_friedman1(1200, noise=1.0, random_state=0)
    Xt, yt = make_friedman1(2000, noise=0.0, random_state=1)
    model = hk.EHHRegressor(random_state=0).fit(X, y)
    assert set(model.selected_features_) <= {0, 1, 2, 3, 4}
    assert hk.rmse(yt, model.predict(Xt)) < 0.7
    coef, intercept = model.local_models(Xt[:200])
    assert np.allclose((coef * Xt[:200]).sum(axis=1) + intercept, model.predict(Xt[:200]))
    table = model.anova_table()
    assert any(row["degree"] == 2 for row in table)
    fixed = hk.EHHRegressor(alpha=0.05, random_state=0).fit(X, y)
    assert fixed.alpha_ == 0.05
    assert hk.EHHRegressor(random_state=0).fit(X[:, :1], y).predict(X[:3, :1]).shape == (3,)


def test_adaptive_lasso_pruning_matches_the_stepwise_model():
    X, y = make_friedman1(1000, noise=1.0, random_state=0)
    Xt, yt = make_friedman1(2000, noise=0.0, random_state=1)
    stepwise = hk.AdaptiveHingeRegressor(31).fit(X, y)
    fast = hk.AdaptiveHingeRegressor(31, pruning="lasso").fit(X, y)
    assert hk.rmse(yt, fast.predict(Xt)) < 1.25 * hk.rmse(yt, stepwise.predict(Xt))
    with pytest.raises(ValueError, match="pruning"):
        hk.AdaptiveHingeRegressor(pruning="other").fit(X, y)


def test_parc_finds_the_two_sides_of_a_hinge():
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (600, 2))
    y = np.abs(X[:, 0]) + 0.5 * X[:, 1] + 0.02 * rng.normal(size=600)
    model = hk.PARCRegressor(2, random_state=0).fit(X, y)
    assert model.n_regions_ == 2
    assert hk.rmse(y, model.predict(X)) < 0.1
    slopes = np.sort(model.planes_[:, 0])
    assert slopes == pytest.approx([-1.0, 1.0], abs=0.1)
    regions = hk.linear_regions(model, X, bounds=[[-2, 2], [-2, 2]])
    assert sum(r.n_samples for r in regions) == 600
    assert hk.extrema(model, [[-2, 2], [-2, 2]])["max"] == pytest.approx(3.0, abs=0.15)
    assert set(np.unique(model.apply(X))) == {0, 1}


def test_multi_output_model_shares_its_hinges():
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (500, 2))
    Y = np.column_stack([np.abs(X[:, 0]) + X[:, 1], 2 * np.abs(X[:, 0]) - X[:, 1]])
    model = hk.MultiOutputHingeRegressor(1, random_state=0).fit(X, Y)
    prediction = model.predict(X)
    assert prediction.shape == (500, 2)
    assert np.sqrt(np.mean((prediction - Y) ** 2)) < 1e-3
    coef, intercept = model.local_models(X[:10])
    assert coef.shape == (10, 2, 2) and intercept.shape == (10, 2)
    assert np.allclose(np.einsum("noj,nj->no", coef, X[:10]) + intercept, prediction[:10])
    assert model.active(X).shape == (500, 1)
    assert hk.DriftMonitor(model).fit(X).check(X)["psi"] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("name", ["EHHRegressor", "PARCRegressor", "MultiOutputHingeRegressor"])
def test_new_models_survive_json(name, tmp_path):
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (300, 2))
    y = np.abs(X[:, 0]) + X[:, 1]
    model = getattr(hk, name)(random_state=0).fit(X, y)
    path = hk.save_model(model, tmp_path / "model.json")
    assert np.allclose(hk.load_model(path).predict(X), model.predict(X))


def test_new_plots_draw(grown):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    from hingekit import plotting

    tree, X, y = grown
    path = hk.pruning_path(tree, X[800:1100], y[800:1100])
    assert len(plotting.plot_pruning_path(path, chosen=4).lines) == 2
    ci = hk.ConformalIntervals(tree).fit(X[800:1100], y[800:1100])
    centre, low, high = ci.predict(X[1100:1200])
    ax = plotting.plot_intervals(X[1100:1200, 0], centre, low, high, y[1100:1200])
    assert len(ax.collections) == 2
    grid = np.linspace(0, 1, 5)
    assert len(plotting.plot_static_curve(grid, {"process": grid, "model": grid**2}).lines) == 2


# ------------------------------------------------------------- exports of every model
@pytest.mark.parametrize(
    "name",
    ["boost", "adaptive", "ehh", "parc", "shared"],
)
def test_onnx_export_of_the_other_models(name, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (400, 3))
    y = np.abs(X[:, 0]) + X[:, 1] * np.maximum(X[:, 2], 0)
    model = {
        "boost": hk.HingeBoostingRegressor(6, random_state=0),
        "adaptive": hk.AdaptiveHingeRegressor(15),
        "ehh": hk.EHHRegressor(random_state=0),
        "parc": hk.PARCRegressor(3, random_state=0),
        "shared": hk.MultiOutputHingeRegressor(2, random_state=0),
    }[name]
    target = np.column_stack([y, X[:, 0] - y]) if name == "shared" else y
    model.fit(X, target)
    hk.mlops.to_onnx(model, tmp_path / "model.onnx")
    session = ort.InferenceSession(str(tmp_path / "model.onnx"))
    out = session.run(None, {session.get_inputs()[0].name: X.astype(np.float32)})[0]
    reference = model.predict(X)
    difference = np.abs(out.reshape(reference.shape) - reference)
    # single precision can route a sample on a boundary to the other side of a split
    assert np.median(difference) < 1e-5
    assert np.mean(difference < 1e-3) > 0.97


def test_tree_classifier_has_local_models_and_a_file_format():
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (500, 3))
    y = np.abs(X[:, 0]) + X[:, 1]
    labels = (y > 1).astype(int) + (y > 2)
    clf = hk.HingeTreeClassifier(2, random_state=0).fit(X, labels)
    coef, intercept = clf.local_models(X)
    scores = np.einsum("ncj,nj->nc", coef, X) + intercept
    assert coef.shape == (500, 3, 3)
    assert np.array_equal(clf.classes_[scores.argmax(axis=1)], clf.predict(X))
    again = hk.mlops.from_dict(json.loads(json.dumps(hk.mlops.to_dict(clf))))
    assert np.allclose(again.predict_proba(X), clf.predict_proba(X))
    assert hk.DriftMonitor(clf).fit(X).check(X)["psi"] == pytest.approx(0.0, abs=1e-9)
    assert hk.feature_importance(clf, X).shape == (3,)
