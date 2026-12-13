"""Files, exports, monitoring, updating; dynamic models and the pH process."""

import json

import numpy as np
import pytest
from sklearn.datasets import load_iris, make_friedman1

import hingekit as hk
from hingekit.datasets import make_ph_process, make_sine_product, make_water_heater
from hingekit.mlops import MILPModel, from_dict, optimize_output, to_dict, to_milp, to_onnx
from hingekit.processes import PHProcess


@pytest.fixture(scope="module")
def data():
    X, y = make_friedman1(600, noise=0.5, random_state=0)
    return X[:, :5], y


def _models():
    return [
        hk.HingingHyperplaneTree(2, random_state=0),
        hk.AdditiveHingeRegressor(3, n_restarts=2, random_state=0),
        hk.GeneralizedHingeRegressor(2, n_restarts=1, random_state=0),
        hk.MaxAffineRegressor(3, n_restarts=1, random_state=0),
        hk.DCHingeRegressor(2, 2, n_restarts=1, random_state=0),
        hk.AdaptiveHingeRegressor(9),
        hk.HingeBoostingRegressor(4, random_state=0),
    ]


@pytest.mark.parametrize("model", _models(), ids=lambda m: type(m).__name__)
def test_json_round_trip_and_onnx(model, data, tmp_path):
    X, y = data
    model.fit(X, y)
    path = hk.save_model(model, tmp_path / "model.json")
    stored = json.loads(path.read_text())
    assert stored["format"] == "hingekit-model" and stored["type"] == type(model).__name__
    restored = hk.load_model(path)
    assert np.allclose(restored.predict(X), model.predict(X))
    coef, intercept = restored.local_models(X[:5])
    assert np.allclose((coef * X[:5]).sum(axis=1) + intercept, model.predict(X[:5]))
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    with pytest.raises(TypeError, match="ONNX"):
        to_onnx(hk.HingeTreeClassifier(0).fit(X, (X[:, 0] > np.median(X[:, 0])).astype(int)))
    session = ort.InferenceSession(to_onnx(model, tmp_path / "m.onnx").SerializeToString())
    out = session.run(None, {"X": X.astype(np.float32)})[0].ravel()
    assert np.allclose(out, model.predict(X), atol=1e-3)


def test_classifier_round_trip_and_unknown_files():
    X, y = load_iris(return_X_y=True)
    clf = hk.AdditiveHingeClassifier(3, random_state=0).fit(X, y)
    assert np.allclose(from_dict(to_dict(clf)).predict_proba(X), clf.predict_proba(X))
    with pytest.raises(ValueError, match="Not a hingekit"):
        from_dict({"format": "other"})
    newer = to_dict(clf) | {"schema": 99}
    with pytest.raises(ValueError, match="schema"):
        from_dict(newer)
    with pytest.raises(TypeError, match="cannot be stored"):
        to_dict(object())


def test_constrained_tree_survives_the_file(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 4, (200, 1))
    y = 1 - np.exp(-X[:, 0]) + 0.05 * rng.normal(size=200)
    tree = hk.HingingHyperplaneTree(1, constraints=hk.constraints.monotone(1, 0), random_state=0)
    tree.fit(X, y)
    restored = hk.load_model(hk.save_model(tree, tmp_path / "t.json"))
    assert np.allclose(restored.predict(X), tree.predict(X))
    assert np.allclose(restored.constraints[0], tree.constraints[0])


@pytest.mark.parametrize("index", [0, 1])
def test_milp_optimum_equals_the_exact_extremum(index, data):
    X, y = data
    model = _models()[index].fit(X, y)
    box = np.c_[np.zeros(5), np.ones(5)]
    problem = to_milp(model, box)
    assert isinstance(problem, MILPModel) and problem.n_binaries > 0
    for maximize, key in ((True, "max"), (False, "min")):
        found = optimize_output(model, box, maximize=maximize)
        assert found["optimal"]
        assert np.isclose(found["y"], hk.extrema(model, box)[key], atol=1e-6)
    budget = optimize_output(model, box, maximize=True, constraints=(np.ones((1, 5)), [2.0]))
    assert budget["x"].sum() <= 2.0 + 1e-6
    assert budget["y"] <= optimize_output(model, box, maximize=True)["y"] + 1e-9
    with pytest.raises(TypeError, match="supports"):
        to_milp(hk.AdaptiveHingeRegressor(5).fit(X, y), box)


def test_drift_monitor_separates_same_and_shifted_data(data):
    X, y = data
    tree = hk.HingingHyperplaneTree(2, random_state=0).fit(X, y)
    monitor = hk.DriftMonitor(tree).fit(X[:400])
    same = monitor.check(X[400:])
    assert not same["drift"] and same["out_of_range_share"] < 0.1
    shifted = X[400:].copy()
    shifted[:, 0] = 0.4 * shifted[:, 0] + 0.9
    report = monitor.check(shifted)
    assert report["drift"] and report["psi"] > same["psi"]
    assert report["out_of_range_share"] > 0.3
    assert np.isclose(report["new_share"].sum(), 1.0)
    assert monitor.extrapolation(shifted).mean() == report["extrapolation_share"]
    assert not monitor.extrapolation(X[:400]).any()


@pytest.mark.parametrize("index", [0, 1])
def test_recursive_update_follows_a_changed_process(index, data):
    X, y = data
    model = _models()[index].fit(X, y)
    base = hk.rmse(y, model.predict(X))
    changed = 1.3 * y + 2.0
    before = hk.rmse(changed, model.predict(X))
    updater = hk.RecursiveUpdater(model, forgetting=0.999, initial_covariance=100.0, X_reference=X)
    for _ in range(2):
        updater.partial_fit(X, changed)
    after = hk.rmse(changed, model.predict(X))
    assert after < 0.5 * before and after < 1.3 * base * 1.15
    assert updater.n_updates_ == 2 * X.shape[0]
    coef, intercept = model.local_models(X)
    assert np.allclose((coef * X).sum(axis=1) + intercept, model.predict(X))
    with pytest.raises(ValueError, match="forgetting"):
        hk.RecursiveUpdater(model, forgetting=0.0)
    with pytest.raises(TypeError, match="supports"):
        hk.RecursiveUpdater(hk.AdaptiveHingeRegressor())


def test_model_card_names_the_model_and_its_inputs(data):
    X, y = data
    tree = hk.HingingHyperplaneTree(1, random_state=0).fit(X, y)
    card = hk.model_card(
        tree,
        X,
        y,
        name="Demo",
        feature_names=list("abcde"),
        intended_use="a test",
        X_test=X[:50],
        y_test=y[:50],
    )
    assert card.startswith("# Demo") and "| test | 50 |" in card
    assert "Intended use: a test" in card and "| a |" in card


def test_narx_model_fits_simulates_and_analyses_the_water_heater():
    train, test = make_water_heater(800, random_state=0), make_water_heater(600, random_state=1)
    model = hk.NARXModel(
        hk.HingingHyperplaneTree(1, random_state=0), n_y=2, n_u=2, delay=3, sample_time=2.0
    ).fit(train.y, train.u)
    assert model.lag == 4 and model.feature_names == ["y(k-1)", "y(k-2)", "u(k-3)", "u(k-4)"]
    assert model.predict(test.y, test.u).shape == (596,)
    assert model.free_run_rmse(test.y, test.u, clip=(0, 60)) < 1.0
    local = model.local_arx([25.0, 25.0], [0.5, 0.5])
    assert local["stable"] and local["gain"] > 5 and local["time_constants"].size >= 1
    curve = model.static_curve(np.linspace(0.05, 0.95, 10), y_start=15.0)
    assert curve["y"][-1] > curve["y"][0] + 15 and curve["gain"][4] > curve["gain"][0]
    smooth = hk.NARXModel(hk.AdditiveHingeRegressor(3, random_state=0), n_y=2, n_u=2, delay=3)
    smooth.fit(train.y, train.u)
    curve = smooth.static_curve(np.linspace(0.05, 0.95, 10), y_start=15.0)
    assert np.all(np.diff(curve["y"]) > 0)  # a sum of hinges has no jumps


def test_arx_properties_of_known_models():
    first = hk.arx_properties([0.9], [0.1], sample_time=2.0)
    assert np.isclose(first["gain"], 1.0) and first["stable"] and not first["oscillatory"]
    assert np.isclose(first["time_constants"][0], -2.0 / np.log(0.9))
    assert not hk.arx_properties([1.2], [0.1])["stable"]
    assert hk.arx_properties([1.0], [0.1])["gain"] == float("inf")
    assert hk.arx_properties([1.0, -0.5], [0.1])["oscillatory"]


def test_order_selection_ranks_by_free_run():
    train, valid = make_water_heater(500, random_state=0), make_water_heater(400, random_state=1)
    from sklearn.linear_model import LinearRegression

    results = hk.select_orders(
        LinearRegression, train.y, train.u, valid.y, valid.u, n_y=(1, 2), n_u=(1,), delay=(1, 3)
    )
    errors = [r["free_run_rmse"] for r in results]
    assert errors == sorted(errors) and len(results) == 4
    assert results[0]["delay"] == 3


def test_ph_process_has_a_titration_curve():
    process = PHProcess()
    flows = np.array([505.0, 515.0, 517.0, 520.0, 525.0])
    ph = process.static_output(flows)
    assert np.all(np.diff(ph) > 0)
    slope = np.diff(ph) / np.diff(flows)
    assert slope.max() > 10 * slope.min()
    assert np.isclose(process.reset(515.0), ph[1])
    for _ in range(400):
        last = process.step(520.0)
    assert np.isclose(last, ph[3], atol=1e-3)
    record = make_ph_process(300, random_state=0)
    assert record.y.shape == (300,) and 6 < record.y.min() < record.y.max() < 11.5
    X, y = make_sine_product(100, random_state=0)
    assert X.shape == (100, 2) and np.abs(y).max() <= 3
