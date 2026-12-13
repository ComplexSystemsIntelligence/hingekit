import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from hingekit import (
    HingingHyperplaneTree,
    PredictiveController,
    arx_step_response,
    local_linear_model,
    narx_regressors,
    run_closed_loop,
)
from hingekit.datasets import make_water_heater
from hingekit.processes import WaterHeater


class FirstOrderPlant:
    """y(k+1) = a y(k) + b u(k - dead), an exactly known process."""

    def __init__(self, a=0.8, b=0.4, dead=0):
        self.a, self.b, self.dead = a, b, dead
        self.output = 0.0
        self._queue = [0.0] * dead

    def step(self, u):
        self._queue.append(u)
        self.output = self.a * self.output + self.b * self._queue.pop(0)
        return self.output


def _identify(plant, n_u_delay, model=None):
    rng = np.random.default_rng(0)
    u = rng.uniform(0.0, 1.0, size=300)
    y = np.empty(300)
    for k in range(300):
        y[k] = plant.output
        plant.step(u[k])
    X, target = narx_regressors(y, u, n_y=1, n_u=1, delay=n_u_delay)
    return (LinearRegression() if model is None else model).fit(X, target)


def test_step_response_of_a_first_order_system():
    s = arx_step_response([0.8], [0.4], delay=1, horizon=4)
    assert np.allclose(s, [0.4, 0.4 * 1.8, 0.4 * (1 + 0.8 + 0.64), 0.4 * (1 + 0.8 + 0.64 + 0.512)])
    delayed = arx_step_response([0.8], [0.4], delay=3, horizon=5)
    assert np.allclose(delayed, [0.0, 0.0, 0.4, 0.72, 0.976])
    two_inputs = arx_step_response([], [1.0, 2.0], delay=1, horizon=3)
    assert np.allclose(two_inputs, [1.0, 3.0, 3.0])
    with pytest.raises(ValueError, match="delay"):
        arx_step_response([0.5], [1.0], delay=0, horizon=3)
    with pytest.raises(ValueError, match="horizon"):
        arx_step_response([0.5], [1.0], delay=1, horizon=0)


def test_local_linear_model_for_three_kinds_of_model():
    rng = np.random.default_rng(1)
    X = rng.uniform(-1.0, 1.0, size=(300, 2))
    y = 2.0 * X[:, 0] - X[:, 1] + 0.5
    coef, intercept = local_linear_model(LinearRegression().fit(X, y), [0.2, 0.3])
    assert np.allclose(coef, [2.0, -1.0]) and intercept == pytest.approx(0.5)

    tree = HingingHyperplaneTree(max_depth=1, random_state=0).fit(X, np.abs(X[:, 0]) + X[:, 1])
    point = np.array([0.6, -0.2])
    coef, intercept = local_linear_model(tree, point)
    assert coef @ point + intercept == pytest.approx(tree.predict(point[None])[0])
    assert coef == pytest.approx([1.0, 1.0], abs=0.05)

    class Smooth:
        def predict(self, Z):
            return Z[:, 0] ** 2 + 3.0 * Z[:, 1]

    coef, intercept = local_linear_model(Smooth(), [1.5, 2.0])
    assert coef == pytest.approx([3.0, 3.0], abs=1e-6)
    assert coef @ [1.5, 2.0] + intercept == pytest.approx(1.5**2 + 6.0)


@pytest.mark.parametrize("dead", [0, 2])
def test_controller_reaches_the_setpoint_within_bounds(dead):
    model = _identify(FirstOrderPlant(dead=dead), dead + 1)
    controller = PredictiveController(
        model, n_y=1, n_u=1, delay=dead + 1, horizon=8, control_horizon=2, move_penalty=0.05
    )
    plant = FirstOrderPlant(dead=dead)
    setpoint = np.full(60, 1.2)
    y, u = run_closed_loop(controller, plant, setpoint, u_start=0.0)
    assert y[-1] == pytest.approx(1.2, abs=1e-3)
    assert u.min() >= 0.0 and u.max() <= 1.0
    assert controller.gain_ == pytest.approx(0.4 / 0.2, rel=1e-6)


def test_unreachable_setpoint_saturates_and_move_limit_is_kept():
    model = _identify(FirstOrderPlant(), 1)
    controller = PredictiveController(
        model, n_y=1, n_u=1, delay=1, horizon=6, move_penalty=0.01, max_move=0.1
    )
    y, u = run_closed_loop(controller, FirstOrderPlant(), np.full(40, 5.0), u_start=0.0)
    assert u[-1] == pytest.approx(1.0)
    assert np.abs(np.diff(np.concatenate([[0.0], u]))).max() <= 0.1 + 1e-9
    assert y[-1] == pytest.approx(2.0, abs=0.01)  # the gain is 2, the input is capped at 1


def test_preview_acts_before_the_setpoint_changes():
    model = _identify(FirstOrderPlant(dead=2), 3)
    setpoint = np.repeat([0.5, 1.5], [30, 30])
    runs = {}
    for preview in (False, True):
        controller = PredictiveController(
            model, n_y=1, n_u=1, delay=3, horizon=8, control_horizon=2, move_penalty=0.05
        )
        plant = FirstOrderPlant(dead=2)
        runs[preview] = run_closed_loop(controller, plant, setpoint, u_start=0.0, preview=preview)
    sse = {key: np.sum((setpoint - y) ** 2) for key, (y, _) in runs.items()}
    assert sse[True] < sse[False]
    # with preview the input has already moved when the setpoint changes at sample 30
    assert runs[True][1][28] > runs[False][1][28] + 0.05


def test_error_filter_removes_the_offset_of_a_wrong_model():
    model = _identify(FirstOrderPlant(b=0.4), 1)
    biased = FirstOrderPlant(b=0.3)  # the plant has a smaller gain than the model
    with_filter = PredictiveController(model, n_y=1, n_u=1, delay=1, move_penalty=0.05)
    y, _ = run_closed_loop(with_filter, biased, np.full(120, 1.0), u_start=0.0)
    assert y[-1] == pytest.approx(1.0, abs=5e-3)
    assert with_filter.error_ != 0.0


def test_finite_difference_linearisation_drives_any_regressor():
    # A pipeline has neither local_models nor coef_, so its gradient is estimated numerically.
    model = _identify(
        FirstOrderPlant(), 1, make_pipeline(PolynomialFeatures(2), LinearRegression())
    )
    assert not hasattr(model, "coef_") and not hasattr(model, "local_models")
    controller = PredictiveController(model, n_y=1, n_u=1, delay=1, horizon=5, move_penalty=0.05)
    y_closed, _ = run_closed_loop(controller, FirstOrderPlant(), np.full(60, 1.0), u_start=0.0)
    assert y_closed[-1] == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_u": 0}, "n_u"),
        ({"delay": 0}, "delay"),
        ({"delay": 4, "horizon": 3}, "horizon"),
        ({"control_horizon": 0}, "control_horizon"),
        ({"move_penalty": -1.0}, "move_penalty"),
        ({"error_filter": 1.5}, "error_filter"),
        ({"error_filter": 0.0}, "error_filter"),
        ({"u_bounds": (1.0, 0.0)}, "u_bounds"),
        ({"max_move": 0.0}, "max_move"),
    ],
)
def test_controller_validates_parameters(kwargs, match):
    settings = {"n_y": 1, "n_u": 1, "delay": 1, **kwargs}
    with pytest.raises(ValueError, match=match):
        PredictiveController(LinearRegression(), **settings)


def test_controller_needs_enough_history():
    model = _identify(FirstOrderPlant(dead=2), 3)
    controller = PredictiveController(model, n_y=1, n_u=1, delay=3)
    with pytest.raises(ValueError, match="past outputs"):
        controller.control([0.0, 0.0], [0.0, 0.0], 1.0)


# ------------------------------------------------------------------ water heater
def test_water_heater_static_characteristic():
    heater = WaterHeater()
    u = np.linspace(0.0, 1.0, 21)
    curve = heater.static_output(u)
    assert np.all(np.diff(curve) > 0)
    # low gain at both ends, high gain in the middle: a Hammerstein-type nonlinearity
    gain = np.diff(curve) / np.diff(u)
    assert gain[10] > 5 * gain[0] and gain[10] > 5 * gain[-1]
    assert curve[0] == pytest.approx(14.51, abs=0.02)
    assert curve[-1] == pytest.approx(35.25, abs=0.02)
    assert heater.steady_state(0.4)[2 * heater.n_compartments - 1] == pytest.approx(
        float(heater.static_output(0.4))
    )
    assert float(heater.heating_power(0.5)) == pytest.approx(0.5 * heater.max_power)


def test_water_heater_dead_time_and_settling():
    heater = WaterHeater()
    start = heater.reset(0.3)
    response = [heater.step(0.9) for _ in range(400)]
    assert response[0] == pytest.approx(start) and response[1] == pytest.approx(start)
    assert response[2] > start
    assert response[-1] == pytest.approx(float(heater.static_output(0.9)), abs=1e-6)
    assert heater.step(5.0) == pytest.approx(heater.output)  # inputs are clipped, not rejected


def test_water_heater_simulate_is_aligned_like_measured_data():
    heater = WaterHeater()
    heater.reset(0.5)
    u = np.array([0.5, 0.9, 0.9, 0.9, 0.9, 0.9])
    y = heater.simulate(u)
    assert y[0] == pytest.approx(float(heater.static_output(0.5)))
    # u(1) is the first changed input; with delay 3 the first output it moves is y(4)
    assert np.allclose(y[:4], y[0]) and y[4] > y[0]
    assert heater.output > y[-1]


def test_water_heater_flow_and_argument_checks():
    slow, fast = WaterHeater(flow=50.0), WaterHeater(flow=150.0)
    assert float(slow.static_output(0.8)) > float(fast.static_output(0.8))
    no_delay = WaterHeater(dead_time=0.0)
    start = no_delay.reset(0.2)
    assert no_delay.step(0.9) > start
    for kwargs, match in (
        ({"flow": 0.0}, "positive"),
        ({"n_compartments": 0}, "n_compartments"),
        ({"dead_time": 3.0}, "dead_time"),
        ({"dead_time": -2.0}, "dead_time"),
    ):
        with pytest.raises(ValueError, match=match):
            WaterHeater(**kwargs)


def test_make_water_heater_is_reproducible_and_spans_the_range():
    a = make_water_heater(400, random_state=0)
    b = make_water_heater(400, random_state=0)
    assert np.array_equal(a.u, b.u) and np.array_equal(a.y, b.y)
    assert a.u.shape == a.y.shape == (400,)
    assert a.u.min() == 0.0 and a.u.max() == 1.0
    assert a.sample_time == 2.0
    assert 14.0 < a.y.min() < 20.0 and 30.0 < a.y.max() < 36.0


def test_hinge_tree_controls_the_water_heater():
    data = make_water_heater(500, random_state=0)
    X, target = narx_regressors(data.y, data.u, n_y=2, n_u=2, delay=3)
    tree = HingingHyperplaneTree(max_depth=1, random_state=0).fit(X, target)
    heater = WaterHeater()
    heater.reset(0.5)
    controller = PredictiveController(tree, n_y=2, n_u=2, delay=3, move_penalty=20.0)
    setpoint = np.repeat([float(heater.output), 30.0], [5, 75])
    y, u = run_closed_loop(controller, heater, setpoint, u_start=0.5)
    assert abs(y[-1] - 30.0) < 0.3
    assert u.min() >= 0.0 and u.max() <= 1.0


@pytest.mark.parametrize("control_horizon", [3, 5])
@pytest.mark.parametrize("max_move", [1e-3, 1e-4])
def test_move_limit_holds_for_long_control_horizons(control_horizon, max_move):
    # QA M1: from a control horizon of three on, the programme has more than eight rows;
    # an unchecked SLSQP result then exceeded max_move in over a hundred steps.
    record = make_water_heater(1000, random_state=0)
    model = LinearRegression().fit(*narx_regressors(record.y, record.u, n_y=2, n_u=2, delay=3))
    heater = WaterHeater()
    heater.reset(0.45)
    controller = PredictiveController(
        model,
        n_y=2,
        n_u=2,
        delay=3,
        control_horizon=control_horizon,
        move_penalty=0.0,
        max_move=max_move,
    )
    setpoint = np.repeat([25.0, 34.0, 16.0, 30.0], 40)
    _, u = run_closed_loop(controller, heater, setpoint, u_start=0.45, preview=True)
    moves = np.abs(np.diff(np.concatenate([[0.45], u])))
    assert moves.max() <= max_move * (1.0 + 1e-9)
    assert moves.max() >= max_move * (1.0 - 1e-9)  # the limit is used, not undercut


def test_move_limit_is_kept_when_the_input_starts_outside_its_bounds():
    # QA L1: the final clip to u_bounds made one move of 0.4 with max_move=0.05.
    record = make_water_heater(1000, random_state=0)
    model = LinearRegression().fit(*narx_regressors(record.y, record.u, n_y=2, n_u=2, delay=3))
    heater = WaterHeater()
    heater.reset(0.9)
    controller = PredictiveController(
        model, n_y=2, n_u=2, delay=3, u_bounds=(0.0, 0.5), max_move=0.05
    )
    _, u = run_closed_loop(controller, heater, np.full(14, 25.0), u_start=0.9)
    moves = np.diff(np.concatenate([[0.9], u]))
    assert np.abs(moves).max() <= 0.05 * (1.0 + 1e-9)
    np.testing.assert_allclose(u[:8], 0.9 - 0.05 * np.arange(1, 9), atol=1e-9)  # straight back
    assert np.all(u[8:] <= 0.5 + 1e-9)  # and inside the bounds from then on
    # Without a move limit the input returns at once, as before.
    heater.reset(0.9)
    free = PredictiveController(model, n_y=2, n_u=2, delay=3, u_bounds=(0.0, 0.5))
    _, u = run_closed_loop(free, heater, np.full(5, 25.0), u_start=0.9)
    assert np.all((u >= 0.0) & (u <= 0.5))


def test_local_linear_model_does_not_trust_coef_of_a_model_with_a_link():
    # QA M2: a Poisson regressor has coef_ and intercept_, but predicts exp(coef @ x + b).
    from sklearn.linear_model import PoissonRegressor

    rng = np.random.default_rng(0)
    X = rng.uniform(0.0, 2.0, size=(200, 2))
    y = np.exp(0.8 * X[:, 0] - 0.3 * X[:, 1])
    model = PoissonRegressor(alpha=0).fit(X, y)
    x0 = np.array([1.5, 0.5])
    coef, intercept = local_linear_model(model, x0)
    step = 1e-6 * np.eye(2)
    gradient = [(model.predict([x0 + e]) - model.predict([x0 - e]))[0] / 2e-6 for e in step]
    np.testing.assert_allclose(coef, gradient, rtol=1e-5)
    np.testing.assert_allclose(coef @ x0 + intercept, model.predict([x0])[0], rtol=1e-10)
    assert not np.allclose(coef, model.coef_, rtol=0.1)
    # A linear model still returns its coefficients themselves.
    linear = LinearRegression().fit(X, y)
    coef, intercept = local_linear_model(linear, x0)
    assert np.array_equal(coef, linear.coef_) and intercept == linear.intercept_


def test_control_and_data_sets_reject_empty_input():
    # QA L8: these ended in an IndexError or a ZeroDivisionError.
    from hingekit.datasets import make_hammerstein

    plant = FirstOrderPlant()
    controller = PredictiveController(_identify(plant, 1), n_y=1, n_u=1, delay=1)
    with pytest.raises(ValueError, match="setpoint must hold at least one value"):
        controller.control([0.0], [0.0], [])
    with pytest.raises(ValueError, match="n_samples and max_hold must be at least 1"):
        make_water_heater(n_samples=0)
    with pytest.raises(ValueError, match="n_samples and hold must be at least 1"):
        make_hammerstein(hold=0)
