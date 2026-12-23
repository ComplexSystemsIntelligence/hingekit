"""
A process model from the record to the controller
=================================================

The water heater of `Chapter 10 of the book <../../book/10-dynamic-systems-local-linear-models.html>`__ is taken through the whole chain: regressors,
choice of the orders, one-step and free-run accuracy, local linear models, the
static curve, a structured alternative, a refinement on the free run, and
finally a predictive controller with its tuning parameters.

.. admonition:: In the book

   This page is the worked example of `Chapter 10 of the book <../../book/10-dynamic-systems-local-linear-models.html>`__, *Dynamic systems, local linear models and predictive control*, which gives the theory, the algorithms and the parameters behind it. The same code and output close the chapter in the `web edition <../../book/10-dynamic-systems-local-linear-models.html#worked-example>`__ and in the `PDF <../../hingekit-book.pdf>`__. Every function used below links to its page in the API reference.
"""

# %%
# The record and the regressors
# -----------------------------
# ``make_water_heater`` returns an identification record: the heating signal
# ``u`` between zero and one, held for random intervals, and the outlet
# temperature ``y``, sampled every two seconds. ``narx_regressors`` turns the
# two series into a regression problem; with two past outputs, two past inputs
# and a delay of three samples a row is
# :math:`[y(k-1), y(k-2), u(k-3), u(k-4)]` and the target is :math:`y(k)`.
import numpy as np
from sklearn.linear_model import LinearRegression

import hingekit as hk
from hingekit.datasets import make_water_heater
from hingekit.processes import WaterHeater

train, valid, test = (
    make_water_heater(1000, random_state=s) for s in (0, 2, 1)
)
Xr, target = hk.narx_regressors(train.y, train.u, n_y=2, n_u=2, delay=3)
np.set_printoptions(precision=3, suppress=True)
print("record:", train.y.shape, " regressors:", Xr.shape)
print("first row:", Xr[0], " target:", round(target[0], 3))

# %%
# Choosing the orders
# -------------------
# ``select_orders`` fits every combination of the candidate orders and delays
# on the training record and ranks them by the free-run error on a validation
# record. The table shows the four best and the two worst of the sixteen
# candidates. Second-order models with a delay of three or four samples lead.
# The process responds to its input after three samples, and models with a
# shorter delay are at the bottom of the list: their free run is unstable,
# because they have to explain a response from inputs that have not yet acted.
# The rest of the example uses two past outputs, two past inputs and the delay
# of three that the physics of the process gives.
table = hk.select_orders(
    lambda: hk.HingingHyperplaneTree(
        1, method="newton", random_state=0
    ),
    train.y,
    train.u,
    valid.y,
    valid.u,
    n_y=(1, 2),
    n_u=(1, 2),
    delay=(1, 2, 3, 4),
)
print("rank  n_y  n_u  delay  free-run RMSE on the validation record")
for rank in (0, 1, 2, 3, len(table) - 2, len(table) - 1):
    row = table[rank]
    error = row["free_run_rmse"]
    shown = f"{error:13.3f}" if error < 1e3 else "     unstable"
    print(
        f"{rank + 1:4d}  {row['n_y']:3d}  {row['n_u']:3d}  {row['delay']:5d}  {shown}"
    )

# %%
# Four models, two ways of judging them
# -------------------------------------
# ``NARXModel`` wraps any regressor. The table repeats the comparison of the
# chapter and adds the number of parameters. One step ahead all models look
# alike; in free run the hinge models are several times better than the linear
# one.
#
# Free run of the linear model and of the sum of three hinges on the
# test record; the lower panel is the heating signal.
from hingekit import constraints, plotting

estimators = {
    "linear ARX": LinearRegression(),
    "hinge tree, 1 hinge": hk.HingingHyperplaneTree(1, random_state=0),
    "tree, shared dynamics": hk.HingingHyperplaneTree(
        1,
        equality_constraints=constraints.shared_coefficients(4, [0, 1]),
        random_state=0,
    ),
    "sum of 3 hinges": hk.AdditiveHingeRegressor(3, random_state=0),
}
models, runs = {}, {}
print("model                  one-step RMSE  free-run RMSE")
for label, estimator in estimators.items():
    model = hk.NARXModel(
        estimator, n_y=2, n_u=2, delay=3, sample_time=2.0
    ).fit(train.y, train.u)
    models[label] = model
    runs[label] = model.simulate(test.y, test.u, clip=(0, 60))
    one_step = hk.rmse(
        test.y[model.lag :], model.predict(test.y, test.u)
    )
    print(
        f"{label:21s}  {one_step:13.3f}  {model.free_run_rmse(test.y, test.u, clip=(0, 60)):13.3f}"
    )
with plotting.style():
    plotting.plot_simulation(
        test.y,
        {k: runs[k] for k in ("linear ARX", "sum of 3 hinges")},
        test.u,
        window=slice(100, 500),
        y_label="outlet temperature, °C",
        u_label="heating signal",
    )

# %%
# Local linear models along the operating range
# ---------------------------------------------
# At an operating point the hinge model is a linear difference equation, and
# ``local_arx`` returns its coefficients with the gain, the poles and the time
# constants. The table evaluates the sum of three hinges at five steady states.
# The model has a low gain at both ends of the range and a high one in the
# middle; with three hinges it has three levels, a coarse picture of the true
# gain, which rises to a peak at the centre. The dominant time constant is the
# same everywhere: the nonlinearity of the heater is in its gain, as expected
# for a process whose heating power is a nonlinear function of the signal.
heater = WaterHeater()
model = models["sum of 3 hinges"]
print(
    "  u    steady y   gain   true gain   poles           time constant, s"
)
for u0 in (0.1, 0.3, 0.5, 0.7, 0.9):
    y0 = float(heater.static_output(u0))
    local = model.local_arx([y0, y0], [u0, u0])
    true_gain = float(
        np.gradient(
            heater.static_output(np.array([u0 - 0.01, u0, u0 + 0.01])),
            0.01,
        )[1]
    )
    print(
        f"{u0:4.1f}  {y0:8.1f}  {local['gain']:6.1f}  {true_gain:9.1f}   "
        f"{np.round(np.abs(local['poles']), 2)!s:14s}  {local['time_constants'][0]:6.1f}"
    )

# %%
# A structured alternative and a refinement
# -----------------------------------------
# The heater is a Hammerstein process, and ``HammersteinModel`` has exactly
# that structure: one static curve and one linear model. ``fit_simulation``
# takes the opposite route and improves a general model by fitting its planes
# to the free run. Both bring a small model close to the accuracy of a larger
# one.
ham = hk.HammersteinModel(
    4, n_y=2, n_u=2, delay=3, sample_time=2.0
).fit(train.y, train.u)
props = ham.linear_properties()
print(
    f"Hammerstein model: free-run RMSE {ham.free_run_rmse(test.y, test.u):.3f}, time constants "
    f"{np.round(props['time_constants'], 1)} s, knots of the curve at u = {np.round(ham.knots_, 2)}"
)
small = hk.NARXModel(
    hk.AdditiveHingeRegressor(2, random_state=0), n_y=2, n_u=2, delay=3
)
small.fit(train.y, train.u)
before = small.free_run_rmse(test.y, test.u, clip=(0, 60))
hk.fit_simulation(small, train.y, train.u)
print(
    f"sum of 2 hinges: free-run RMSE {before:.3f} -> "
    f"{small.free_run_rmse(test.y, test.u, clip=(0, 60)):.3f} after fitting to the free run"
)

# %%
# The controller and its tuning
# -----------------------------
# ``PredictiveController`` takes the model and four tuning parameters: the
# prediction horizon, the control horizon, the penalty on the input moves and
# the constant of the filter that corrects the model with the measured error.
# The setpoint is moved in steps across the operating range. The table varies
# one parameter at a time around a base setting, for the linear model and for
# the hinge tree with shared dynamics, and reports the sum of squared errors,
# the sum of squared input moves and the largest overshoot.
#
# A larger move penalty calms the input. A short prediction horizon makes the
# controller short-sighted: it moves the input more and tracks worse. In every
# setting the controller with the hinge model overshoots less than the one
# with the linear model, because its internal model has a gain that is closer
# to that of the process at the ends of the range. The squared error does not
# show this: it is dominated by the delay after each setpoint step, and with a
# small move penalty the hinge-based controller even pays for its livelier
# input with a larger error.
#
# Closed-loop responses with the base setting: linear internal model
# against the hinge tree with shared dynamics.
from scipy.optimize import brentq

setpoint = np.repeat(
    [25.0, 34.0, 25.0, 16.0, 25.0, 34.0], [20, 100, 100, 100, 100, 100]
)
u_start = brentq(
    lambda u: float(heater.static_output(u)) - setpoint[0], 0.0, 1.0
)
Xr, target = hk.narx_regressors(train.y, train.u, n_y=2, n_u=2, delay=3)
internal = {
    "linear": LinearRegression().fit(Xr, target),
    "hinge": hk.HingingHyperplaneTree(
        1,
        equality_constraints=constraints.shared_coefficients(4, [0, 1]),
        random_state=0,
    ).fit(Xr, target),
}


def closed_loop(model, **tuning):
    settings = {
        "horizon": 9,
        "control_horizon": 2,
        "move_penalty": 20.0,
        "error_filter": 0.95,
    }
    settings.update(tuning)
    controller = hk.PredictiveController(
        model, n_y=2, n_u=2, delay=3, **settings
    )
    heater.reset(u_start)
    return hk.run_closed_loop(
        controller, heater, setpoint, u_start=u_start, preview=True
    )


loops = {}
print(
    "setting             model    squared error  squared moves  overshoot, °C"
)
for label, tuning in (
    ("base", {}),
    ("move_penalty=5", {"move_penalty": 5.0}),
    ("move_penalty=80", {"move_penalty": 80.0}),
    ("horizon=5", {"horizon": 5}),
    ("control_horizon=1", {"control_horizon": 1}),
):
    for name, model in internal.items():
        out, u = closed_loop(model, **tuning)
        if label == "base":
            loops[name] = (out, u)
        print(
            f"{label:18s}  {name:7s}  {np.sum((setpoint - out) ** 2):13.0f}"
            f"  {np.sum(np.diff(u) ** 2):13.2f}  {out.max() - 34.0:13.2f}"
        )
with plotting.style():
    plotting.plot_closed_loop(
        setpoint,
        {
            "linear internal model": loops["linear"],
            "hinge tree": loops["hinge"],
        },
        colors=[plotting.COLORS[1], plotting.COLORS[0]],
        y_label="outlet temperature, °C",
        u_label="heating signal",
    )
