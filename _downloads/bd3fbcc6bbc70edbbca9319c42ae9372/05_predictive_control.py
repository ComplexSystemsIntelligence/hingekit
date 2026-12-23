"""
Model predictive control on the local linear models of a hinge tree
===================================================================

The gain of the water heater is small at both ends of its operating range and large in
the middle, so its static curve bends.  One linear model for the whole range is a
straight line through that curve: right in the middle and wrong at the outer setpoints,
where its controller arrives with the input too far out and overshoots.  A controller
that reads the local linear model off a hinge tree follows the bend and overshoots less.

Run:  python examples/05_predictive_control.py [--plot]

.. admonition:: In the book

   `Chapter 10 of the book <../book/10-dynamic-systems-local-linear-models.html>`__, *Dynamic systems, local linear models and predictive control*, explains the method. Its worked example, :ref:`sphx_glr_auto_examples_book_ch10_dynamics_control.py`, goes through the functions and their parameters step by step.
"""

from __future__ import annotations

import sys

import numpy as np
from scipy.optimize import brentq
from sklearn.linear_model import LinearRegression

from hingekit import (
    HingingHyperplaneTree,
    PredictiveController,
    constraints,
    narx_regressors,
    run_closed_loop,
)
from hingekit.datasets import make_water_heater
from hingekit.processes import WaterHeater

N_Y, N_U, DELAY = 2, 2, 3
record = make_water_heater(1000, random_state=0)
X, y = narx_regressors(record.y, record.u, n_y=N_Y, n_u=N_U, delay=DELAY)

models = {
    "Linear model": LinearRegression(),
    "Hinge tree, 4 local models": HingingHyperplaneTree(max_depth=1, random_state=0),
    "Hinge tree, shared dynamics": HingingHyperplaneTree(
        max_depth=1,
        equality_constraints=constraints.shared_coefficients(N_Y + N_U, range(N_Y)),
        random_state=0,
    ),
}

# Setpoint steps across the operating range; the controller knows the coming setpoints
# over its horizon.
setpoint = np.repeat([25.0, 34.0, 25.0, 16.0, 25.0, 34.0], [20, 100, 100, 100, 100, 100])
heater = WaterHeater()
u_start = brentq(lambda u: float(heater.static_output(u)) - setpoint[0], 0.0, 1.0)

print("SSE: sum of squared tracking errors.  CE: sum of squared input moves.")
print("Overshoot above the 34 degree setpoint, undershoot below the 16 degree one.")
print(f"{'Model in the controller':30s} {'SSE':>7s} {'CE':>7s} {'over':>7s} {'under':>7s}")
loops = {}
for name, model in models.items():
    model.fit(X, y)
    heater.reset(u_start)
    controller = PredictiveController(
        model,
        n_y=N_Y,
        n_u=N_U,
        delay=DELAY,
        horizon=9,
        control_horizon=2,
        move_penalty=20.0,
        error_filter=0.95,
    )
    out, u = run_closed_loop(controller, heater, setpoint, u_start=u_start, preview=True)
    loops[name] = (out, u)
    print(
        f"{name:30s} {np.sum((setpoint - out) ** 2):7.0f} {np.sum(np.diff(u) ** 2):7.2f}"
        f" {out.max() - 34.0:7.2f} {16.0 - out.min():7.2f}"
    )

if "--plot" in sys.argv:
    import matplotlib.pyplot as plt

    from hingekit import plotting

    with plotting.style():
        fig = plotting.plot_closed_loop(
            setpoint,
            {
                "controller with the linear model": loops["Linear model"],
                "controller with the hinge tree, 4 local models": loops[
                    "Hinge tree, 4 local models"
                ],
            },
            colors=[plotting.COLORS[1], plotting.COLORS[0]],
            y_label="outlet temperature, degrees C",
            u_label="heating signal",
        )
        fig.savefig("control_closed_loop.png", dpi=150)
    print("\nSaved control_closed_loop.png")
