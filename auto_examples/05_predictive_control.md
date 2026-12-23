> The gain of the water heater is small at both ends of its operating range and large in the middle, so its static curve bends.

Source: https://complexsystemsintelligence.github.io/hingekit/auto_examples/05_predictive_control.html

# Model predictive control on the local linear models of a hinge tree

The gain of the water heater is small at both ends of its operating range and large in the middle, so its static curve bends. One linear model for the whole range is a straight line through that curve: right in the middle and wrong at the outer setpoints, where its controller arrives with the input too far out and overshoots. A controller that reads the local linear model off a hinge tree follows the bend and overshoots less.

Run: python examples/05_predictive_control.py [–plot]

In the book

[Chapter 10 of the book](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html), *Dynamic systems, local linear models and predictive control*, explains the method. Its worked example, [A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html#sphx-glr-auto-examples-book-ch10-dynamics-control-py), goes through the functions and their parameters step by step.

![05 predictive control](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_05_predictive_control_001.png)

```
SSE: sum of squared tracking errors.  CE: sum of squared input moves.
Overshoot above the 34 degree setpoint, undershoot below the 16 degree one.
Model in the controller            SSE      CE    over   under
Linear model                       700    0.83    0.71    0.78
Hinge tree, 4 local models         679    0.88    0.33    0.19
Hinge tree, shared dynamics        702    0.85    0.13    0.19

Saved control_closed_loop.png

```

```Python
from __future__ import annotations

import sys

import numpy as np
from scipy.optimize import [brentq](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.brentq.html#scipy.optimize.brentq)
from sklearn.linear_model import [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)

from hingekit import (
    [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree),
    [PredictiveController](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.PredictiveController.html#hingekit.control.PredictiveController),
    constraints,
    narx_regressors,
    run_closed_loop,
)
from hingekit.datasets import [make_water_heater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_water_heater.html#hingekit.datasets.make_water_heater)
from hingekit.processes import [WaterHeater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.WaterHeater.html#hingekit.processes.WaterHeater)

[N_Y](https://docs.python.org/3/builtins/functions.html#int), [N_U](https://docs.python.org/3/builtins/functions.html#int), [DELAY](https://docs.python.org/3/builtins/functions.html#int) = 2, 2, 3
[record](https://scikit-learn.org/stable/modules/generated/sklearn.utils.Bunch.html#sklearn.utils.Bunch) = [make_water_heater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_water_heater.html#hingekit.datasets.make_water_heater)(1000, random_state=0)
[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = narx_regressors([record.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [record.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), n_y=[N_Y](https://docs.python.org/3/builtins/functions.html#int), n_u=[N_U](https://docs.python.org/3/builtins/functions.html#int), delay=[DELAY](https://docs.python.org/3/builtins/functions.html#int))

[models](https://docs.python.org/3/builtins/stdtypes.html#dict) = {
    "Linear model": [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)(),
    "Hinge tree, 4 local models": [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(max_depth=1, random_state=0),
    "Hinge tree, shared dynamics": [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(
        max_depth=1,
        equality_constraints=[constraints.shared_coefficients](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.shared_coefficients.html#hingekit.constraints.shared_coefficients)([N_Y](https://docs.python.org/3/builtins/functions.html#int) + [N_U](https://docs.python.org/3/builtins/functions.html#int), range([N_Y](https://docs.python.org/3/builtins/functions.html#int))),
        random_state=0,
    ),
}

# Setpoint steps across the operating range; the controller knows the coming setpoints
# over its horizon.
[setpoint](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.repeat](https://numpy.org/doc/stable/reference/generated/numpy.repeat.html#numpy.repeat)([25.0, 34.0, 25.0, 16.0, 25.0, 34.0], [20, 100, 100, 100, 100, 100])
[heater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.WaterHeater.html#hingekit.processes.WaterHeater) = [WaterHeater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.WaterHeater.html#hingekit.processes.WaterHeater)()
[u_start](https://docs.python.org/3/builtins/functions.html#float) = [brentq](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.brentq.html#scipy.optimize.brentq)(lambda [u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray): float([heater.static_output](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.WaterHeater.html#hingekit.processes.WaterHeater.static_output)([u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))) - [setpoint](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0], 0.0, 1.0)

print("SSE: sum of squared tracking errors.  CE: sum of squared input moves.")
print("Overshoot above the 34 degree setpoint, undershoot below the 16 degree one.")
print(f"{'Model in the controller':30s} {'SSE':>7s} {'CE':>7s} {'over':>7s} {'under':>7s}")
[loops](https://docs.python.org/3/builtins/stdtypes.html#dict) = {}
for [name](https://docs.python.org/3/builtins/stdtypes.html#str), [model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) in [models](https://docs.python.org/3/builtins/stdtypes.html#dict).items():
    [model.fit](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.fit)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    [heater.reset](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.WaterHeater.html#hingekit.processes.WaterHeater.reset)([u_start](https://docs.python.org/3/builtins/functions.html#float))
    [controller](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.PredictiveController.html#hingekit.control.PredictiveController) = [PredictiveController](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.PredictiveController.html#hingekit.control.PredictiveController)(
        [model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree),
        n_y=[N_Y](https://docs.python.org/3/builtins/functions.html#int),
        n_u=[N_U](https://docs.python.org/3/builtins/functions.html#int),
        delay=[DELAY](https://docs.python.org/3/builtins/functions.html#int),
        horizon=9,
        control_horizon=2,
        move_penalty=20.0,
        error_filter=0.95,
    )
    [out](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = run_closed_loop([controller](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.PredictiveController.html#hingekit.control.PredictiveController), [heater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.WaterHeater.html#hingekit.processes.WaterHeater), [setpoint](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [u_start](https://docs.python.org/3/builtins/functions.html#float)=[u_start](https://docs.python.org/3/builtins/functions.html#float), preview=True)
    [loops](https://docs.python.org/3/builtins/stdtypes.html#dict)[[name](https://docs.python.org/3/builtins/stdtypes.html#str)] = ([out](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    print(
        f"{[name](https://docs.python.org/3/builtins/stdtypes.html#str):30s} {[np.sum](https://numpy.org/doc/stable/reference/generated/numpy.sum.html#numpy.sum)(([setpoint](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) - [out](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)) ** 2):7.0f} {[np.sum](https://numpy.org/doc/stable/reference/generated/numpy.sum.html#numpy.sum)([np.diff](https://numpy.org/doc/stable/reference/generated/numpy.diff.html#numpy.diff)([u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)) ** 2):7.2f}"
        f" {[out](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray).max() - 34.0:7.2f} {16.0 - [out](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray).min():7.2f}"
    )

if "--plot" in [sys.argv](https://docs.python.org/3/builtins/stdtypes.html#list):
    import matplotlib.pyplot as plt

    from hingekit import plotting

    with [plotting.style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html#hingekit.plotting.style)():
        [fig](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.html#matplotlib.figure.Figure) = [plotting.plot_closed_loop](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_closed_loop.html#hingekit.plotting.plot_closed_loop)(
            [setpoint](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray),
            {
                "controller with the linear model": [loops](https://docs.python.org/3/builtins/stdtypes.html#dict)["Linear model"],
                "controller with the hinge tree, 4 local models": [loops](https://docs.python.org/3/builtins/stdtypes.html#dict)[
                    "Hinge tree, 4 local models"
                ],
            },
            colors=[[plotting.COLORS](https://docs.python.org/3/builtins/stdtypes.html#tuple)[1], [plotting.COLORS](https://docs.python.org/3/builtins/stdtypes.html#tuple)[0]],
            y_label="outlet temperature, degrees C",
            u_label="heating signal",
        )
        [fig.savefig](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.savefig.html#matplotlib.figure.Figure.savefig)("control_closed_loop.png", dpi=150)
    print("\nSaved control_closed_loop.png")

```

**Total running time of the script:** (0 minutes 3.053 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
