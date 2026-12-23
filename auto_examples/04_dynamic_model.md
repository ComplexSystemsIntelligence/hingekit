> The electrical water heater is a Hammerstein-type process: a static nonlinearity of the heating signal followed by linear dynamics. NARX models of the outlet temperature,

Source: https://complexsystemsintelligence.github.io/hingekit/auto_examples/04_dynamic_model.html

# Identifying a nonlinear dynamic model: one-step prediction and free run

The electrical water heater is a Hammerstein-type process: a static nonlinearity of the heating signal followed by linear dynamics. NARX models of the outlet temperature,

y(k) = f(y(k-1), y(k-2), u(k-3), u(k-4)),

are identified from a simulated record and judged by the free run, in which the model is fed its own past outputs.

Run: python examples/04_dynamic_model.py [–plot]

In the book

[Chapter 10 of the book](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html), *Dynamic systems, local linear models and predictive control*, explains the method. Its worked example, [A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html#sphx-glr-auto-examples-book-ch10-dynamics-control-py), goes through the functions and their parameters step by step.

- ![04 dynamic model](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_04_dynamic_model_001.png)- ![04 dynamic model](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_04_dynamic_model_002.png)```
RMSE in degrees Celsius
Model                               train     test  free run
Linear model                       0.0503   0.0505     0.732
Hinge tree, 4 local models         0.0298   0.0309     0.341
Hinge tree, shared dynamics        0.0281   0.0291     0.278
Additive hinge model, 3 hinges     0.0190   0.0204     0.114

The hinge tree with shared dynamics, as text:
node 0 [N=996, RMSE=0.0447, rho=0.92]: y = min(h1, h2)
  h1 = +1.53*y(k-1) -0.564*y(k-2) +0.333*u(k-3) -0.195*u(k-4) +0.965
  h2 = +1.53*y(k-1) -0.564*y(k-2) +0.346*u(k-3) +0.426*u(k-4) +0.412
  if h1 <= h2:
    node 1 [N=298, RMSE=0.0193, rho=0.76]: y = min(h1, h2)
      h1 = +1.5*y(k-1) -0.535*y(k-2) +0.327*u(k-3) -0.197*u(k-4) +1.04
      h2 = +1.5*y(k-1) -0.535*y(k-2) +0.325*u(k-3) -0.0523*u(k-4) +0.913
  else:
    node 2 [N=698, RMSE=0.0311, rho=0.99]: y = max(h1, h2)
      h1 = +1.52*y(k-1) -0.548*y(k-2) +0.478*u(k-3) +0.538*u(k-4) +0.295
      h2 = +1.52*y(k-1) -0.548*y(k-2) -0.155*u(k-3) +0.368*u(k-4) +0.469

Steady-state gains along the operating range, degrees per unit of heating signal
  process                          from 0.0 to 41.5
  Linear model                     22.9
  Hinge tree, 4 local models       4.7, 30.5, 1.1
  Additive hinge model, 3 hinges   7.1, 36.3, 5.6

Saved dynamic_free_run.png and dynamic_gains.png

``````Python
from __future__ import annotations

import sys

import numpy as np
from sklearn.linear_model import [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)

from hingekit import (
    [AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor),
    [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree),
    constraints,
    free_run,
    narx_regressors,
    [rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse),
)
from hingekit.datasets import [make_water_heater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_water_heater.html#hingekit.datasets.make_water_heater)
from hingekit.processes import [WaterHeater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.WaterHeater.html#hingekit.processes.WaterHeater)

[N_Y](https://docs.python.org/3/builtins/functions.html#int), [N_U](https://docs.python.org/3/builtins/functions.html#int), [DELAY](https://docs.python.org/3/builtins/functions.html#int) = 2, 2, 3
[train](https://scikit-learn.org/stable/modules/generated/sklearn.utils.Bunch.html#sklearn.utils.Bunch) = [make_water_heater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_water_heater.html#hingekit.datasets.make_water_heater)(1000, random_state=0)
[test](https://scikit-learn.org/stable/modules/generated/sklearn.utils.Bunch.html#sklearn.utils.Bunch) = [make_water_heater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_water_heater.html#hingekit.datasets.make_water_heater)(1000, random_state=1)
[X_train](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_train](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = narx_regressors([train.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [train.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), n_y=[N_Y](https://docs.python.org/3/builtins/functions.html#int), n_u=[N_U](https://docs.python.org/3/builtins/functions.html#int), delay=[DELAY](https://docs.python.org/3/builtins/functions.html#int))
[X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = narx_regressors([test.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [test.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), n_y=[N_Y](https://docs.python.org/3/builtins/functions.html#int), n_u=[N_U](https://docs.python.org/3/builtins/functions.html#int), delay=[DELAY](https://docs.python.org/3/builtins/functions.html#int))
[lag](https://docs.python.org/3/builtins/functions.html#int) = len([test.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)) - len([y_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))

[models](https://docs.python.org/3/builtins/stdtypes.html#dict) = {
    "Linear model": [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)(),
    "Hinge tree, 4 local models": [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(max_depth=1, random_state=0),
    "Hinge tree, shared dynamics": [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(
        max_depth=1,
        equality_constraints=[constraints.shared_coefficients](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.shared_coefficients.html#hingekit.constraints.shared_coefficients)([N_Y](https://docs.python.org/3/builtins/functions.html#int) + [N_U](https://docs.python.org/3/builtins/functions.html#int), range([N_Y](https://docs.python.org/3/builtins/functions.html#int))),
        random_state=0,
    ),
    "Additive hinge model, 3 hinges": [AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor)(3, random_state=0),
}

print("RMSE in degrees Celsius")
print(f"{'Model':32s} {'train':>8s} {'test':>8s} {'free run':>9s}")
[runs](https://docs.python.org/3/builtins/stdtypes.html#dict) = {}
for [name](https://docs.python.org/3/builtins/stdtypes.html#str), [model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor) in [models](https://docs.python.org/3/builtins/stdtypes.html#dict).items():
    [model.fit](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor.fit)([X_train](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_train](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    [simulated](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = free_run(
        [model.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor.predict), [test.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:[lag](https://docs.python.org/3/builtins/functions.html#int)], [test.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), n_y=[N_Y](https://docs.python.org/3/builtins/functions.html#int), n_u=[N_U](https://docs.python.org/3/builtins/functions.html#int), delay=[DELAY](https://docs.python.org/3/builtins/functions.html#int), clip=(0.0, 60.0)
    )
    [runs](https://docs.python.org/3/builtins/stdtypes.html#dict)[[name](https://docs.python.org/3/builtins/stdtypes.html#str)] = [simulated](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)
    print(
        f"{[name](https://docs.python.org/3/builtins/stdtypes.html#str):32s} {[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([y_train](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [model.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor.predict)([X_train](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):8.4f}"
        f" {[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([y_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [model.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor.predict)([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):8.4f} {[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([test.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[lag](https://docs.python.org/3/builtins/functions.html#int):], [simulated](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[lag](https://docs.python.org/3/builtins/functions.html#int):]):9.3f}"
    )

print("\nThe hinge tree with shared dynamics, as text:")
print([models](https://docs.python.org/3/builtins/stdtypes.html#dict)["Hinge tree, shared dynamics"].describe(["y(k-1)", "y(k-2)", "u(k-3)", "u(k-4)"]))

# The steady-state gain that each model shows a controller along the operating range.
[heater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.WaterHeater.html#hingekit.processes.WaterHeater) = [WaterHeater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.WaterHeater.html#hingekit.processes.WaterHeater)()
[u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.linspace](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html#numpy.linspace)(0.0, 1.0, 401)
[y_steady](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([float([heater.static_output](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.WaterHeater.html#hingekit.processes.WaterHeater.static_output)(value)) for value in [u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)])
[steady](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.c_](https://numpy.org/doc/stable/reference/generated/numpy.c_.html#numpy.c_)[[y_steady](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_steady](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)]
[process_gain](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.gradient](https://numpy.org/doc/stable/reference/generated/numpy.gradient.html#numpy.gradient)([y_steady](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[shown](https://docs.python.org/3/builtins/stdtypes.html#list) = ["Linear model", "Hinge tree, 4 local models", "Additive hinge model, 3 hinges"]
[gains](https://docs.python.org/3/builtins/stdtypes.html#dict) = {}
print("\nSteady-state gains along the operating range, degrees per unit of heating signal")
print(f"  {'process':32s} from {[process_gain](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray).min():.1f} to {[process_gain](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray).max():.1f}")
for [name](https://docs.python.org/3/builtins/stdtypes.html#str) in [shown](https://docs.python.org/3/builtins/stdtypes.html#list):
    [model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor) = [models](https://docs.python.org/3/builtins/stdtypes.html#dict)[[name](https://docs.python.org/3/builtins/stdtypes.html#str)]
    if isinstance([model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)):
        [coef](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.tile](https://numpy.org/doc/stable/reference/generated/numpy.tile.html#numpy.tile)([model.coef_](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), (len([u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), 1))
    else:
        [coef](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [model.local_models](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor.local_models)([steady](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))[0]
    [gains](https://docs.python.org/3/builtins/stdtypes.html#dict)[[name](https://docs.python.org/3/builtins/stdtypes.html#str)] = [coef](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, [N_Y](https://docs.python.org/3/builtins/functions.html#int):].sum(axis=1) / (1.0 - [coef](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, :[N_Y](https://docs.python.org/3/builtins/functions.html#int)].sum(axis=1))
    [levels](https://docs.python.org/3/builtins/stdtypes.html#list) = list(dict.fromkeys([np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)([gains](https://docs.python.org/3/builtins/stdtypes.html#dict)[[name](https://docs.python.org/3/builtins/stdtypes.html#str)], 1)))  # in the order met along the range
    print(f"  {[name](https://docs.python.org/3/builtins/stdtypes.html#str):32s} {', '.join(f'{level:.1f}' for level in [levels](https://docs.python.org/3/builtins/stdtypes.html#list))}")

if "--plot" in [sys.argv](https://docs.python.org/3/builtins/stdtypes.html#list):
    import matplotlib.pyplot as plt

    from hingekit import plotting

    [blue](https://docs.python.org/3/builtins/stdtypes.html#str), [orange](https://docs.python.org/3/builtins/stdtypes.html#str), [aqua](https://docs.python.org/3/builtins/stdtypes.html#str) = [plotting.COLORS](https://docs.python.org/3/builtins/stdtypes.html#tuple)[:3]
    [colors](https://docs.python.org/3/builtins/stdtypes.html#list) = [[orange](https://docs.python.org/3/builtins/stdtypes.html#str), [blue](https://docs.python.org/3/builtins/stdtypes.html#str), [aqua](https://docs.python.org/3/builtins/stdtypes.html#str)]  # the tree is blue in every figure of the examples
    with [plotting.style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html#hingekit.plotting.style)():
        [fig](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.html#matplotlib.figure.Figure) = [plotting.plot_simulation](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_simulation.html#hingekit.plotting.plot_simulation)(
            [test.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray),
            {
                f"{[name](https://docs.python.org/3/builtins/stdtypes.html#str)} (free-run RMSE {[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([test.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[lag](https://docs.python.org/3/builtins/functions.html#int):], [runs](https://docs.python.org/3/builtins/stdtypes.html#dict)[[name](https://docs.python.org/3/builtins/stdtypes.html#str)][[lag](https://docs.python.org/3/builtins/functions.html#int):]):.2f})": [runs](https://docs.python.org/3/builtins/stdtypes.html#dict)[[name](https://docs.python.org/3/builtins/stdtypes.html#str)]
                for [name](https://docs.python.org/3/builtins/stdtypes.html#str) in [shown](https://docs.python.org/3/builtins/stdtypes.html#list)
            },
            [test.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray),
            window=slice(100, 520),
            [colors](https://docs.python.org/3/builtins/stdtypes.html#list)=[colors](https://docs.python.org/3/builtins/stdtypes.html#list),
            y_label="outlet temperature, degrees C",
            u_label="heating signal",
        )
        [fig.savefig](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.savefig.html#matplotlib.figure.Figure.savefig)("dynamic_free_run.png", dpi=150)

        [fig](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.html#matplotlib.figure.Figure), [ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes) = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(7.6, 4.1), layout="constrained")
        [ax.plot](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.plot.html#matplotlib.axes.Axes.plot)([u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [process_gain](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [color](https://docs.python.org/3/builtins/stdtypes.html#str)="black", linewidth=1.3, label="process")
        for [color](https://docs.python.org/3/builtins/stdtypes.html#str), [name](https://docs.python.org/3/builtins/stdtypes.html#str) in zip([colors](https://docs.python.org/3/builtins/stdtypes.html#list), [shown](https://docs.python.org/3/builtins/stdtypes.html#list), strict=True):
            [ax.plot](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.plot.html#matplotlib.axes.Axes.plot)([u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [gains](https://docs.python.org/3/builtins/stdtypes.html#dict)[[name](https://docs.python.org/3/builtins/stdtypes.html#str)], [color](https://docs.python.org/3/builtins/stdtypes.html#str)=[color](https://docs.python.org/3/builtins/stdtypes.html#str), linewidth=1.8, label=[name](https://docs.python.org/3/builtins/stdtypes.html#str))
        [ax.axhline](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.axhline.html#matplotlib.axes.Axes.axhline)(0.0, [color](https://docs.python.org/3/builtins/stdtypes.html#str)="#bdbdbd", linewidth=0.8)
        [ax.set_xlabel](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_xlabel.html#matplotlib.axes.Axes.set_xlabel)("heating signal at steady state")
        [ax.set_ylabel](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_ylabel.html#matplotlib.axes.Axes.set_ylabel)("steady-state gain, degrees C per unit of heating signal")
        [ax.grid](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.grid.html#matplotlib.axes.Axes.grid)(axis="y")
        [ax.legend](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.legend.html#matplotlib.axes.Axes.legend)(loc="lower center")
        [fig.savefig](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.savefig.html#matplotlib.figure.Figure.savefig)("dynamic_gains.png", dpi=150)
    print("\nSaved dynamic_free_run.png and dynamic_gains.png")

```**Total running time of the script:** (0 minutes 1.600 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
