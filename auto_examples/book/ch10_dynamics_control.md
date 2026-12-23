> The water heater of Chapter 10 of the book is taken through the whole chain: regressors, choice of the orders, one-step and free-run accuracy, local linear models, the static curve, a structured alternative, a refinement on the…

Source: https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html

# A process model from the record to the controller

The water heater of [Chapter 10 of the book](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html) is taken through the whole chain: regressors, choice of the orders, one-step and free-run accuracy, local linear models, the static curve, a structured alternative, a refinement on the free run, and finally a predictive controller with its tuning parameters.

In the book

This page is the worked example of [Chapter 10 of the book](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html), *Dynamic systems, local linear models and predictive control*, which gives the theory, the algorithms and the parameters behind it. The same code and output close the chapter in the [web edition](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html#worked-example) and in the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf). Every function used below links to its page in the API reference.

## The record and the regressors

`make_water_heater` returns an identification record: the heating signal `u` between zero and one, held for random intervals, and the outlet temperature `y`, sampled every two seconds. `narx_regressors` turns the two series into a regression problem; with two past outputs, two past inputs and a delay of three samples a row is $[y(k-1), y(k-2), u(k-3), u(k-4)]$ and the target is $y(k)$.

```Python
import numpy as np
from sklearn.linear_model import [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)

import hingekit as hk
from hingekit.datasets import [make_water_heater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_water_heater.html#hingekit.datasets.make_water_heater)
from hingekit.processes import [WaterHeater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.WaterHeater.html#hingekit.processes.WaterHeater)

[train](https://scikit-learn.org/stable/modules/generated/sklearn.utils.Bunch.html#sklearn.utils.Bunch), [valid](https://scikit-learn.org/stable/modules/generated/sklearn.utils.Bunch.html#sklearn.utils.Bunch), [test](https://scikit-learn.org/stable/modules/generated/sklearn.utils.Bunch.html#sklearn.utils.Bunch) = (
    [make_water_heater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_water_heater.html#hingekit.datasets.make_water_heater)(1000, random_state=s) for s in (0, 2, 1)
)
[Xr](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [target](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = hk.narx_regressors([train.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [train.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), n_y=2, n_u=2, delay=3)
[np.set_printoptions](https://numpy.org/doc/stable/reference/generated/numpy.set_printoptions.html#numpy.set_printoptions)(precision=3, suppress=True)
print("record:", [train.y.shape](https://docs.python.org/3/builtins/stdtypes.html#tuple), " regressors:", [Xr.shape](https://docs.python.org/3/builtins/stdtypes.html#tuple))
print("first row:", [Xr](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0], " target:", round([target](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0], 3))

```

```
record: (1000,)  regressors: (996, 4)
first row: [35.252 35.252  1.     1.   ]  target: 35.252

```

## Choosing the orders

`select_orders` fits every combination of the candidate orders and delays on the training record and ranks them by the free-run error on a validation record. The table shows the four best and the two worst of the sixteen candidates. Second-order models with a delay of three or four samples lead. The process responds to its input after three samples, and models with a shorter delay are at the bottom of the list: their free run is unstable, because they have to explain a response from inputs that have not yet acted. The rest of the example uses two past outputs, two past inputs and the delay of three that the physics of the process gives.

```Python
[table](https://docs.python.org/3/builtins/stdtypes.html#list) = hk.select_orders(
    lambda: [hk.HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(
        1, method="newton", random_state=0
    ),
    [train.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray),
    [train.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray),
    [valid.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray),
    [valid.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray),
    n_y=(1, 2),
    n_u=(1, 2),
    delay=(1, 2, 3, 4),
)
print("rank  n_y  n_u  delay  free-run RMSE on the validation record")
for [rank](https://docs.python.org/3/builtins/functions.html#int) in (0, 1, 2, 3, len([table](https://docs.python.org/3/builtins/stdtypes.html#list)) - 2, len([table](https://docs.python.org/3/builtins/stdtypes.html#list)) - 1):
    [row](https://docs.python.org/3/builtins/stdtypes.html#dict) = [table](https://docs.python.org/3/builtins/stdtypes.html#list)[[rank](https://docs.python.org/3/builtins/functions.html#int)]
    [error](https://docs.python.org/3/builtins/functions.html#float) = [row](https://docs.python.org/3/builtins/stdtypes.html#dict)["free_run_rmse"]
    [shown](https://docs.python.org/3/builtins/stdtypes.html#str) = f"{[error](https://docs.python.org/3/builtins/functions.html#float):13.3f}" if [error](https://docs.python.org/3/builtins/functions.html#float) < 1e3 else "     unstable"
    print(
        f"{[rank](https://docs.python.org/3/builtins/functions.html#int) + 1:4d}  {[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['n_y']:3d}  {[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['n_u']:3d}  {[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['delay']:5d}  {[shown](https://docs.python.org/3/builtins/stdtypes.html#str)}"
    )

```

```
rank  n_y  n_u  delay  free-run RMSE on the validation record
   1    2    2      4          0.389
   2    2    2      3          0.684
   3    2    1      3          0.826
   4    1    2      3          0.837
  15    2    2      1       unstable
  16    2    2      2       unstable

```

## Four models, two ways of judging them

`NARXModel` wraps any regressor. The table repeats the comparison of the chapter and adds the number of parameters. One step ahead all models look alike; in free run the hinge models are several times better than the linear one.

Free run of the linear model and of the sum of three hinges on the test record; the lower panel is the heating signal.

```Python
from hingekit import constraints, plotting

[estimators](https://docs.python.org/3/builtins/stdtypes.html#dict) = {
    "linear ARX": [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)(),
    "hinge tree, 1 hinge": [hk.HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(1, random_state=0),
    "tree, shared dynamics": [hk.HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(
        1,
        equality_constraints=[constraints.shared_coefficients](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.shared_coefficients.html#hingekit.constraints.shared_coefficients)(4, [0, 1]),
        random_state=0,
    ),
    "sum of 3 hinges": [hk.AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor)(3, random_state=0),
}
[models](https://docs.python.org/3/builtins/stdtypes.html#dict), [runs](https://docs.python.org/3/builtins/stdtypes.html#dict) = {}, {}
print("model                  one-step RMSE  free-run RMSE")
for [label](https://docs.python.org/3/builtins/stdtypes.html#str), [estimator](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor) in [estimators](https://docs.python.org/3/builtins/stdtypes.html#dict).items():
    [model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [hk.NARXModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel)(
        [estimator](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), n_y=2, n_u=2, delay=3, sample_time=2.0
    ).fit([train.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [train.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    [models](https://docs.python.org/3/builtins/stdtypes.html#dict)[[label](https://docs.python.org/3/builtins/stdtypes.html#str)] = [model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)
    [runs](https://docs.python.org/3/builtins/stdtypes.html#dict)[[label](https://docs.python.org/3/builtins/stdtypes.html#str)] = [model.simulate](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)([test.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [test.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), clip=(0, 60))
    [one_step](https://docs.python.org/3/builtins/functions.html#float) = [hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)(
        [test.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[model.lag](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) :], [model.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([test.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [test.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    )
    print(
        f"{[label](https://docs.python.org/3/builtins/stdtypes.html#str):21s}  {[one_step](https://docs.python.org/3/builtins/functions.html#float):13.3f}  {[model.free_run_rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)([test.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [test.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), clip=(0, 60)):13.3f}"
    )
with [plotting.style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html#hingekit.plotting.style)():
    [plotting.plot_simulation](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_simulation.html#hingekit.plotting.plot_simulation)(
        [test.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray),
        {k: [runs](https://docs.python.org/3/builtins/stdtypes.html#dict)[k] for k in ("linear ARX", "sum of 3 hinges")},
        [test.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray),
        window=slice(100, 500),
        y_label="outlet temperature, °C",
        u_label="heating signal",
    )

```

![ch10 dynamics control](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_ch10_dynamics_control_001.png)

```
model                  one-step RMSE  free-run RMSE
linear ARX                     0.050          0.732
hinge tree, 1 hinge            0.031          0.341
tree, shared dynamics          0.029          0.278
sum of 3 hinges                0.020          0.114

```

## Local linear models along the operating range

At an operating point the hinge model is a linear difference equation, and `local_arx` returns its coefficients with the gain, the poles and the time constants. The table evaluates the sum of three hinges at five steady states. The model has a low gain at both ends of the range and a high one in the middle; with three hinges it has three levels, a coarse picture of the true gain, which rises to a peak at the centre. The dominant time constant is the same everywhere: the nonlinearity of the heater is in its gain, as expected for a process whose heating power is a nonlinear function of the signal.

```Python
[heater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.WaterHeater.html#hingekit.processes.WaterHeater) = [WaterHeater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.WaterHeater.html#hingekit.processes.WaterHeater)()
[model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [models](https://docs.python.org/3/builtins/stdtypes.html#dict)["sum of 3 hinges"]
print(
    "  u    steady y   gain   true gain   poles           time constant, s"
)
for [u0](https://docs.python.org/3/builtins/functions.html#float) in (0.1, 0.3, 0.5, 0.7, 0.9):
    [y0](https://docs.python.org/3/builtins/functions.html#float) = float([heater.static_output](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.WaterHeater.html#hingekit.processes.WaterHeater.static_output)([u0](https://docs.python.org/3/builtins/functions.html#float)))
    [local](https://docs.python.org/3/builtins/stdtypes.html#dict) = [model.local_arx](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)([[y0](https://docs.python.org/3/builtins/functions.html#float), [y0](https://docs.python.org/3/builtins/functions.html#float)], [[u0](https://docs.python.org/3/builtins/functions.html#float), [u0](https://docs.python.org/3/builtins/functions.html#float)])
    [true_gain](https://docs.python.org/3/builtins/functions.html#float) = float(
        [np.gradient](https://numpy.org/doc/stable/reference/generated/numpy.gradient.html#numpy.gradient)(
            [heater.static_output](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.WaterHeater.html#hingekit.processes.WaterHeater.static_output)([np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([[u0](https://docs.python.org/3/builtins/functions.html#float) - 0.01, [u0](https://docs.python.org/3/builtins/functions.html#float), [u0](https://docs.python.org/3/builtins/functions.html#float) + 0.01])),
            0.01,
        )[1]
    )
    print(
        f"{[u0](https://docs.python.org/3/builtins/functions.html#float):4.1f}  {[y0](https://docs.python.org/3/builtins/functions.html#float):8.1f}  {[local](https://docs.python.org/3/builtins/stdtypes.html#dict)['gain']:6.1f}  {[true_gain](https://docs.python.org/3/builtins/functions.html#float):9.1f}   "
        f"{[np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)([np.abs](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)([local](https://docs.python.org/3/builtins/stdtypes.html#dict)['poles']), 2)!s:14s}  {[local](https://docs.python.org/3/builtins/stdtypes.html#dict)['time_constants'][0]:6.1f}"
    )

```

```
 u    steady y   gain   true gain   poles           time constant, s
0.1      14.6     7.1        4.0   [0.92 0.51]       24.9
0.3      17.6    36.3       27.1   [0.92 0.55]       24.6
0.5      24.9    36.3       41.5   [0.92 0.55]       24.6
0.7      32.2    36.3       27.1   [0.92 0.55]       24.6
0.9      35.1     5.6        4.0   [0.92 0.58]       24.0

```

## A structured alternative and a refinement

The heater is a Hammerstein process, and `HammersteinModel` has exactly that structure: one static curve and one linear model. `fit_simulation` takes the opposite route and improves a general model by fitting its planes to the free run. Both bring a small model close to the accuracy of a larger one.

```Python
[ham](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.HammersteinModel.html#hingekit.structured.HammersteinModel) = [hk.HammersteinModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.HammersteinModel.html#hingekit.structured.HammersteinModel)(
    4, n_y=2, n_u=2, delay=3, sample_time=2.0
).fit([train.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [train.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[props](https://docs.python.org/3/builtins/stdtypes.html#dict) = [ham.linear_properties](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.HammersteinModel.html#hingekit.structured.HammersteinModel.linear_properties)()
print(
    f"Hammerstein model: free-run RMSE {[ham](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.HammersteinModel.html#hingekit.structured.HammersteinModel).free_run_rmse([test.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [test.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)):.3f}, time constants "
    f"{[np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)([props](https://docs.python.org/3/builtins/stdtypes.html#dict)['time_constants'], 1)} s, knots of the curve at u = {[np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)([ham.knots_](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), 2)}"
)
[small](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel) = [hk.NARXModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel)(
    [hk.AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor)(2, random_state=0), n_y=2, n_u=2, delay=3
)
[small.fit](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel.fit)([train.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [train.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[before](https://docs.python.org/3/builtins/functions.html#float) = [small.free_run_rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel.free_run_rmse)([test.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [test.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), clip=(0, 60))
hk.fit_simulation([small](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel), [train.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [train.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print(
    f"sum of 2 hinges: free-run RMSE {[before](https://docs.python.org/3/builtins/functions.html#float):.3f} -> "
    f"{[small.free_run_rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel.free_run_rmse)([test.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [test.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), clip=(0, 60)):.3f} after fitting to the free run"
)

```

```
Hammerstein model: free-run RMSE 0.124, time constants [24.   3.7] s, knots of the curve at u = [0.16 0.31 0.75 1.  ]
sum of 2 hinges: free-run RMSE 0.254 -> 0.133 after fitting to the free run

```

## The controller and its tuning

`PredictiveController` takes the model and four tuning parameters: the prediction horizon, the control horizon, the penalty on the input moves and the constant of the filter that corrects the model with the measured error. The setpoint is moved in steps across the operating range. The table varies one parameter at a time around a base setting, for the linear model and for the hinge tree with shared dynamics, and reports the sum of squared errors, the sum of squared input moves and the largest overshoot.

A larger move penalty calms the input. A short prediction horizon makes the controller short-sighted: it moves the input more and tracks worse. In every setting the controller with the hinge model overshoots less than the one with the linear model, because its internal model has a gain that is closer to that of the process at the ends of the range. The squared error does not show this: it is dominated by the delay after each setpoint step, and with a small move penalty the hinge-based controller even pays for its livelier input with a larger error.

Closed-loop responses with the base setting: linear internal model against the hinge tree with shared dynamics.

```Python
from scipy.optimize import [brentq](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.brentq.html#scipy.optimize.brentq)

[setpoint](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.repeat](https://numpy.org/doc/stable/reference/generated/numpy.repeat.html#numpy.repeat)(
    [25.0, 34.0, 25.0, 16.0, 25.0, 34.0], [20, 100, 100, 100, 100, 100]
)
[u_start](https://docs.python.org/3/builtins/functions.html#float) = [brentq](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.brentq.html#scipy.optimize.brentq)(
    lambda [u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray): float([heater.static_output](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.WaterHeater.html#hingekit.processes.WaterHeater.static_output)([u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))) - [setpoint](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0], 0.0, 1.0
)
[Xr](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [target](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = hk.narx_regressors([train.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [train.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), n_y=2, n_u=2, delay=3)
[internal](https://docs.python.org/3/builtins/stdtypes.html#dict) = {
    "linear": [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)().fit([Xr](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [target](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)),
    "hinge": [hk.HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(
        1,
        equality_constraints=[constraints.shared_coefficients](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.shared_coefficients.html#hingekit.constraints.shared_coefficients)(4, [0, 1]),
        random_state=0,
    ).fit([Xr](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [target](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)),
}

def closed_loop([model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), **[tuning](https://docs.python.org/3/builtins/stdtypes.html#dict)):
    settings = {
        "horizon": 9,
        "control_horizon": 2,
        "move_penalty": 20.0,
        "error_filter": 0.95,
    }
    settings.update([tuning](https://docs.python.org/3/builtins/stdtypes.html#dict))
    controller = [hk.PredictiveController](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.PredictiveController.html#hingekit.control.PredictiveController)(
        [model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), n_y=2, n_u=2, delay=3, **settings
    )
    [heater.reset](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.WaterHeater.html#hingekit.processes.WaterHeater.reset)([u_start](https://docs.python.org/3/builtins/functions.html#float))
    return hk.run_closed_loop(
        controller, [heater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.WaterHeater.html#hingekit.processes.WaterHeater), [setpoint](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [u_start](https://docs.python.org/3/builtins/functions.html#float)=[u_start](https://docs.python.org/3/builtins/functions.html#float), preview=True
    )

[loops](https://docs.python.org/3/builtins/stdtypes.html#dict) = {}
print(
    "setting             model    squared error  squared moves  overshoot, °C"
)
for [label](https://docs.python.org/3/builtins/stdtypes.html#str), [tuning](https://docs.python.org/3/builtins/stdtypes.html#dict) in (
    ("base", {}),
    ("move_penalty=5", {"move_penalty": 5.0}),
    ("move_penalty=80", {"move_penalty": 80.0}),
    ("horizon=5", {"horizon": 5}),
    ("control_horizon=1", {"control_horizon": 1}),
):
    for [name](https://docs.python.org/3/builtins/stdtypes.html#str), [model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) in [internal](https://docs.python.org/3/builtins/stdtypes.html#dict).items():
        [out](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = closed_loop([model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), **[tuning](https://docs.python.org/3/builtins/stdtypes.html#dict))
        if [label](https://docs.python.org/3/builtins/stdtypes.html#str) == "base":
            [loops](https://docs.python.org/3/builtins/stdtypes.html#dict)[[name](https://docs.python.org/3/builtins/stdtypes.html#str)] = ([out](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
        print(
            f"{[label](https://docs.python.org/3/builtins/stdtypes.html#str):18s}  {[name](https://docs.python.org/3/builtins/stdtypes.html#str):7s}  {[np.sum](https://numpy.org/doc/stable/reference/generated/numpy.sum.html#numpy.sum)(([setpoint](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) - [out](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)) ** 2):13.0f}"
            f"  {[np.sum](https://numpy.org/doc/stable/reference/generated/numpy.sum.html#numpy.sum)([np.diff](https://numpy.org/doc/stable/reference/generated/numpy.diff.html#numpy.diff)([u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)) ** 2):13.2f}  {[out](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray).max() - 34.0:13.2f}"
        )
with [plotting.style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html#hingekit.plotting.style)():
    [plotting.plot_closed_loop](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_closed_loop.html#hingekit.plotting.plot_closed_loop)(
        [setpoint](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray),
        {
            "linear internal model": [loops](https://docs.python.org/3/builtins/stdtypes.html#dict)["linear"],
            "hinge tree": [loops](https://docs.python.org/3/builtins/stdtypes.html#dict)["hinge"],
        },
        colors=[[plotting.COLORS](https://docs.python.org/3/builtins/stdtypes.html#tuple)[1], [plotting.COLORS](https://docs.python.org/3/builtins/stdtypes.html#tuple)[0]],
        y_label="outlet temperature, °C",
        u_label="heating signal",
    )

```

![ch10 dynamics control](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_ch10_dynamics_control_002.png)

```
setting             model    squared error  squared moves  overshoot, °C
base                linear             700           0.83           0.71
base                hinge              702           0.85           0.13
move_penalty=5      linear             711           1.43           0.66
move_penalty=5      hinge              815           4.23           0.14
move_penalty=80     linear             708           0.68           0.74
move_penalty=80     hinge              675           0.58           0.35
horizon=5           linear            1238           3.10           0.65
horizon=5           hinge             1563           2.83           0.46
control_horizon=1   linear             701           1.20           0.73
control_horizon=1   hinge              656           1.07           0.11

```

**Total running time of the script:** (0 minutes 12.030 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
