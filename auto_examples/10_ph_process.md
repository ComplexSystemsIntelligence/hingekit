> Chapter 10 of the book, Dynamic systems, local linear models and predictive control, explains the method.

Source: https://complexsystemsintelligence.github.io/hingekit/auto_examples/10_ph_process.html

# A process whose gain changes by orders of magnitude: the pH of a stirred tank

In the book

[Chapter 10 of the book](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html), *Dynamic systems, local linear models and predictive control*, explains the method. Its worked example, [A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html#sphx-glr-auto-examples-book-ch10-dynamics-control-py), goes through the functions and their parameters step by step.

```
pH process: first-order NARX models y(k) = f(y(k-1), u(k-1)), RMSE in pH
  model                             one step   free run
  linear model                      0.2247     0.788
  hinge tree, depth 2               0.1460     0.464
  hinge tree with prior knowledge   0.1684     0.281
  sum of 6 hinges                   0.1373     0.506
  adaptive hinge model              0.1855     1.120

Steady-state pH at six flow rates of NaOH (l/min)
  flow      process   hinge tree, de   hinge tree wit   sum of 6 hinge   adaptive hinge
    507      6.40              6.45             6.46             6.45             6.43
    512      6.66              6.69             6.67             6.69             6.76
    516      7.09              6.92             6.99             6.88             7.11
    518      7.86              7.47             7.48             7.91             9.55
    521     10.33              9.13            10.19             9.72             9.66
    524     10.67             10.57            10.55             9.90            10.80

Local linear models at three operating points: without and with prior knowledge
  pH      flow    gain of the process   sum of 6 hinges        constrained tree
                  (pH per l/min)        gain      stable       gain      stable
   6.45     508        0.043            0.048   True        0.041   True
   7.32     517        0.310           40.556   True        0.876   True
  10.58     523        0.094           -0.083   False       0.119   True

```

```Python
import numpy as np
from sklearn.linear_model import [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)

from hingekit import (
    [AdaptiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html#hingekit.adaptive.AdaptiveHingeRegressor),
    [AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor),
    [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree),
    [NARXModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel),
    constraints,
)
from hingekit.datasets import [make_ph_process](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_ph_process.html#hingekit.datasets.make_ph_process)
from hingekit.processes import [PHProcess](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.PHProcess.html#hingekit.processes.PHProcess)

[train](https://scikit-learn.org/stable/modules/generated/sklearn.utils.Bunch.html#sklearn.utils.Bunch), [test](https://scikit-learn.org/stable/modules/generated/sklearn.utils.Bunch.html#sklearn.utils.Bunch) = [make_ph_process](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_ph_process.html#hingekit.datasets.make_ph_process)(2000, random_state=0), [make_ph_process](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_ph_process.html#hingekit.datasets.make_ph_process)(1500, random_state=1)
[process](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.PHProcess.html#hingekit.processes.PHProcess) = [PHProcess](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.PHProcess.html#hingekit.processes.PHProcess)()
[flows](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([507.0, 512.0, 516.0, 518.0, 521.0, 524.0])

print("pH process: first-order NARX models y(k) = f(y(k-1), u(k-1)), RMSE in pH")
print("  model                             one step   free run")
# What is known: more NaOH cannot lower the pH, and the tank is a stable first-order lag.
[known](https://docs.python.org/3/builtins/stdtypes.html#tuple) = [constraints.combine](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.combine.html#hingekit.constraints.combine)(
    [constraints.monotone](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.monotone.html#hingekit.constraints.monotone)(2, 1), [constraints.coefficient_bounds](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.coefficient_bounds.html#hingekit.constraints.coefficient_bounds)(2, 0, lower=0.0, upper=0.97)
)
[models](https://docs.python.org/3/builtins/stdtypes.html#dict) = {
    "linear model": [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)(),
    "hinge tree, depth 2": [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(2, random_state=0),
    "hinge tree with prior knowledge": [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(2, constraints=[known](https://docs.python.org/3/builtins/stdtypes.html#tuple), random_state=0),
    "sum of 6 hinges": [AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor)(6, n_restarts=3, init="tree", random_state=0),
    "adaptive hinge model": [AdaptiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html#hingekit.adaptive.AdaptiveHingeRegressor)(max_terms=15),
}
[fitted](https://docs.python.org/3/builtins/stdtypes.html#dict) = {}
for [name](https://docs.python.org/3/builtins/stdtypes.html#str), [estimator](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html#hingekit.adaptive.AdaptiveHingeRegressor) in [models](https://docs.python.org/3/builtins/stdtypes.html#dict).items():
    [model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel) = [NARXModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel)([estimator](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html#hingekit.adaptive.AdaptiveHingeRegressor), n_y=1, n_u=1, delay=1, sample_time=[train.sample_time](https://docs.python.org/3/builtins/functions.html#float))
    [model.fit](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel.fit)([train.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [train.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    [one_step](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64) = [np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)([np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)(([test.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[1:] - [model.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel.predict)([test.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [test.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))) ** 2))
    print(
        f"  {[name](https://docs.python.org/3/builtins/stdtypes.html#str):32s}  {[one_step](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64):.4f}     {[model.free_run_rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel.free_run_rmse)([test.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [test.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), clip=(2, 13)):.3f}"
    )
    [fitted](https://docs.python.org/3/builtins/stdtypes.html#dict)[[name](https://docs.python.org/3/builtins/stdtypes.html#str)] = [model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel)

print("\nSteady-state pH at six flow rates of NaOH (l/min)")
print("  flow      process   " + "   ".join(f"{[name](https://docs.python.org/3/builtins/stdtypes.html#str)[:14]:14s}" for [name](https://docs.python.org/3/builtins/stdtypes.html#str) in list([fitted](https://docs.python.org/3/builtins/stdtypes.html#dict))[1:]))
[curves](https://docs.python.org/3/builtins/stdtypes.html#dict) = {
    [name](https://docs.python.org/3/builtins/stdtypes.html#str): m.static_curve([flows](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), y_start=float([process.static_output](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.PHProcess.html#hingekit.processes.PHProcess.static_output)([flows](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0])))
    for [name](https://docs.python.org/3/builtins/stdtypes.html#str), m in list([fitted](https://docs.python.org/3/builtins/stdtypes.html#dict).items())[1:]
}
for [i](https://docs.python.org/3/builtins/functions.html#int), [flow](https://docs.python.org/3/builtins/functions.html#float) in enumerate([flows](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)):
    [row](https://docs.python.org/3/builtins/stdtypes.html#str) = "   ".join(f"{[curves](https://docs.python.org/3/builtins/stdtypes.html#dict)[[name](https://docs.python.org/3/builtins/stdtypes.html#str)]['y'][[i](https://docs.python.org/3/builtins/functions.html#int)]:14.2f}" for [name](https://docs.python.org/3/builtins/stdtypes.html#str) in [curves](https://docs.python.org/3/builtins/stdtypes.html#dict))
    print(f"  {[flow](https://docs.python.org/3/builtins/functions.html#float):5.0f}    {float([process.static_output](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.PHProcess.html#hingekit.processes.PHProcess.static_output)([flow](https://docs.python.org/3/builtins/functions.html#float))):6.2f}    {[row](https://docs.python.org/3/builtins/stdtypes.html#str)}")

print("\nLocal linear models at three operating points: without and with prior knowledge")
print("  pH      flow    gain of the process   sum of 6 hinges        constrained tree")
print("                  (pH per l/min)        gain      stable       gain      stable")
for [flow](https://docs.python.org/3/builtins/functions.html#float) in (508.0, 517.0, 523.0):
    [ph](https://docs.python.org/3/builtins/functions.html#float) = float([process.static_output](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.PHProcess.html#hingekit.processes.PHProcess.static_output)([flow](https://docs.python.org/3/builtins/functions.html#float)))
    [true_gain](https://docs.python.org/3/builtins/functions.html#float) = float([process.static_output](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.PHProcess.html#hingekit.processes.PHProcess.static_output)([flow](https://docs.python.org/3/builtins/functions.html#float) + 0.05) - [process.static_output](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.PHProcess.html#hingekit.processes.PHProcess.static_output)([flow](https://docs.python.org/3/builtins/functions.html#float) - 0.05)) / 0.1
    [free](https://docs.python.org/3/builtins/stdtypes.html#dict) = [fitted](https://docs.python.org/3/builtins/stdtypes.html#dict)["sum of 6 hinges"].local_arx([[ph](https://docs.python.org/3/builtins/functions.html#float)], [[flow](https://docs.python.org/3/builtins/functions.html#float)])
    [bound](https://docs.python.org/3/builtins/stdtypes.html#dict) = [fitted](https://docs.python.org/3/builtins/stdtypes.html#dict)["hinge tree with prior knowledge"].local_arx([[ph](https://docs.python.org/3/builtins/functions.html#float)], [[flow](https://docs.python.org/3/builtins/functions.html#float)])
    print(
        f"  {[ph](https://docs.python.org/3/builtins/functions.html#float):5.2f}   {[flow](https://docs.python.org/3/builtins/functions.html#float):5.0f}   {[true_gain](https://docs.python.org/3/builtins/functions.html#float):10.3f}         {[free](https://docs.python.org/3/builtins/stdtypes.html#dict)['gain']:8.3f}   {[free](https://docs.python.org/3/builtins/stdtypes.html#dict)['stable']!s:6s}   "
        f"{[bound](https://docs.python.org/3/builtins/stdtypes.html#dict)['gain']:8.3f}   {[bound](https://docs.python.org/3/builtins/stdtypes.html#dict)['stable']}"
    )

```

**Total running time of the script:** (0 minutes 3.470 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
