> Run: python examples/13_structured_dynamics.py [–plot] Chapter 10 of the book, Dynamic systems, local linear models and predictive control, explains the method.

Source: https://complexsystemsintelligence.github.io/hingekit/auto_examples/13_structured_dynamics.html

# Dynamic models with a structure: Hammerstein, Wiener, and fitting to the free run

Run: python examples/13_structured_dynamics.py [–plot]

In the book

[Chapter 10 of the book](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html), *Dynamic systems, local linear models and predictive control*, explains the method. Its worked example, [A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html#sphx-glr-auto-examples-book-ch10-dynamics-control-py), goes through the functions and their parameters step by step.

![13 structured dynamics](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_13_structured_dynamics_001.png)

```
Hammerstein system, free-run RMSE on test data:
  linear ARX           0.602
  NARX, sum of 4 hinges 0.028
  Hammerstein model    0.023
  pole of the linear part: 0.901 (true 0.9); knots: [-1.21 -0.41  0.4   1.15]
  steady state at u = [-2. -1.  0.  1.  2.]: [3.91 1.   0.06 0.97 3.9 ] (true [4. 1. 0. 1. 4.])

Wiener system, free-run RMSE on test data:
  linear ARX    0.145
  Wiener model  0.017
  pole of the linear part: 0.799 (true 0.8)

Water heater, free-run RMSE on test data before and after fitting to the free run:
  hinge tree, one hinge  0.341 -> 0.268
  sum of 2 hinges        0.254 -> 0.133

```

```Python
from __future__ import annotations

import sys

import numpy as np
from sklearn.linear_model import [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)

import hingekit as hk
from hingekit.datasets import [make_hammerstein](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_hammerstein.html#hingekit.datasets.make_hammerstein), [make_water_heater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_water_heater.html#hingekit.datasets.make_water_heater)

# 1. Hammerstein: y(k+1) = 0.9 y(k) + 0.1 u(k)^2.
[train](https://scikit-learn.org/stable/modules/generated/sklearn.utils.Bunch.html#sklearn.utils.Bunch), [test](https://scikit-learn.org/stable/modules/generated/sklearn.utils.Bunch.html#sklearn.utils.Bunch) = [make_hammerstein](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_hammerstein.html#hingekit.datasets.make_hammerstein)(800, random_state=0), [make_hammerstein](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_hammerstein.html#hingekit.datasets.make_hammerstein)(800, random_state=1)
[ham](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.HammersteinModel.html#hingekit.structured.HammersteinModel) = [hk.HammersteinModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.HammersteinModel.html#hingekit.structured.HammersteinModel)(n_knots=4).fit([train.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [train.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[linear](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel) = [hk.NARXModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel)([LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)()).fit([train.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [train.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[narx](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel) = [hk.NARXModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel)([hk.AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor)(4, random_state=0)).fit([train.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [train.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print("Hammerstein system, free-run RMSE on test data:")
print(f"  linear ARX           {[linear.free_run_rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel.free_run_rmse)([test.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [test.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)):.3f}")
print(f"  NARX, sum of 4 hinges {[narx.free_run_rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel.free_run_rmse)([test.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [test.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)):.3f}")
print(f"  Hammerstein model    {[ham](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.HammersteinModel.html#hingekit.structured.HammersteinModel).free_run_rmse([test.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [test.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)):.3f}")
print(f"  pole of the linear part: {[ham.a_](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0]:.3f} (true 0.9); knots: {[np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)([ham.knots_](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), 2)}")
[grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.linspace](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html#numpy.linspace)(-2, 2, 5)
print(f"  steady state at u = {[grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)}: {[np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)([ham.static_curve](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.HammersteinModel.html#hingekit.structured.HammersteinModel.static_curve)([grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), 2)} (true {[grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)**2})")

# 2. Wiener: a first-order lag followed by a saturation.
def wiener_record(seed: int) -> tuple[[np.ndarray](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [np.ndarray](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)]:
    rng = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(seed)
    [u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.repeat](https://numpy.org/doc/stable/reference/generated/numpy.repeat.html#numpy.repeat)(rng.uniform(-2, 2, 160), 5)
    x = [np.zeros](https://numpy.org/doc/stable/reference/generated/numpy.zeros.html#numpy.zeros)(800)
    for k in range(799):
        x[k + 1] = 0.8 * x[k] + 0.2 * [u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[k]
    return [u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [np.tanh](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)(1.5 * x) + 0.01 * rng.normal(size=800)

([u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), ([u_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)) = wiener_record(0), wiener_record(1)
[wiener](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.WienerModel.html#hingekit.structured.WienerModel) = [hk.WienerModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.WienerModel.html#hingekit.structured.WienerModel)(n_knots=4).fit([y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[linear](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel) = [hk.NARXModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel)([LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)()).fit([y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print("\nWiener system, free-run RMSE on test data:")
print(f"  linear ARX    {[linear.free_run_rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel.free_run_rmse)([y_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [u_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)):.3f}")
print(f"  Wiener model  {[wiener](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.WienerModel.html#hingekit.structured.WienerModel).free_run_rmse([y_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [u_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)):.3f}")
print(f"  pole of the linear part: {[wiener.a_](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0]:.3f} (true 0.8)")

# 3. A NARX hinge model re-estimated on the free-run error.
[heat](https://scikit-learn.org/stable/modules/generated/sklearn.utils.Bunch.html#sklearn.utils.Bunch), [heat_test](https://scikit-learn.org/stable/modules/generated/sklearn.utils.Bunch.html#sklearn.utils.Bunch) = [make_water_heater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_water_heater.html#hingekit.datasets.make_water_heater)(1000, random_state=0), [make_water_heater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_water_heater.html#hingekit.datasets.make_water_heater)(1000, random_state=1)
print("\nWater heater, free-run RMSE on test data before and after fitting to the free run:")
for [name](https://docs.python.org/3/builtins/stdtypes.html#str), [estimator](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor) in (
    ("hinge tree, one hinge", [hk.HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(1, random_state=0)),
    ("sum of 2 hinges", [hk.AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor)(2, random_state=0)),
):
    [model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel) = [hk.NARXModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel)([estimator](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), n_y=2, n_u=2, delay=3).fit([heat.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [heat.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    [before](https://docs.python.org/3/builtins/functions.html#float) = [model.free_run_rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel.free_run_rmse)([heat_test.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [heat_test.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), clip=(0, 60))
    hk.fit_simulation([model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel), [heat.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [heat.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    [after](https://docs.python.org/3/builtins/functions.html#float) = [model.free_run_rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel.free_run_rmse)([heat_test.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [heat_test.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), clip=(0, 60))
    print(f"  {[name](https://docs.python.org/3/builtins/stdtypes.html#str):22s} {[before](https://docs.python.org/3/builtins/functions.html#float):.3f} -> {[after](https://docs.python.org/3/builtins/functions.html#float):.3f}")

if "--plot" in [sys.argv](https://docs.python.org/3/builtins/stdtypes.html#list):
    from hingekit import plotting

    [fine](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.linspace](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html#numpy.linspace)(-2, 2, 200)
    with [plotting.style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html#hingekit.plotting.style)():
        [ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes) = [plotting.plot_static_curve](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_static_curve.html#hingekit.plotting.plot_static_curve)(
            [fine](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), {"process": [fine](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)**2, "Hammerstein model": [ham.static_curve](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.HammersteinModel.html#hingekit.structured.HammersteinModel.static_curve)([fine](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))}
        )
        [ax.figure.savefig](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.figure.html#matplotlib.axes.Axes.figure)("hammerstein_curve.png", dpi=150)

```

**Total running time of the script:** (0 minutes 3.667 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
