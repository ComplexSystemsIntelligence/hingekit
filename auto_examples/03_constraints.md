> Run: python examples/03_constraints.py [–plot] Chapter 6 of the book, Telling the model what is known, explains the method.

Source: https://complexsystemsintelligence.github.io/hingekit/auto_examples/03_constraints.html

# Prior knowledge as constraints on the local linear models

Run: python examples/03_constraints.py [–plot]

In the book

[Chapter 6 of the book](https://complexsystemsintelligence.github.io/hingekit/book/06-telling-the-model-what-is.html), *Telling the model what is known*, explains the method. Its worked example, [Prior knowledge as constraints, from a matrix to a safer model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html#sphx-glr-auto-examples-book-ch06-constraints-py), goes through the functions and their parameters step by step.

- ![03 constraints](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_03_constraints_001.png)- ![03 constraints](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_03_constraints_002.png)- ![03 constraints](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_03_constraints_003.png)```
A saturating curve that can only rise, 60 noisy samples, tree of depth 2
                            smallest slope   RMSE to the true curve   local models   falling
  no constraint                     -3.068                   0.0947              7         3
  monotone increasing                0.000                   0.0534              3         0
  largest fall of the monotone tree between two points of a grid: 0.000
  other samples of the same curve: 27 of 40 monotone trees fall
  somewhere, each time at a split between two local models

Water heater, 20 records of 300 samples with measurement noise of 0.1 degrees
                            records with an implausible gain   median free-run RMSE
  no constraint                                           15                  0.720
  gain between 0 and 42                                    0                  0.726
  free-run error with the bounds: lower on 12 records, higher on 5, the same on 3
  local gains, no constraint: from -626.5 to 2196.8
  local gains, gain between 0 and 42: from 0.0 to 42.0

Saved constraints_monotone.png, constraints_parameter_plane.png
and constraints_gains.png

``````Python
from __future__ import annotations

import sys

import numpy as np

from hingekit import [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), constraints, free_run, narx_regressors, [rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)
from hingekit.datasets import [make_water_heater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_water_heater.html#hingekit.datasets.make_water_heater)

# --- 1. A monotone relation, few noisy samples ------------------------------------------
[rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.Generator) = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(0)

def saturation(x: [np.ndarray](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)) -> [np.ndarray](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray):
    return 1.0 - [np.exp](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)(-1.5 * x)

[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [rng.uniform](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html#numpy.random.Generator.uniform)(0.0, 4.0, size=(60, 1))
[y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = saturation([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0]) + 0.15 * [rng.standard_normal](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.standard_normal.html#numpy.random.Generator.standard_normal)(60)
[grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.linspace](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html#numpy.linspace)(0.0, 4.0, 400)[:, None]

print("A saturating curve that can only rise, 60 noisy samples, tree of depth 2")
[header](https://docs.python.org/3/builtins/stdtypes.html#str) = f"  {'':24s} {'smallest slope':>15s} {'RMSE to the true curve':>24s}"
print([header](https://docs.python.org/3/builtins/stdtypes.html#str) + f" {'local models':>14s} {'falling':>9s}")
[curves](https://docs.python.org/3/builtins/stdtypes.html#dict) = {}
[trees](https://docs.python.org/3/builtins/stdtypes.html#dict) = {}
for [label](https://docs.python.org/3/builtins/stdtypes.html#str), [kwargs](https://docs.python.org/3/builtins/stdtypes.html#dict) in {
    "no constraint": {},
    "monotone increasing": {"constraints": [constraints.monotone](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.monotone.html#hingekit.constraints.monotone)(1, 0)},
}.items():
    [tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(max_depth=2, min_samples_leaf=6, random_state=0, **[kwargs](https://docs.python.org/3/builtins/stdtypes.html#dict)).fit(
        [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)
    )
    [slopes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [tree.local_models](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.local_models)([grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))[0][:, 0]
    [curves](https://docs.python.org/3/builtins/stdtypes.html#dict)[[label](https://docs.python.org/3/builtins/stdtypes.html#str)] = [tree.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    [trees](https://docs.python.org/3/builtins/stdtypes.html#dict)[[label](https://docs.python.org/3/builtins/stdtypes.html#str)] = [tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)
    [error](https://docs.python.org/3/builtins/functions.html#float) = [rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)(saturation([grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0]), [curves](https://docs.python.org/3/builtins/stdtypes.html#dict)[[label](https://docs.python.org/3/builtins/stdtypes.html#str)])
    [planes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.unique](https://numpy.org/doc/stable/reference/generated/numpy.unique.html#numpy.unique)([np.vstack](https://numpy.org/doc/stable/reference/generated/numpy.vstack.html#numpy.vstack)([leaf.hinge.theta for leaf in [tree.leaves_](https://docs.python.org/3/builtins/stdtypes.html#list)]).round(9), axis=0)
    [falling](https://docs.python.org/3/builtins/functions.html#int) = int(([planes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0] < -1e-9).sum())
    print(f"  {[label](https://docs.python.org/3/builtins/stdtypes.html#str):24s} {[slopes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray).min():15.3f} {[error](https://docs.python.org/3/builtins/functions.html#float):24.4f} {len([planes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)):14d} {[falling](https://docs.python.org/3/builtins/functions.html#int):9d}")

# The constraint binds the local models.  At a split the tree steps from one local model
# to another, and that step is free: it can go down.
[step](https://docs.python.org/3/builtins/functions.html#float) = float([np.diff](https://numpy.org/doc/stable/reference/generated/numpy.diff.html#numpy.diff)([curves](https://docs.python.org/3/builtins/stdtypes.html#dict)["monotone increasing"]).min())
print(f"  largest fall of the monotone tree between two points of a grid: {max(0.0, -[step](https://docs.python.org/3/builtins/functions.html#float)):.3f}")
[n_repeats](https://docs.python.org/3/builtins/functions.html#int), [stepping_down](https://docs.python.org/3/builtins/functions.html#int) = 40, 0
for [seed](https://docs.python.org/3/builtins/functions.html#int) in range(1, [n_repeats](https://docs.python.org/3/builtins/functions.html#int) + 1):
    [rng_repeat](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.Generator) = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)([seed](https://docs.python.org/3/builtins/functions.html#int))
    [X_repeat](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [rng_repeat.uniform](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html#numpy.random.Generator.uniform)(0.0, 4.0, size=(60, 1))
    [y_repeat](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = saturation([X_repeat](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0]) + 0.15 * [rng_repeat.standard_normal](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.standard_normal.html#numpy.random.Generator.standard_normal)(60)
    [repeat](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(
        max_depth=2, min_samples_leaf=6, random_state=0, constraints=[constraints.monotone](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.monotone.html#hingekit.constraints.monotone)(1, 0)
    ).fit([X_repeat](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_repeat](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    [stepping_down](https://docs.python.org/3/builtins/functions.html#int) += bool([np.diff](https://numpy.org/doc/stable/reference/generated/numpy.diff.html#numpy.diff)([repeat.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))).min() < -1e-9)
print(f"  other samples of the same curve: {[stepping_down](https://docs.python.org/3/builtins/functions.html#int)} of {[n_repeats](https://docs.python.org/3/builtins/functions.html#int)} monotone trees fall")
print("  somewhere, each time at a split between two local models")

# --- 2. Bounds on the steady-state gain of a dynamic model ------------------------------
# Heating can only raise the outlet temperature, and the steepest part of the heater's
# static characteristic has a slope of about 41.5 degrees per unit of heating signal.
# With short, noisy records the identified local gains do not always respect this.
[N_Y](https://docs.python.org/3/builtins/functions.html#int), [N_U](https://docs.python.org/3/builtins/functions.html#int), [DELAY](https://docs.python.org/3/builtins/functions.html#int) = 2, 2, 3
[LOW](https://docs.python.org/3/builtins/functions.html#float), [HIGH](https://docs.python.org/3/builtins/functions.html#float) = 0.0, 42.0
[test](https://scikit-learn.org/stable/modules/generated/sklearn.utils.Bunch.html#sklearn.utils.Bunch) = [make_water_heater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_water_heater.html#hingekit.datasets.make_water_heater)(1000, random_state=1)
[lag](https://docs.python.org/3/builtins/functions.html#int) = max([N_Y](https://docs.python.org/3/builtins/functions.html#int), [DELAY](https://docs.python.org/3/builtins/functions.html#int) + [N_U](https://docs.python.org/3/builtins/functions.html#int) - 1)

def gains([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree): [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)) -> [np.ndarray](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray):
    [planes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.vstack](https://numpy.org/doc/stable/reference/generated/numpy.vstack.html#numpy.vstack)([leaf.hinge.theta for leaf in [tree.leaves_](https://docs.python.org/3/builtins/stdtypes.html#list)])
    return [planes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, [N_Y](https://docs.python.org/3/builtins/functions.html#int) : [N_Y](https://docs.python.org/3/builtins/functions.html#int) + [N_U](https://docs.python.org/3/builtins/functions.html#int)].sum(axis=1) / (1.0 - [planes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, :[N_Y](https://docs.python.org/3/builtins/functions.html#int)].sum(axis=1))

[settings](https://docs.python.org/3/builtins/stdtypes.html#dict) = {
    "no constraint": {},
    "gain between 0 and 42": {
        "constraints": [constraints.gain_bounds](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.gain_bounds.html#hingekit.constraints.gain_bounds)([N_Y](https://docs.python.org/3/builtins/functions.html#int), [N_U](https://docs.python.org/3/builtins/functions.html#int), lower=[LOW](https://docs.python.org/3/builtins/functions.html#float), upper=[HIGH](https://docs.python.org/3/builtins/functions.html#float))
    },
}
[implausible](https://docs.python.org/3/builtins/stdtypes.html#dict) = dict.fromkeys([settings](https://docs.python.org/3/builtins/stdtypes.html#dict), 0)
[record_gains](https://docs.python.org/3/builtins/stdtypes.html#dict): dict[str, list[[np.ndarray](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)]] = {[label](https://docs.python.org/3/builtins/stdtypes.html#str):  for [label](https://docs.python.org/3/builtins/stdtypes.html#str) in [settings](https://docs.python.org/3/builtins/stdtypes.html#dict)}
[errors](https://docs.python.org/3/builtins/stdtypes.html#dict): dict[str, list[float]] = {[label](https://docs.python.org/3/builtins/stdtypes.html#str):  for [label](https://docs.python.org/3/builtins/stdtypes.html#str) in [settings](https://docs.python.org/3/builtins/stdtypes.html#dict)}
[n_records](https://docs.python.org/3/builtins/functions.html#int) = 20
for [seed](https://docs.python.org/3/builtins/functions.html#int) in range([n_records](https://docs.python.org/3/builtins/functions.html#int)):
    [record](https://scikit-learn.org/stable/modules/generated/sklearn.utils.Bunch.html#sklearn.utils.Bunch) = [make_water_heater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_water_heater.html#hingekit.datasets.make_water_heater)(300, random_state=100 + [seed](https://docs.python.org/3/builtins/functions.html#int))
    [noisy](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [record.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) + 0.1 * [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)([seed](https://docs.python.org/3/builtins/functions.html#int)).standard_normal(300)
    [X_train](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_train](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = narx_regressors([noisy](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [record.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), n_y=[N_Y](https://docs.python.org/3/builtins/functions.html#int), n_u=[N_U](https://docs.python.org/3/builtins/functions.html#int), delay=[DELAY](https://docs.python.org/3/builtins/functions.html#int))
    for [label](https://docs.python.org/3/builtins/stdtypes.html#str), [kwargs](https://docs.python.org/3/builtins/stdtypes.html#dict) in [settings](https://docs.python.org/3/builtins/stdtypes.html#dict).items():
        [tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(max_depth=1, random_state=0, **[kwargs](https://docs.python.org/3/builtins/stdtypes.html#dict)).fit([X_train](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_train](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
        [local](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = gains([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree))
        [record_gains](https://docs.python.org/3/builtins/stdtypes.html#dict)[[label](https://docs.python.org/3/builtins/stdtypes.html#str)].append([local](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
        [implausible](https://docs.python.org/3/builtins/stdtypes.html#dict)[[label](https://docs.python.org/3/builtins/stdtypes.html#str)] += bool([local](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray).min() < [LOW](https://docs.python.org/3/builtins/functions.html#float) - 1e-3 or [local](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray).max() > [HIGH](https://docs.python.org/3/builtins/functions.html#float) + 1e-3)
        [simulated](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = free_run(
            [tree.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict), [test.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:[lag](https://docs.python.org/3/builtins/functions.html#int)], [test.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), n_y=[N_Y](https://docs.python.org/3/builtins/functions.html#int), n_u=[N_U](https://docs.python.org/3/builtins/functions.html#int), delay=[DELAY](https://docs.python.org/3/builtins/functions.html#int), clip=(0.0, 60.0)
        )
        [errors](https://docs.python.org/3/builtins/stdtypes.html#dict)[[label](https://docs.python.org/3/builtins/stdtypes.html#str)].append([rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([test.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[lag](https://docs.python.org/3/builtins/functions.html#int):], [simulated](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[lag](https://docs.python.org/3/builtins/functions.html#int):]))

print(f"\nWater heater, {[n_records](https://docs.python.org/3/builtins/functions.html#int)} records of 300 samples with measurement noise of 0.1 degrees")
print(f"  {'':24s} {'records with an implausible gain':>33s} {'median free-run RMSE':>22s}")
for [label](https://docs.python.org/3/builtins/stdtypes.html#str) in [settings](https://docs.python.org/3/builtins/stdtypes.html#dict):
    print(f"  {[label](https://docs.python.org/3/builtins/stdtypes.html#str):24s} {[implausible](https://docs.python.org/3/builtins/stdtypes.html#dict)[[label](https://docs.python.org/3/builtins/stdtypes.html#str)]:33d} {[np.median](https://numpy.org/doc/stable/reference/generated/numpy.median.html#numpy.median)([errors](https://docs.python.org/3/builtins/stdtypes.html#dict)[[label](https://docs.python.org/3/builtins/stdtypes.html#str)]):22.3f}")
# Where the bounds are not active the two trees are the same model, and their errors
# differ by rounding only: such a record counts as neither better nor worse.
[change](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([errors](https://docs.python.org/3/builtins/stdtypes.html#dict)["gain between 0 and 42"]) - [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([errors](https://docs.python.org/3/builtins/stdtypes.html#dict)["no constraint"])
[better](https://docs.python.org/3/builtins/functions.html#int), [worse](https://docs.python.org/3/builtins/functions.html#int) = int(([change](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) < -1e-6).sum()), int(([change](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) > 1e-6).sum())
[same](https://docs.python.org/3/builtins/functions.html#int) = [n_records](https://docs.python.org/3/builtins/functions.html#int) - [better](https://docs.python.org/3/builtins/functions.html#int) - [worse](https://docs.python.org/3/builtins/functions.html#int)
print(
    f"  free-run error with the bounds: lower on {[better](https://docs.python.org/3/builtins/functions.html#int)} records, higher on {[worse](https://docs.python.org/3/builtins/functions.html#int)},"
    f" the same on {[same](https://docs.python.org/3/builtins/functions.html#int)}"
)
for [label](https://docs.python.org/3/builtins/stdtypes.html#str) in [settings](https://docs.python.org/3/builtins/stdtypes.html#dict):
    [every](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.concatenate](https://numpy.org/doc/stable/reference/generated/numpy.concatenate.html#numpy.concatenate)([record_gains](https://docs.python.org/3/builtins/stdtypes.html#dict)[[label](https://docs.python.org/3/builtins/stdtypes.html#str)])
    print(f"  local gains, {[label](https://docs.python.org/3/builtins/stdtypes.html#str)}: from {[every](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray).min():.1f} to {[every](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray).max():.1f}")

if "--plot" in [sys.argv](https://docs.python.org/3/builtins/stdtypes.html#list):
    import matplotlib.pyplot as plt

    from hingekit import plotting

    [blue](https://docs.python.org/3/builtins/stdtypes.html#str), [orange](https://docs.python.org/3/builtins/stdtypes.html#str) = [plotting.COLORS](https://docs.python.org/3/builtins/stdtypes.html#tuple)[:2]
    with [plotting.style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html#hingekit.plotting.style)():
        [fig](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.html#matplotlib.figure.Figure), [ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes) = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(6.8, 3.7), layout="constrained")
        [ax.scatter](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.scatter.html#matplotlib.axes.Axes.scatter)(
            [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), s=13, color="#9a9a9a", alpha=0.7, linewidths=0, [label](https://docs.python.org/3/builtins/stdtypes.html#str)="60 noisy samples"
        )
        [ax.plot](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.plot.html#matplotlib.axes.Axes.plot)(
            [grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0],
            saturation([grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0]),
            color="black",
            linewidth=1.1,
            linestyle="--",
            [label](https://docs.python.org/3/builtins/stdtypes.html#str)="true curve",
        )
        [ax.plot](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.plot.html#matplotlib.axes.Axes.plot)([grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0], [curves](https://docs.python.org/3/builtins/stdtypes.html#dict)["no constraint"], color=[orange](https://docs.python.org/3/builtins/stdtypes.html#str), [label](https://docs.python.org/3/builtins/stdtypes.html#str)="tree without constraint")
        [ax.plot](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.plot.html#matplotlib.axes.Axes.plot)(
            [grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0], [curves](https://docs.python.org/3/builtins/stdtypes.html#dict)["monotone increasing"], color=[blue](https://docs.python.org/3/builtins/stdtypes.html#str), [label](https://docs.python.org/3/builtins/stdtypes.html#str)="tree that may only rise"
        )
        [ax.set_xlabel](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_xlabel.html#matplotlib.axes.Axes.set_xlabel)("x")
        [ax.set_ylabel](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_ylabel.html#matplotlib.axes.Axes.set_ylabel)("y")
        [ax.grid](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.grid.html#matplotlib.axes.Axes.grid)(axis="y")
        [ax.legend](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.legend.html#matplotlib.axes.Axes.legend)(loc="lower right")
        [fig.savefig](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.savefig.html#matplotlib.figure.Figure.savefig)("constraints_monotone.png", dpi=150)

        # The same two trees in the plane of their parameters: one point per local model.
        [fig](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.html#matplotlib.figure.Figure), [ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes) = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(6.8, 3.7), layout="constrained")
        [points](https://docs.python.org/3/builtins/stdtypes.html#dict) = {
            [label](https://docs.python.org/3/builtins/stdtypes.html#str): [np.unique](https://numpy.org/doc/stable/reference/generated/numpy.unique.html#numpy.unique)(
                [np.vstack](https://numpy.org/doc/stable/reference/generated/numpy.vstack.html#numpy.vstack)([leaf.hinge.theta for leaf in [tree.leaves_](https://docs.python.org/3/builtins/stdtypes.html#list)]).round(9), axis=0
            )
            for [label](https://docs.python.org/3/builtins/stdtypes.html#str), [tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) in [trees](https://docs.python.org/3/builtins/stdtypes.html#dict).items()
        }
        [widest](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64) = max([np.abs](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)(p[:, 0]).max() for p in [points](https://docs.python.org/3/builtins/stdtypes.html#dict).values()) * 1.15
        [ax.axvspan](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.axvspan.html#matplotlib.axes.Axes.axvspan)(0.0, [widest](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64), color="#eeeeee", zorder=0)
        [ax.axvline](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.axvline.html#matplotlib.axes.Axes.axvline)(0.0, color="#9a9a9a", linewidth=1.0)
        # Larger marks below, smaller on top: where two models coincide both stay visible.
        [ax.scatter](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.scatter.html#matplotlib.axes.Axes.scatter)(
            *[points](https://docs.python.org/3/builtins/stdtypes.html#dict)["monotone increasing"].T,
            s=85,
            color=[blue](https://docs.python.org/3/builtins/stdtypes.html#str),
            edgecolors="white",
            linewidths=0.7,
            zorder=3,
            [label](https://docs.python.org/3/builtins/stdtypes.html#str)="tree that may only rise",
        )
        [ax.scatter](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.scatter.html#matplotlib.axes.Axes.scatter)(
            *[points](https://docs.python.org/3/builtins/stdtypes.html#dict)["no constraint"].T,
            s=26,
            color=[orange](https://docs.python.org/3/builtins/stdtypes.html#str),
            edgecolors="white",
            linewidths=0.7,
            zorder=4,
            [label](https://docs.python.org/3/builtins/stdtypes.html#str)="tree without constraint",
        )
        [ax.set_xlim](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_xlim.html#matplotlib.axes.Axes.set_xlim)(-[widest](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64), [widest](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64))
        [ax.margins](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.margins.html#matplotlib.axes.Axes.margins)([y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)=0.12)
        [ax.set_xlabel](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_xlabel.html#matplotlib.axes.Axes.set_xlabel)("slope of the local model")
        [ax.set_ylabel](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_ylabel.html#matplotlib.axes.Axes.set_ylabel)("intercept of the local model")
        [ax.text](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.text.html#matplotlib.axes.Axes.text)(
            0.985,
            0.93,
            "allowed: slope not negative",
            transform=[ax.transAxes](https://matplotlib.org/stable/api/transformations.html#matplotlib.transforms.BboxTransformTo),
            ha="right",
            color="#666666",
        )
        [ax.grid](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.grid.html#matplotlib.axes.Axes.grid)(axis="y")
        [ax.legend](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.legend.html#matplotlib.axes.Axes.legend)(loc="lower left")
        [fig.savefig](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.savefig.html#matplotlib.figure.Figure.savefig)("constraints_parameter_plane.png", dpi=150)

        [fig](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.html#matplotlib.figure.Figure), [ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes) = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(8.6, 4.0), layout="constrained")
        [ax.axhspan](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.axhspan.html#matplotlib.axes.Axes.axhspan)([LOW](https://docs.python.org/3/builtins/functions.html#float), [HIGH](https://docs.python.org/3/builtins/functions.html#float), color="#eeeeee", zorder=0)
        [dots](https://docs.python.org/3/builtins/stdtypes.html#dict) = {"s": 26, "edgecolors": "white", "linewidths": 0.7, "zorder": 3}
        for [i](https://docs.python.org/3/builtins/functions.html#int) in range([n_records](https://docs.python.org/3/builtins/functions.html#int)):
            [free](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [bounded](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = (
                [record_gains](https://docs.python.org/3/builtins/stdtypes.html#dict)["no constraint"][[i](https://docs.python.org/3/builtins/functions.html#int)],
                [record_gains](https://docs.python.org/3/builtins/stdtypes.html#dict)["gain between 0 and 42"][[i](https://docs.python.org/3/builtins/functions.html#int)],
            )
            [ax.scatter](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.scatter.html#matplotlib.axes.Axes.scatter)([np.full](https://numpy.org/doc/stable/reference/generated/numpy.full.html#numpy.full)(len([free](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), [i](https://docs.python.org/3/builtins/functions.html#int) + 0.83), [free](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), color=[orange](https://docs.python.org/3/builtins/stdtypes.html#str), **[dots](https://docs.python.org/3/builtins/stdtypes.html#dict))
            [ax.scatter](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.scatter.html#matplotlib.axes.Axes.scatter)([np.full](https://numpy.org/doc/stable/reference/generated/numpy.full.html#numpy.full)(len([bounded](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), [i](https://docs.python.org/3/builtins/functions.html#int) + 1.17), [bounded](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), color=[blue](https://docs.python.org/3/builtins/stdtypes.html#str), **[dots](https://docs.python.org/3/builtins/stdtypes.html#dict))
        [ax.scatter](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.scatter.html#matplotlib.axes.Axes.scatter)(, , s=26, color=[orange](https://docs.python.org/3/builtins/stdtypes.html#str), [label](https://docs.python.org/3/builtins/stdtypes.html#str)="local gains, tree without constraint")
        [ax.scatter](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.scatter.html#matplotlib.axes.Axes.scatter)(, , s=26, color=[blue](https://docs.python.org/3/builtins/stdtypes.html#str), [label](https://docs.python.org/3/builtins/stdtypes.html#str)="local gains, tree with gain bounds")
        # Linear between -60 and 60 and logarithmic beyond, because some gains are huge.
        [ax.set_yscale](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_yscale.html#matplotlib.axes.Axes.set_yscale)("symlog", linthresh=60, linscale=1.6)
        [extremes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.concatenate](https://numpy.org/doc/stable/reference/generated/numpy.concatenate.html#numpy.concatenate)([record_gains](https://docs.python.org/3/builtins/stdtypes.html#dict)["no constraint"])
        [ax.set_ylim](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_ylim.html#matplotlib.axes.Axes.set_ylim)(min(-80.0, [extremes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray).min() * 1.6), max(80.0, [extremes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray).max() * 1.6))
        [ticks](https://docs.python.org/3/builtins/stdtypes.html#list) = [
            t
            for t in (-1000, -100, 0, 42, 100, 1000, 10000, 100000)
            if [ax.get_ylim](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.get_ylim.html#matplotlib.axes.Axes.get_ylim)()[0] <= t <= [ax.get_ylim](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.get_ylim.html#matplotlib.axes.Axes.get_ylim)()[1]
        ]
        [ax.set_yticks](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_yticks.html#matplotlib.axes.Axes.set_yticks)([ticks](https://docs.python.org/3/builtins/stdtypes.html#list), [f"{t:,}".replace(",", " ") for t in [ticks](https://docs.python.org/3/builtins/stdtypes.html#list)])
        [ax.minorticks_off](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.minorticks_off.html#matplotlib.axes.Axes.minorticks_off)()
        [ax.set_xticks](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_xticks.html#matplotlib.axes.Axes.set_xticks)(range(1, [n_records](https://docs.python.org/3/builtins/functions.html#int) + 1))
        [ax.set_xlim](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_xlim.html#matplotlib.axes.Axes.set_xlim)(0.3, [n_records](https://docs.python.org/3/builtins/functions.html#int) + 2.9)
        [ax.text](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.text.html#matplotlib.axes.Axes.text)(
            [n_records](https://docs.python.org/3/builtins/functions.html#int) + 0.85,
            21,
            "physically\npossible:\n0 to 42",
            va="center",
            fontsize=8,
            color="#666666",
        )
        [ax.set_xlabel](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_xlabel.html#matplotlib.axes.Axes.set_xlabel)("record (300 samples each, measurement noise 0.1 degrees)")
        [ax.set_ylabel](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_ylabel.html#matplotlib.axes.Axes.set_ylabel)(
            "steady-state gain of a local model\n(linear between -60 and 60, logarithmic beyond)"
        )
        [ax.legend](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.legend.html#matplotlib.axes.Axes.legend)(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncols=2)
        [fig.savefig](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.savefig.html#matplotlib.figure.Figure.savefig)("constraints_gains.png", dpi=150)
    print("\nSaved constraints_monotone.png, constraints_parameter_plane.png")
    print("and constraints_gains.png")

```**Total running time of the script:** (0 minutes 31.952 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
