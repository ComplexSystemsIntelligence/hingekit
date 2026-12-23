> The example of Chapter 6 of the book in detail: what a constraint looks like as numbers, how much a correct constraint helps as the data get fewer, how to check a fitted model against it, and how constraints keep the gains and…

Source: https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html

# Prior knowledge as constraints, from a matrix to a safer model

The example of [Chapter 6 of the book](https://complexsystemsintelligence.github.io/hingekit/book/06-telling-the-model-what-is.html) in detail: what a constraint looks like as numbers, how much a correct constraint helps as the data get fewer, how to check a fitted model against it, and how constraints keep the gains and the dynamics of a process model physical.

In the book

This page is the worked example of [Chapter 6 of the book](https://complexsystemsintelligence.github.io/hingekit/book/06-telling-the-model-what-is.html), *Telling the model what is known*, which gives the theory, the algorithms and the parameters behind it. The same code and output close the chapter in the [web edition](https://complexsystemsintelligence.github.io/hingekit/book/06-telling-the-model-what-is.html#worked-example) and in the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf). Every function used below links to its page in the API reference.

## A constraint is a matrix and a vector

Every constructor of `hingekit.constraints` returns a pair `(A,b)` that stands for $A\theta \le b$ on the stacked parameters of the two planes of a hinge, each plane with its coefficients first and its intercept last. For one input, “both planes are non-decreasing” has two rows; a bound on a coefficient has four, an upper and a lower one per plane. `combine` stacks sets.

```Python
import numpy as np

import hingekit as hk
from hingekit import constraints

[A](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [b](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [constraints.monotone](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.monotone.html#hingekit.constraints.monotone)(1, 0)
print("monotone(1, 0):\n", [A](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [b](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[A2](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [b2](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [constraints.coefficient_bounds](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.coefficient_bounds.html#hingekit.constraints.coefficient_bounds)(1, 0, lower=0.0, upper=2.0)
print("coefficient_bounds(1, 0, 0, 2):\n", [A2](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [b2](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[both](https://docs.python.org/3/builtins/stdtypes.html#tuple) = [constraints.combine](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.combine.html#hingekit.constraints.combine)(
    [constraints.monotone](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.monotone.html#hingekit.constraints.monotone)(1, 0),
    [constraints.coefficient_bounds](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.coefficient_bounds.html#hingekit.constraints.coefficient_bounds)(1, 0, upper=2.0),
)
print("combined:", [both](https://docs.python.org/3/builtins/stdtypes.html#tuple)[0].shape[0], "rows")

```

```
monotone(1, 0):
 [[-1. -0.  0.  0.]
 [ 0.  0. -1. -0.]] [-0. -0.]
coefficient_bounds(1, 0, 0, 2):
 [[ 1.  0.  0.  0.]
 [ 0.  0.  1.  0.]
 [-1. -0.  0.  0.]
 [ 0.  0. -1. -0.]] [ 2.  2. -0. -0.]
combined: 4 rows

```

## How much a correct constraint is worth

The saturating curve $y = 1 - e^{-1.5x}$ is sampled with noise of 0.15 and fitted by a tree of depth two, with and without the monotonicity constraint, from 30, 60, 120 and 480 samples. Each case is repeated over 20 data sets. The constraint helps most when the data are few: with 30 samples it removes more than a third of the error, with 480 a tenth. Knowledge substitutes for data. The last column counts the data sets on which the unconstrained tree has a decreasing piece somewhere; this stays the rule even with 480 samples, because the flat end of the curve is fitted to noise.

```Python
[grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.linspace](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html#numpy.linspace)(0, 4, 400)[:, None]
[truth](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = 1.0 - [np.exp](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)(-1.5 * [grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0])
print(
    "samples  RMSE free  RMSE constrained  free fits that decrease somewhere"
)
for [n](https://docs.python.org/3/builtins/functions.html#int) in (30, 60, 120, 480):
    [free_err](https://docs.python.org/3/builtins/stdtypes.html#list), [cons_err](https://docs.python.org/3/builtins/stdtypes.html#list), [violations](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.int64) = , , 0
    for [seed](https://docs.python.org/3/builtins/functions.html#int) in range(20):
        [rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.Generator) = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)([seed](https://docs.python.org/3/builtins/functions.html#int))
        [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [rng.uniform](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html#numpy.random.Generator.uniform)(0, 4, ([n](https://docs.python.org/3/builtins/functions.html#int), 1))
        [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = 1.0 - [np.exp](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)(-1.5 * [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0]) + 0.15 * [rng.standard_normal](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.standard_normal.html#numpy.random.Generator.standard_normal)([n](https://docs.python.org/3/builtins/functions.html#int))
        [leaf](https://docs.python.org/3/builtins/functions.html#int) = max(4, [n](https://docs.python.org/3/builtins/functions.html#int) // 10)
        [free](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [hk.HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(
            2, min_samples_leaf=[leaf](https://docs.python.org/3/builtins/functions.html#int), random_state=0
        ).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
        [cons](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [hk.HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(
            2,
            min_samples_leaf=[leaf](https://docs.python.org/3/builtins/functions.html#int),
            random_state=0,
            constraints=[constraints.monotone](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.monotone.html#hingekit.constraints.monotone)(1, 0),
        ).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
        [free_err](https://docs.python.org/3/builtins/stdtypes.html#list).append([hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([truth](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [free.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))))
        [cons_err](https://docs.python.org/3/builtins/stdtypes.html#list).append([hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([truth](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [cons.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))))
        [violations](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.int64) += [free.local_models](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.local_models)([grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))[0].min() < -1e-9
    print(
        f"{[n](https://docs.python.org/3/builtins/functions.html#int):7d}  {[np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)([free_err](https://docs.python.org/3/builtins/stdtypes.html#list)):9.3f}  {[np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)([cons_err](https://docs.python.org/3/builtins/stdtypes.html#list)):16.3f}  {[violations](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.int64):8d} of 20"
    )

```

```
samples  RMSE free  RMSE constrained  free fits that decrease somewhere
     30      0.125             0.078        16 of 20
     60      0.087             0.063        19 of 20
    120      0.046             0.043        14 of 20
    480      0.024             0.021        18 of 20

```

## Checking a fitted model

`verify_monotone` inspects every region of a model inside a box, whatever the way the model was built. For a pair of trees fitted to 60 samples it confirms the constrained one and reports the most negative slope of the other.

```Python
[rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.Generator) = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(0)
[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [rng.uniform](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html#numpy.random.Generator.uniform)(0, 4, (60, 1))
[y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = 1.0 - [np.exp](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)(-1.5 * [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0]) + 0.15 * [rng.standard_normal](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.standard_normal.html#numpy.random.Generator.standard_normal)(60)
[free](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [hk.HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(
    2, min_samples_leaf=6, random_state=0
).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[cons](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [hk.HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(
    2,
    min_samples_leaf=6,
    random_state=0,
    constraints=[constraints.monotone](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.monotone.html#hingekit.constraints.monotone)(1, 0),
).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[box](https://docs.python.org/3/builtins/stdtypes.html#list) = [[0.0, 4.0]]
for [label](https://docs.python.org/3/builtins/stdtypes.html#str), [model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel) in (("free", [free](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)), ("constrained", [cons](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree))):
    [report](https://docs.python.org/3/builtins/stdtypes.html#dict) = hk.verify_monotone([model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel), 0, [bounds](https://docs.python.org/3/builtins/stdtypes.html#tuple)=[box](https://docs.python.org/3/builtins/stdtypes.html#list))
    print(
        f"{[label](https://docs.python.org/3/builtins/stdtypes.html#str):12s} monotone: {[report](https://docs.python.org/3/builtins/stdtypes.html#dict)['local']!s:5}  smallest slope "
        f"{[report](https://docs.python.org/3/builtins/stdtypes.html#dict)['worst_coefficient']:+.3f}"
    )

```

```
free         monotone: False  smallest slope -3.068
constrained  monotone: True   smallest slope +0.000

```

## Gains that stay physical

A water heater is identified from short, noisy records. Each leaf of the tree is a local dynamic model, and its steady-state gain is the sum of the input coefficients divided by one minus the sum of the output coefficients. Physics puts the gain between 0 and 42 degrees per unit of heating signal. `gain_bounds` imposes this on every local model. The table lists the local gains of both trees for five records: without the constraint some are negative or far too large, with it all are inside the bounds. The one-step-ahead error is the same in four of the five records and slightly higher in one: the wrong gains were bought by almost no gain in fit.

```Python
from hingekit.datasets import [make_water_heater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_water_heater.html#hingekit.datasets.make_water_heater)

[bounds](https://docs.python.org/3/builtins/stdtypes.html#tuple) = [constraints.gain_bounds](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.gain_bounds.html#hingekit.constraints.gain_bounds)(2, 2, lower=0.0, upper=42.0)

def local_gains(tree):
    return [
        r.coef[2:].sum() / (1 - r.coef[:2].sum())
        for r in hk.linear_regions(tree)
    ]

print(
    "record  gains without constraint        gains with constraint   RMSE free / constrained"
)
for [seed](https://docs.python.org/3/builtins/functions.html#int) in range(5):
    [record](https://scikit-learn.org/stable/modules/generated/sklearn.utils.Bunch.html#sklearn.utils.Bunch) = [make_water_heater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_water_heater.html#hingekit.datasets.make_water_heater)(300, random_state=100 + [seed](https://docs.python.org/3/builtins/functions.html#int))
    [noisy](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [record.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) + 0.1 * [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(
        [seed](https://docs.python.org/3/builtins/functions.html#int)
    ).standard_normal(300)
    [Xd](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [yd](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = hk.narx_regressors([noisy](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [record.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), n_y=2, n_u=2, delay=3)
    [free](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [hk.HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(1, random_state=0).fit([Xd](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [yd](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    [cons](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [hk.HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(
        1, constraints=[bounds](https://docs.python.org/3/builtins/stdtypes.html#tuple), random_state=0
    ).fit([Xd](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [yd](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    print(
        f"{[seed](https://docs.python.org/3/builtins/functions.html#int):6d}  {[np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)(local_gains([free](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)), 0)!s:30s}  {[np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)(local_gains([cons](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)), 0)!s:22s}"
        f"  {[hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([yd](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [free.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([Xd](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):.3f} / {[hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([yd](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [cons.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([Xd](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):.3f}"
    )

```

```
record  gains without constraint        gains with constraint   RMSE free / constrained
     0  [ 30.   8. -11. 499.]           [30.  8.  0.  0.]       0.175 / 0.173
     1  [49. 14. 16. -3.]               [42. 14. 16.  0.]       0.159 / 0.159
     2  [37. -8.  2. 12.]               [37.  0.  2. 12.]       0.175 / 0.175
     3  [ 9. 18. 35.  1.]               [ 9. 18. 35.  6.]       0.169 / 0.169
     4  [  9.  35.   6. -22.]           [26. 27.  7.  0.]       0.166 / 0.178

```

## Shared dynamics

The equality constraint `shared_coefficients` forces the two planes of a hinge to have the same coefficients for the past outputs. The local models then share their poles and differ in their gain only, the structure of a process with a static input nonlinearity. The listing prints the output coefficients $a_1, a_2$ of the two planes of one hinge, and the free-run error of both models on a test record. The error is unchanged, while the number of dynamic parameters that the data have to determine is halved.

```Python
[train](https://scikit-learn.org/stable/modules/generated/sklearn.utils.Bunch.html#sklearn.utils.Bunch), [test](https://scikit-learn.org/stable/modules/generated/sklearn.utils.Bunch.html#sklearn.utils.Bunch) = (
    [make_water_heater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_water_heater.html#hingekit.datasets.make_water_heater)(1000, random_state=0),
    [make_water_heater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_water_heater.html#hingekit.datasets.make_water_heater)(1000, random_state=1),
)
[shared](https://docs.python.org/3/builtins/stdtypes.html#tuple) = [constraints.shared_coefficients](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.shared_coefficients.html#hingekit.constraints.shared_coefficients)(4, [0, 1])
for [label](https://docs.python.org/3/builtins/stdtypes.html#str), [kwargs](https://docs.python.org/3/builtins/stdtypes.html#dict) in (
    ("free", {}),
    ("shared", {"equality_constraints": [shared](https://docs.python.org/3/builtins/stdtypes.html#tuple)}),
):
    [est](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [hk.HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(0, random_state=0, **[kwargs](https://docs.python.org/3/builtins/stdtypes.html#dict))
    [model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel) = [hk.NARXModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel)(
        [est](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), n_y=2, n_u=2, delay=3, sample_time=2.0
    ).fit([train.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [train.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    [theta](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [est.tree_.hinge.theta](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)
    print(
        f"{[label](https://docs.python.org/3/builtins/stdtypes.html#str):6s}  plane 1: a = {[np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)([theta](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0, :2], 3)}   plane 2: a = "
        f"{[np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)([theta](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[1, :2], 3)}   free-run RMSE "
        f"{[model.free_run_rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel.free_run_rmse)([test.y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [test.u](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), clip=(0, 60)):.3f}"
    )

```

```
free    plane 1: a = [ 1.408 -0.447]   plane 2: a = [ 1.562 -0.591]   free-run RMSE 0.649
shared  plane 1: a = [ 1.533 -0.564]   plane 2: a = [ 1.533 -0.564]   free-run RMSE 0.651

```

**Total running time of the script:** (0 minutes 58.828 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
