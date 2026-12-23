> The models of Chapter 4 of the book are applied to one surface and to one convex relation: a sum of hinges with its formula, its starting points and its regions; the number of hinges; a convex model;

Source: https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch04_sums.html

# A sum of hinges from the first fit to the choice of its size

The models of [Chapter 4 of the book](https://complexsystemsintelligence.github.io/hingekit/book/04-sums-maxima-and-shared-hinges.html) are applied to one surface and to one convex relation: a sum of hinges with its formula, its starting points and its regions; the number of hinges; a convex model; and two outputs that share their hinges.

In the book

This page is the worked example of [Chapter 4 of the book](https://complexsystemsintelligence.github.io/hingekit/book/04-sums-maxima-and-shared-hinges.html), *Sums, maxima and shared hinges*, which gives the theory, the algorithms and the parameters behind it. The same code and output close the chapter in the [web edition](https://complexsystemsintelligence.github.io/hingekit/book/04-sums-maxima-and-shared-hinges.html#worked-example) and in the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf). Every function used below links to its page in the API reference.

## A sum of four hinges and its formula

The data are 1000 samples of $y = \sin(x_1)\,x_2$ with a little noise. `AdditiveHingeRegressor` returns the model as three arrays: the plane `linear_`, the hinge directions `hinges_` (one row per hinge, intercept last) and their signs. `describe_additive` prints them as a formula. A `max` term bends the surface upwards along its hinge, a `min` term downwards.

```Python
import numpy as np

import hingekit as hk

[rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.Generator) = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(0)
f = lambda Z: [np.sin](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)(Z[:, 0]) * Z[:, 1]
[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [rng.uniform](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html#numpy.random.Generator.uniform)(-2, 2, (1000, 2))
[y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = f([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)) + 0.05 * [rng.normal](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html#numpy.random.Generator.normal)(size=1000)
[X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [rng.uniform](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html#numpy.random.Generator.uniform)(-2, 2, (4000, 2))

[net](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor) = [hk.AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor)(n_hinges=4, random_state=0).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print([hk.interpret.describe_additive](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.describe_additive.html#hingekit.interpret.describe_additive)([net](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), ["x1", "x2"]))
print(
    "signs:",
    [net.signs_](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray),
    "  test RMSE:",
    round([hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)(f([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), [net.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor.predict)([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))), 3),
)
print("hinges active at (1, 1):", [net.active](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor.active)([np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([[1.0, 1.0]]))[0])

```

```
y = +0.0356*x1 -0.0321*x2 -1.04
    + max(0, -1.05*x1 -0.468*x2 +0.521)
    + min(0, +1.06*x1 -0.469*x2 +0.589)
    + max(0, +1.07*x1 +0.486*x2 +0.503)
    + min(0, -1.12*x1 +0.511*x2 +0.567)
signs: [ 1. -1.  1. -1.]   test RMSE: 0.059
hinges active at (1, 1): [False False  True  True]

```

## The starting point

The fit is a nonlinear least-squares problem with local minima, so the start decides the result. The table fits six hinges from ten seeds with each of the two starts and with one or three restarts. The tree start reaches the best error from every seed. A single random start is twice as bad in the worst of the ten runs; three random restarts repair most of the damage, at three times the cost. The tree start is therefore the default.

```Python
print(
    "init     restarts   best    mean    worst  (test RMSE over 10 seeds)"
)
for [init](https://docs.python.org/3/builtins/stdtypes.html#str) in ("tree", "random"):
    for [restarts](https://docs.python.org/3/builtins/functions.html#int) in (1, 3):
        [errors](https://docs.python.org/3/builtins/stdtypes.html#list) = [
            [hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)(
                f([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)),
                [hk.AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor)(
                    6, [init](https://docs.python.org/3/builtins/stdtypes.html#str)=[init](https://docs.python.org/3/builtins/stdtypes.html#str), n_restarts=[restarts](https://docs.python.org/3/builtins/functions.html#int), random_state=seed
                )
                .fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
                .predict([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)),
            )
            for seed in range(10)
        ]
        print(
            f"{[init](https://docs.python.org/3/builtins/stdtypes.html#str):7s}  {[restarts](https://docs.python.org/3/builtins/functions.html#int):8d}  {min([errors](https://docs.python.org/3/builtins/stdtypes.html#list)):.3f}   {[np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)([errors](https://docs.python.org/3/builtins/stdtypes.html#list)):.3f}   {max([errors](https://docs.python.org/3/builtins/stdtypes.html#list)):.3f}"
        )

```

```
init     restarts   best    mean    worst  (test RMSE over 10 seeds)
tree            1  0.040   0.040   0.040
tree            3  0.040   0.040   0.040
random          1  0.040   0.055   0.093
random          3  0.040   0.044   0.049

```

## Hinges and regions

Each hinge is a line across the square, and $K$ lines in general position cut the plane into $1 + K + K(K-1)/2$ cells. The count of `linear_regions` stays below this bound, because not all pairs of hinges cross inside the square. The error falls as the regions multiply; the figure shows the regions of the model with eight hinges.

The regions of a sum of eight hinges. Every line is a hinge; inside each cell the model is one plane.

```Python
import matplotlib.pyplot as plt

from hingekit import plotting

[box](https://docs.python.org/3/builtins/stdtypes.html#list) = [[-2, 2], [-2, 2]]
print("hinges  bound  regions in the square  test RMSE")
[models](https://docs.python.org/3/builtins/stdtypes.html#dict) = {}
for [k](https://docs.python.org/3/builtins/functions.html#int) in (2, 4, 6, 8):
    [models](https://docs.python.org/3/builtins/stdtypes.html#dict)[[k](https://docs.python.org/3/builtins/functions.html#int)] = [hk.AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor)(
        [k](https://docs.python.org/3/builtins/functions.html#int), n_restarts=2, random_state=0
    ).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    [regions](https://docs.python.org/3/builtins/stdtypes.html#list) = hk.linear_regions([models](https://docs.python.org/3/builtins/stdtypes.html#dict)[[k](https://docs.python.org/3/builtins/functions.html#int)], bounds=[box](https://docs.python.org/3/builtins/stdtypes.html#list))
    print(
        f"{[k](https://docs.python.org/3/builtins/functions.html#int):6d}  {1 + [k](https://docs.python.org/3/builtins/functions.html#int) + [k](https://docs.python.org/3/builtins/functions.html#int) * ([k](https://docs.python.org/3/builtins/functions.html#int) - 1) // 2:5d}  {len([regions](https://docs.python.org/3/builtins/stdtypes.html#list)):21d}  "
        f"{[hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)(f([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), [models](https://docs.python.org/3/builtins/stdtypes.html#dict)[[k](https://docs.python.org/3/builtins/functions.html#int)].predict([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):9.3f}"
    )
with [plotting.style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html#hingekit.plotting.style)():
    [fig](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.html#matplotlib.figure.Figure), [ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes) = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(4.4, 3.9), layout="constrained")
    [plotting.plot_regions_2d](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_regions_2d.html#hingekit.plotting.plot_regions_2d)(
        [models](https://docs.python.org/3/builtins/stdtypes.html#dict)[8], [-2, -2], [2, 2], [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)=[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), annotate=False, [ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes)=[ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes)
    )

```

![ch04 sums](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_ch04_sums_001.png)

```
hinges  bound  regions in the square  test RMSE
     2      4                      4      0.114
     4     11                      9      0.059
     6     22                     15      0.049
     8     37                     18      0.035

```

## How many hinges

`select_size` answers the question by cross-validation. The mean error falls up to eight hinges, and the fall from six to eight is larger than the spread over the folds, so both the smallest error and the one-standard-error rule choose eight; the rule would accept a smaller model only if the gain of the larger one were within that spread. `information_criteria` gives a second opinion from the training data alone, and agrees. Since the largest size tried is the one chosen, the next step in practice is to try larger ones.

```Python
[sizes](https://docs.python.org/3/builtins/stdtypes.html#list) = [2, 4, 6, 8]
[cv](https://docs.python.org/3/builtins/stdtypes.html#dict) = hk.select_size(
    lambda [k](https://docs.python.org/3/builtins/functions.html#int): [hk.AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor)(
        [k](https://docs.python.org/3/builtins/functions.html#int), n_restarts=2, random_state=0
    ),
    [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray),
    [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray),
    [sizes](https://docs.python.org/3/builtins/stdtypes.html#list),
    [cv](https://docs.python.org/3/builtins/stdtypes.html#dict)=4,
)
print("hinges  CV RMSE (std)      BIC")
for [k](https://docs.python.org/3/builtins/functions.html#int), [mean](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64), [std](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64) in zip([sizes](https://docs.python.org/3/builtins/stdtypes.html#list), [cv](https://docs.python.org/3/builtins/stdtypes.html#dict)["mean"], [cv](https://docs.python.org/3/builtins/stdtypes.html#dict)["std"], strict=True):
    [bic](https://docs.python.org/3/builtins/functions.html#float) = hk.information_criteria([models](https://docs.python.org/3/builtins/stdtypes.html#dict)[[k](https://docs.python.org/3/builtins/functions.html#int)], [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))["bic"]
    print(f"{[k](https://docs.python.org/3/builtins/functions.html#int):6d}  {[mean](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64):.3f} ({[std](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64):.3f})  {[bic](https://docs.python.org/3/builtins/functions.html#float):8.0f}")
print(
    "smallest error:",
    [cv](https://docs.python.org/3/builtins/stdtypes.html#dict)["best"],
    "hinges;  one-SE rule:",
    [cv](https://docs.python.org/3/builtins/stdtypes.html#dict)["best_one_se"],
    "hinges",
)

```

```
hinges  CV RMSE (std)      BIC
     2  0.129 (0.010)     -4103
     4  0.075 (0.004)     -5129
     6  0.073 (0.007)     -5297
     8  0.060 (0.001)     -5574
smallest error: 8 hinges;  one-SE rule: 8 hinges

```

## A convex relation

When the relation is known to be convex, the max-affine model builds the knowledge in: whatever the noise, its fit is convex. The data are a noisy parabola. The table shows the error against the true curve for a growing number of planes, and for comparison a sum of hinges with the same number of linear pieces, which is free to bend either way. From three planes on, the convex model is the more accurate of the two at every size. The sorted slopes of its planes increase from left to right, which is what convexity means for a piecewise-linear curve.

```Python
[Xc](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [rng.uniform](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html#numpy.random.Generator.uniform)(-2, 2, (150, 1))
[yc](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = 0.5 * [Xc](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0] ** 2 + 0.15 * [rng.normal](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html#numpy.random.Generator.normal)(size=150)
[grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.linspace](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html#numpy.linspace)(-2, 2, 400)[:, None]
print(
    "planes  max-affine  sum of hinges   (RMSE against the true parabola)"
)
for [pieces](https://docs.python.org/3/builtins/functions.html#int) in (2, 3, 4, 6):
    [convex](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.MaxAffineRegressor.html#hingekit.general.MaxAffineRegressor) = [hk.MaxAffineRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.MaxAffineRegressor.html#hingekit.general.MaxAffineRegressor)(n_pieces=[pieces](https://docs.python.org/3/builtins/functions.html#int), random_state=0).fit(
        [Xc](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [yc](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)
    )
    [free](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor) = [hk.AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor)(
        [pieces](https://docs.python.org/3/builtins/functions.html#int) - 1, n_restarts=2, random_state=0
    ).fit([Xc](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [yc](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    print(
        f"{[pieces](https://docs.python.org/3/builtins/functions.html#int):6d}  {[hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)(0.5 * [grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0] ** 2, [convex](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.MaxAffineRegressor.html#hingekit.general.MaxAffineRegressor).predict([grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):10.3f}"
        f"  {[hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)(0.5 * [grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0] ** 2, [free.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor.predict)([grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):13.3f}"
    )
[slopes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.sort](https://numpy.org/doc/stable/reference/generated/numpy.sort.html#numpy.sort)([convex](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.MaxAffineRegressor.html#hingekit.general.MaxAffineRegressor).planes_[:, 0])
print("slopes of the six planes, sorted:", [np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)([slopes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), 2))

```

```
planes  max-affine  sum of hinges   (RMSE against the true parabola)
     2       0.153          0.153
     3       0.077          0.153
     4       0.052          0.073
     6       0.031          0.051
slopes of the six planes, sorted: [-1.97 -1.18 -0.74 -0.05  0.95  1.7 ]

```

## Two outputs with one set of hinges

Both outputs bend along the line $x_1 + 0.5x_2 = 0$. A separate model per output places the hinge twice. With clean data, as here, the two positions differ in the third decimal only, so the shared model gains no accuracy. What it gains is structure: one hinge, used by both outputs, and therefore one partition of the input space, in which the local models of the two outputs can be read side by side.

```Python
[bend](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.abs](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0] + 0.5 * [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 1])
[Y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.column_stack](https://numpy.org/doc/stable/reference/generated/numpy.column_stack.html#numpy.column_stack)(
    [[bend](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) + [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 1], 2.0 - 1.5 * [bend](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)]
) + 0.05 * [rng.normal](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html#numpy.random.Generator.normal)(size=(1000, 2))
[shared](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.MultiOutputHingeRegressor.html#hingekit.lattice.MultiOutputHingeRegressor) = [hk.MultiOutputHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.MultiOutputHingeRegressor.html#hingekit.lattice.MultiOutputHingeRegressor)(n_hinges=1, random_state=0).fit(
    [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [Y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)
)
[w](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [shared.hinges_](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0] / [shared.hinges_](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0, 0]
print(f"shared hinge:    x1 {[w](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[1]:+.3f} x2 {[w](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[2]:+.3f} = 0")
for [o](https://docs.python.org/3/builtins/functions.html#int) in range(2):
    [single](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor) = [hk.AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor)(1, random_state=0).fit(
        [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [Y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, [o](https://docs.python.org/3/builtins/functions.html#int)]
    )
    [v](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [single.hinges_](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0] / [single.hinges_](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0, 0]
    print(f"output {[o](https://docs.python.org/3/builtins/functions.html#int) + 1} alone:  x1 {[v](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[1]:+.3f} x2 {[v](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[2]:+.3f} = 0")
[error](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)([np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)(([shared](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.MultiOutputHingeRegressor.html#hingekit.lattice.MultiOutputHingeRegressor).predict([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)) - [Y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)) ** 2, axis=0))
print(
    f"RMSE of the shared model: {[error](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0]:.3f}, {[error](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[1]:.3f} (noise 0.05)"
)
[coef](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [intercept](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [shared.local_models](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.MultiOutputHingeRegressor.html#hingekit.lattice.MultiOutputHingeRegressor.local_models)([np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([[1.0, 1.0]]))
print(
    "local models at (1, 1), one row per output:\n",
    [np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)([coef](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0], 2),
)

```

```
shared hinge:    x1 +0.499 x2 +0.000 = 0
output 1 alone:  x1 +0.500 x2 +0.003 = 0
output 2 alone:  x1 +0.499 x2 -0.001 = 0
RMSE of the shared model: 0.050, 0.048 (noise 0.05)
local models at (1, 1), one row per output:
 [[ 1.    1.5 ]
 [-1.5  -0.75]]

```

**Total running time of the script:** (0 minutes 14.098 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
