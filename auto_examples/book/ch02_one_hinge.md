> One hinge in two inputs is identified from noisy data with every method of Chapter 2 of the book.

Source: https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch02_one_hinge.html

# Finding one hinge, step by step

One hinge in two inputs is identified from noisy data with every method of [Chapter 2 of the book](https://complexsystemsintelligence.github.io/hingekit/book/02-finding-one-hinge.html). The example shows what the functions return, how the fuzzy memberships look, what the parameters of the clustering change, and how far the local methods are from the proven optimum.

In the book

This page is the worked example of [Chapter 2 of the book](https://complexsystemsintelligence.github.io/hingekit/book/02-finding-one-hinge.html), *Finding one hinge*, which gives the theory, the algorithms and the parameters behind it. The same code and output close the chapter in the [web edition](https://complexsystemsintelligence.github.io/hingekit/book/02-finding-one-hinge.html#worked-example) and in the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf). Every function used below links to its page in the API reference.

## The data

The true function is the maximum of two planes, $y = \max(x_1 + 0.5x_2,\,
-0.8x_1 + x_2 + 0.6)$. The two planes are equal on the line $1.8x_1 - 0.5x_2 - 0.6 = 0$, which is the hinge. Noise with a standard deviation of 0.1 is added to 400 samples.

```Python
import time

import numpy as np

import hingekit as hk

[rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.Generator) = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(0)
[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [rng.uniform](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html#numpy.random.Generator.uniform)(-2, 2, (400, 2))
[truth](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)(
    [[1.0, 0.5, 0.0], [-0.8, 1.0, 0.6]]
)  # rows: planes, intercept last
[y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = ([np.c_](https://numpy.org/doc/stable/reference/generated/numpy.c_.html#numpy.c_)[[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [np.ones](https://numpy.org/doc/stable/reference/generated/numpy.ones.html#numpy.ones)(400)] @ [truth.T](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)).max(axis=1) + 0.1 * [rng.normal](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html#numpy.random.Generator.normal)(
    size=400
)
print([X.shape](https://docs.python.org/3/builtins/stdtypes.html#tuple), [y.shape](https://docs.python.org/3/builtins/stdtypes.html#tuple))

```

```
(400, 2) (400,)

```

## The default method and what it returns

`fit_hinge` runs the constrained fuzzy clustering. It returns a `HingeFit`: the hinge itself with its two planes and its kind, the memberships, the sum of squared errors, and diagnostics of the iteration. The planes are recovered to two decimals, the kind is found to be a maximum, and the error equals the noise level. The difference of the two planes, scaled, is the equation of the hinge.

```Python
[fit](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeFit.html#hingekit.hinge.HingeFit) = hk.fit_hinge([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), random_state=0)
[np.set_printoptions](https://numpy.org/doc/stable/reference/generated/numpy.set_printoptions.html#numpy.set_printoptions)(precision=3, suppress=True)
print("kind:", [fit.hinge.kind](https://docs.python.org/3/builtins/stdtypes.html#str))
print("planes (x1, x2, 1):\n", [fit.hinge.theta](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print(
    f"RMSE {[fit](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeFit.html#hingekit.hinge.HingeFit).rmse:.3f}   iterations {[fit.n_iter](https://docs.python.org/3/builtins/functions.html#int)}   converged {[fit.converged](https://docs.python.org/3/builtins/functions.html#bool)}"
    f"   condition {[fit.condition](https://docs.python.org/3/builtins/functions.html#float):.2f}"
)
[d](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [fit.hinge.theta](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0] - [fit.hinge.theta](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[1]
print(
    f"hinge: x1 {[d](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[1] / [d](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0]:+.2f} x2 {[d](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[2] / [d](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0]:+.2f} = 0   "
    "(true: x1 -0.28 x2 -0.33 = 0)"
)
print(
    "prediction at (0, 0) and (1, 1):",
    [fit.hinge](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeFunction.html#hingekit.hinge.HingeFunction)([np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([[0.0, 0.0], [1.0, 1.0]])),
)

```

```
kind: max
planes (x1, x2, 1):
 [[ 1.     0.499 -0.009]
 [-0.791  0.998  0.605]]
RMSE 0.093   iterations 10   converged True   condition 0.99
hinge: x1 -0.28 x2 -0.34 = 0   (true: x1 -0.28 x2 -0.33 = 0)
prediction at (0, 0) and (1, 1): [0.605 1.489]

```

## The memberships and the fuzziness

The column `membership[:,0]` is the degree to which a sample belongs to the first plane. Far from the hinge it is zero or one; close to the hinge the sample is shared. The exponent `m` sets the width of the shared band: the figure plots the membership against the signed distance of the sample from the hinge for three values. With `m` near one the split is almost crisp, and the method behaves like the hinge-finding algorithm; with a large `m` every sample contributes to both planes and the planes are pulled together.

Membership in the first plane against the distance from the hinge, for three values of the fuzziness. Each dot is a sample.

```Python
import matplotlib.pyplot as plt

from hingekit import plotting

with [plotting.style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html#hingekit.plotting.style)():
    [fig](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.html#matplotlib.figure.Figure), [axes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(
        1, 3, figsize=(7.2, 2.4), sharey=True, layout="constrained"
    )
    for [ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes), [m](https://docs.python.org/3/builtins/functions.html#float) in zip([axes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), (1.3, 2.0, 4.0), strict=True):
        [f](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeFit.html#hingekit.hinge.HingeFit) = hk.fit_hinge([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [m](https://docs.python.org/3/builtins/functions.html#float)=[m](https://docs.python.org/3/builtins/functions.html#float), refine_steps=0, random_state=0)
        [d](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [f.hinge.theta](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0] - [f.hinge.theta](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[1]
        [distance](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = ([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) @ [d](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:2] + [d](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[2]) / [np.linalg.norm](https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html#numpy.linalg.norm)([d](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:2])
        [ax.scatter](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.scatter.html#matplotlib.axes.Axes.scatter)(
            [distance](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray),
            [f.membership](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0],
            s=5,
            color=[plotting.COLORS](https://docs.python.org/3/builtins/stdtypes.html#tuple)[0],
            linewidths=0,
        )
        [ax.set_title](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_title.html#matplotlib.axes.Axes.set_title)(f"m = {[m](https://docs.python.org/3/builtins/functions.html#float)}", fontsize=9)
        [ax.set_xlabel](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_xlabel.html#matplotlib.axes.Axes.set_xlabel)("signed distance from the hinge")
    [axes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0].set_ylabel("membership in plane 1")

```

![m = 1.3, m = 2.0, m = 4.0](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_ch02_one_hinge_001.png)

## What the parameters change

The data above are easy: every setting finds the hinge. The parameters matter when the problem is hard, so the study uses a second data set with five inputs, 120 samples and four times the noise. Three parameters are varied: the fuzziness `m`, the initial partition `init`, and the number of polishing steps `refine_steps`. Each combination is run from 40 seeds with a single start (`n_init=1`); a run counts as a success when its error is within five per cent of the best error found by an extensive search.

The table has a clear message. Without the polishing steps no run reaches the best error: the clustering locates the hinge, but its planes are fitted with fuzzy weights and are slightly off for the crisp hinge that is finally used. With five polishing steps nearly every run succeeds. The start and the fuzziness matter less; the one visible weakness is a random start combined with an almost crisp clustering (`m=1.3`), which is the setting closest to the classical hinge-finding algorithm.

```Python
[Xh](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [rng.uniform](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html#numpy.random.Generator.uniform)(-2, 2, (120, 5))
[planes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)(
    [[1.0, 0.5, -0.5, 0.3, 0.0, 0.0], [-0.8, 1.0, 0.4, 0.0, 0.5, 0.6]]
)
[yh](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = ([np.c_](https://numpy.org/doc/stable/reference/generated/numpy.c_.html#numpy.c_)[[Xh](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [np.ones](https://numpy.org/doc/stable/reference/generated/numpy.ones.html#numpy.ones)(120)] @ [planes.T](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)).max(
    axis=1
) + 0.4 * [rng.normal](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html#numpy.random.Generator.normal)(size=120)
[best](https://docs.python.org/3/builtins/functions.html#float) = min(
    hk.fit_hinge([Xh](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [yh](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), n_init=10, random_state=seed).rmse
    for seed in range(3)
)
print(f"best RMSE found: {[best](https://docs.python.org/3/builtins/functions.html#float):.3f} (noise 0.4)\n")
print(" m    init     refine   success   mean RMSE")
for [m](https://docs.python.org/3/builtins/functions.html#float) in (1.3, 2.0, 4.0):
    for [init](https://docs.python.org/3/builtins/stdtypes.html#str) in ("gk", "random"):
        for [refine](https://docs.python.org/3/builtins/functions.html#int) in (0, 5):
            [errors](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)(
                [
                    hk.fit_hinge(
                        [Xh](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray),
                        [yh](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray),
                        [m](https://docs.python.org/3/builtins/functions.html#float)=[m](https://docs.python.org/3/builtins/functions.html#float),
                        [init](https://docs.python.org/3/builtins/stdtypes.html#str)=[init](https://docs.python.org/3/builtins/stdtypes.html#str),
                        refine_steps=[refine](https://docs.python.org/3/builtins/functions.html#int),
                        n_init=1,
                        random_state=seed,
                    ).rmse
                    for seed in range(40)
                ]
            )
            print(
                f"{[m](https://docs.python.org/3/builtins/functions.html#float):4.1f}  {[init](https://docs.python.org/3/builtins/stdtypes.html#str):7s}  {[refine](https://docs.python.org/3/builtins/functions.html#int):6d}   {[np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)([errors](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) < 1.05 * [best](https://docs.python.org/3/builtins/functions.html#float)):7.2f}"
                f"   {[errors](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray).mean():9.3f}"
            )

```

```
best RMSE found: 0.373 (noise 0.4)

 m    init     refine   success   mean RMSE
 1.3  gk            0      0.00       0.407
 1.3  gk            5      1.00       0.373
 1.3  random        0      0.00       0.483
 1.3  random        5      0.97       0.384
 2.0  gk            0      0.00       0.404
 2.0  gk            5      1.00       0.373
 2.0  random        0      0.00       0.452
 2.0  random        5      1.00       0.373
 4.0  gk            0      0.00       0.429
 4.0  gk            5      1.00       0.374
 4.0  random        0      0.00       0.459
 4.0  random        5      1.00       0.374

```

## The classical methods

`fit_hinge_classical` runs the hinge-finding algorithm or its damped Newton form. On the first, easy data set both reach the same hinge as the clustering in less time. The clustering costs more because every iteration solves a quadratic programme; that programme is what makes constraints possible ([Chapter 6 of the book](https://complexsystemsintelligence.github.io/hingekit/book/06-telling-the-model-what-is.html)).

```Python
print("method                 RMSE    time, ms")
for [name](https://docs.python.org/3/builtins/stdtypes.html#str), call in (
    ("fuzzy clustering", lambda: hk.fit_hinge([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), random_state=0)),
    (
        "damped Newton",
        lambda: hk.fit_hinge_classical(
            [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), method="newton", random_state=0
        ),
    ),
    (
        "hinge finding",
        lambda: hk.fit_hinge_classical(
            [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), method="hfa", random_state=0
        ),
    ),
):
    [start](https://docs.python.org/3/builtins/functions.html#float) = [time.perf_counter](https://docs.python.org/3/library/time.html#time.perf_counter)()
    for [_](https://docs.python.org/3/builtins/functions.html#int) in range(5):
        [result](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeFit.html#hingekit.hinge.HingeFit) = call()
    print(
        f"{[name](https://docs.python.org/3/builtins/stdtypes.html#str):20s}  {[result](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeFit.html#hingekit.hinge.HingeFit).rmse:.4f}  {1000 * ([time.perf_counter](https://docs.python.org/3/library/time.html#time.perf_counter)() - [start](https://docs.python.org/3/builtins/functions.html#float)) / 5:8.1f}"
    )

```

```
method                 RMSE    time, ms
fuzzy clustering      0.0928      22.4
damped Newton         0.0928      15.7
hinge finding         0.0928       5.7

```

## The proven optimum

On a subsample of 30 points the mixed-integer programme returns the hinge with the smallest possible sum of absolute errors and proves it. The local solution minimises squares, not absolute values, and is within ten per cent of the optimum on the absolute measure. The global method needs less than a second for 30 samples, but its cost grows exponentially with their number, so it serves as a reference, not as a replacement.

```Python
[Xs](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [ys](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:30], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:30]
[start](https://docs.python.org/3/builtins/functions.html#float) = [time.perf_counter](https://docs.python.org/3/library/time.html#time.perf_counter)()
[best_fit](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.globalfit.GlobalHingeFit.html#hingekit.globalfit.GlobalHingeFit) = hk.fit_hinges_global([Xs](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [ys](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), signs=(1.0,), time_limit=60)
[seconds](https://docs.python.org/3/builtins/functions.html#float) = [time.perf_counter](https://docs.python.org/3/library/time.html#time.perf_counter)() - [start](https://docs.python.org/3/builtins/functions.html#float)
[local](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeFit.html#hingekit.hinge.HingeFit) = hk.fit_hinge([Xs](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [ys](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), random_state=0)
print(
    f"global: sum of absolute errors {[best_fit.sae](https://docs.python.org/3/builtins/functions.html#float):.3f}, proven optimal: {[best_fit.optimal](https://docs.python.org/3/builtins/functions.html#bool)},"
    f" {[seconds](https://docs.python.org/3/builtins/functions.html#float):.1f} s"
)
print(
    f"local:  sum of absolute errors {[np.abs](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)([ys](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) - [local.hinge](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeFunction.html#hingekit.hinge.HingeFunction)([Xs](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))).sum():.3f}"
)

```

```
global: sum of absolute errors 1.663, proven optimal: True, 0.4 s
local:  sum of absolute errors 1.804

```

**Total running time of the script:** (0 minutes 10.451 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
