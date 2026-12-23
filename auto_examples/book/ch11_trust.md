> The tools of Chapter 11 of the book applied to a regression problem whose noise depends on the operating region: prediction intervals with and without the regions, the effect of the calibration size and of the miscoverage level…

Source: https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch11_trust.html

# Intervals and error monitoring on a process model

The tools of [Chapter 11 of the book](https://complexsystemsintelligence.github.io/hingekit/book/11-how-far-to-trust-a.html) applied to a regression problem whose noise depends on the operating region: prediction intervals with and without the regions, the effect of the calibration size and of the miscoverage level, the confidence band of the local planes, and a monitor that finds the region in which a process has changed.

In the book

This page is the worked example of [Chapter 11 of the book](https://complexsystemsintelligence.github.io/hingekit/book/11-how-far-to-trust-a.html), *How far to trust a prediction*, which gives the theory, the algorithms and the parameters behind it. The same code and output close the chapter in the [web edition](https://complexsystemsintelligence.github.io/hingekit/book/11-how-far-to-trust-a.html#worked-example) and in the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf). Every function used below links to its page in the API reference.

## A model whose error differs by region

The output is $y = \sin(x_1)\,x_2$, and the measurement noise is four times larger for positive $x_1$ than for negative. A hinge tree is fitted to 1500 samples; 1500 more are kept for calibration and 2000 for testing. The tree does not know about the noise, but its regions happen to separate the two halves, since its root hinge runs close to $x_1 = 0$.

```Python
import numpy as np

import hingekit as hk

[rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.Generator) = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(0)
[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [rng.uniform](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html#numpy.random.Generator.uniform)(-2, 2, (5000, 2))
[noise](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.where](https://numpy.org/doc/stable/reference/generated/numpy.where.html#numpy.where)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0] > 0, 0.4, 0.1)
[y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.sin](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0]) * [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 1] + [noise](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) * [rng.normal](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html#numpy.random.Generator.normal)(size=5000)
[fit](https://docs.python.org/3/builtins/functions.html#slice), [cal](https://docs.python.org/3/builtins/functions.html#slice), [test](https://docs.python.org/3/builtins/functions.html#slice) = slice(0, 1500), slice(1500, 3000), slice(3000, 5000)
[tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [hk.HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(2, random_state=0).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[fit](https://docs.python.org/3/builtins/functions.html#slice)], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[fit](https://docs.python.org/3/builtins/functions.html#slice)])
[ids](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = hk.region_ids([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)])
[residual](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)] - [tree.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)])
print("region  samples  share with x1 > 0  RMSE")
for [key](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.str_) in [np.unique](https://numpy.org/doc/stable/reference/generated/numpy.unique.html#numpy.unique)([ids](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)):
    [part](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [ids](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) == [key](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.str_)
    print(
        f"{[key](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.str_):>6s}  {[part](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray).sum():7d}  {[np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)][[part](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), 0] > 0):17.2f}  "
        f"{[np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)([np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)([residual](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[part](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)] ** 2)):.3f}"
    )

```

```
region  samples  share with x1 > 0  RMSE
   3:0      240               0.73  0.381
   3:1      173               0.10  0.175
   4:0      205               0.99  0.419
   4:1      407               1.00  0.410
   5:0      472               0.00  0.117
   5:1      149               0.01  0.159
   6:0      191               0.93  0.388
   6:1      163               0.27  0.228

```

## Intervals with one width and with a width per region

`ConformalIntervals` is calibrated on the held-out set. With `by_region=False` one half-width serves all predictions; it gives the right coverage overall, but covers the quiet half almost always and the noisy half too rarely. With `by_region=True` each region has its own width, and the coverage is close to the nominal ninety per cent on both halves.

Prediction intervals along a cut at $x_2 = 1$, with one width (left) and with a width per region (right).

```Python
import matplotlib.pyplot as plt

from hingekit import plotting

[quiet](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [loud](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice), 0] < 0, [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice), 0] > 0
[intervals](https://docs.python.org/3/builtins/stdtypes.html#dict) = {}
print(
    "calibration   mean width quiet / noisy   coverage quiet / noisy / all"
)
for [label](https://docs.python.org/3/builtins/stdtypes.html#str), [by_region](https://docs.python.org/3/builtins/functions.html#bool) in (("one width", False), ("by region", True)):
    [ci](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html#hingekit.uncertainty.ConformalIntervals) = [hk.ConformalIntervals](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html#hingekit.uncertainty.ConformalIntervals)(
        [tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [alpha](https://docs.python.org/3/builtins/functions.html#float)=0.1, [by_region](https://docs.python.org/3/builtins/functions.html#bool)=[by_region](https://docs.python.org/3/builtins/functions.html#bool)
    ).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[cal](https://docs.python.org/3/builtins/functions.html#slice)], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[cal](https://docs.python.org/3/builtins/functions.html#slice)])
    [intervals](https://docs.python.org/3/builtins/stdtypes.html#dict)[[label](https://docs.python.org/3/builtins/stdtypes.html#str)] = [ci](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html#hingekit.uncertainty.ConformalIntervals)
    [_](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [low](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [high](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [ci.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html#hingekit.uncertainty.ConformalIntervals.predict)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)])
    [inside](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = ([y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)] >= [low](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)) & ([y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)] <= [high](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    [width](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [ci.widths](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html#hingekit.uncertainty.ConformalIntervals.widths)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)])
    print(
        f"{[label](https://docs.python.org/3/builtins/stdtypes.html#str):12s}  {[width](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[quiet](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)].mean():10.2f} / {[width](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[loud](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)].mean():.2f}      "
        f"{[inside](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[quiet](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)].mean():.3f} / {[inside](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[loud](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)].mean():.3f} / {[inside](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray).mean():.3f}"
    )
print(
    "widths by region:",
    {
        k: round(v, 2)
        for k, v in [intervals](https://docs.python.org/3/builtins/stdtypes.html#dict)["by region"].region_width_.items()
    },
)
[cut](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.column_stack](https://numpy.org/doc/stable/reference/generated/numpy.column_stack.html#numpy.column_stack)([[np.linspace](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html#numpy.linspace)(-2, 2, 300), [np.ones](https://numpy.org/doc/stable/reference/generated/numpy.ones.html#numpy.ones)(300)])
[near](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.abs](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice), 1] - 1.0) < 0.15
with [plotting.style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html#hingekit.plotting.style)():
    [fig](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.html#matplotlib.figure.Figure), [axes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(
        1, 2, figsize=(7.2, 2.8), sharey=True, layout="constrained"
    )
    for [ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes), ([label](https://docs.python.org/3/builtins/stdtypes.html#str), [ci](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html#hingekit.uncertainty.ConformalIntervals)) in zip([axes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [intervals](https://docs.python.org/3/builtins/stdtypes.html#dict).items(), strict=True):
        [centre](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [low](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [high](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [ci.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html#hingekit.uncertainty.ConformalIntervals.predict)([cut](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
        [plotting.plot_intervals](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_intervals.html#hingekit.plotting.plot_intervals)(
            [cut](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0], [centre](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [low](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [high](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes)=[ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes), x_label="x1"
        )
        [ax.scatter](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.scatter.html#matplotlib.axes.Axes.scatter)(
            [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)][[near](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), 0],
            [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)][[near](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)],
            s=5,
            color=[plotting.REFERENCE](https://docs.python.org/3/builtins/stdtypes.html#str),
            linewidths=0,
        )
        [ax.set_title](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_title.html#matplotlib.axes.Axes.set_title)([label](https://docs.python.org/3/builtins/stdtypes.html#str), fontsize=9)
    [axes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[1].set_ylabel("")

```

![one width, by region](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_ch11_trust_001.png)

```
calibration   mean width quiet / noisy   coverage quiet / noisy / all
one width           0.51 / 0.51      1.000 / 0.789 / 0.892
by region           0.28 / 0.66      0.919 / 0.893 / 0.905
widths by region: {'3:0': 0.59, '3:1': 0.27, '4:0': 0.72, '4:1': 0.67, '5:0': 0.19, '5:1': 0.23, '6:0': 0.73, '6:1': 0.49}

```

## The miscoverage level and the size of the calibration set

The level `alpha` is the share of observations allowed outside the interval. The first table shows that the achieved coverage follows the requested one. The second varies the calibration set. The guarantee of conformal prediction holds on average over calibration sets of any size, but a single small set gives a noisy width: with 50 samples the coverage of this particular set is well below ninety per cent. With `min_region=30` a region with fewer calibration samples falls back on the common width, so the number of regions with their own width grows with the data; a few hundred samples are needed before all eight regions are calibrated on their own.

```Python
print("alpha  requested  achieved  mean half-width")
for [alpha](https://docs.python.org/3/builtins/functions.html#float) in (0.2, 0.1, 0.05, 0.01):
    [ci](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html#hingekit.uncertainty.ConformalIntervals) = [hk.ConformalIntervals](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html#hingekit.uncertainty.ConformalIntervals)([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [alpha](https://docs.python.org/3/builtins/functions.html#float)=[alpha](https://docs.python.org/3/builtins/functions.html#float)).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[cal](https://docs.python.org/3/builtins/functions.html#slice)], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[cal](https://docs.python.org/3/builtins/functions.html#slice)])
    print(
        f"{[alpha](https://docs.python.org/3/builtins/functions.html#float):5.2f}  {1 - [alpha](https://docs.python.org/3/builtins/functions.html#float):9.2f}  {[ci.coverage](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html#hingekit.uncertainty.ConformalIntervals.coverage)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)]):8.3f}  "
        f"{[ci.widths](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html#hingekit.uncertainty.ConformalIntervals.widths)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)]).mean():15.2f}"
    )
print(
    "\ncalibration samples  regions with own width  achieved coverage"
)
for [n](https://docs.python.org/3/builtins/functions.html#int) in (50, 150, 500, 1500):
    [ci](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html#hingekit.uncertainty.ConformalIntervals) = [hk.ConformalIntervals](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html#hingekit.uncertainty.ConformalIntervals)([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [alpha](https://docs.python.org/3/builtins/functions.html#float)=0.1).fit(
        [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[1500 : 1500 + [n](https://docs.python.org/3/builtins/functions.html#int)], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[1500 : 1500 + [n](https://docs.python.org/3/builtins/functions.html#int)]
    )
    print(
        f"{[n](https://docs.python.org/3/builtins/functions.html#int):19d}  {len([ci.region_width_](https://docs.python.org/3/builtins/stdtypes.html#dict)):22d}  {[ci.coverage](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html#hingekit.uncertainty.ConformalIntervals.coverage)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)]):17.3f}"
    )

```

```
alpha  requested  achieved  mean half-width
 0.20       0.80     0.790             0.34
 0.10       0.90     0.905             0.48
 0.05       0.95     0.949             0.57
 0.01       0.99     0.993             0.86

calibration samples  regions with own width  achieved coverage
                 50                       0              0.811
                150                       1              0.870
                500                       8              0.920
               1500                       8              0.905

```

## How well the planes are known

`local_confidence_band` gives the classical confidence band of the local plane at a point. It is several to ten times narrower than the prediction interval: with hundreds of samples per region the planes are well determined, and what remains is noise. The band is wider at the corner of the square than in its interior, and wider when the model was fitted to a fifth of the data.

```Python
[points](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([[-1.0, 0.0], [-1.9, 1.9], [1.0, 0.0], [1.9, -1.9]])
[band](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = hk.local_confidence_band([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[fit](https://docs.python.org/3/builtins/functions.html#slice)], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[fit](https://docs.python.org/3/builtins/functions.html#slice)], [points](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[small](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [hk.HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(2, random_state=0).fit(
    [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:300], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:300]
)
[band_small](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = hk.local_confidence_band([small](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:300], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:300], [points](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[half](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [intervals](https://docs.python.org/3/builtins/stdtypes.html#dict)["by region"].widths([points](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print(
    "point           band, 1500 samples  band, 300 samples  prediction half-width"
)
for [p](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [b](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64), [bs](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64), [w](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64) in zip([points](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [band](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [band_small](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [half](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), strict=True):
    print(f"{[p](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)!s:14s}  {[b](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64):18.3f}  {[bs](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64):17.3f}  {[w](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64):21.2f}")

```

```
point           band, 1500 samples  band, 300 samples  prediction half-width
[-1.  0.]                    0.019              0.037                   0.19
[-1.9  1.9]                  0.028              0.073                   0.19
[1. 0.]                      0.102              0.173                   0.72
[ 1.9 -1.9]                  0.103              0.224                   0.67

```

## Monitoring the error by region

In use, the process changes in one corner of the operating range: for $x_1 < 0$ and $x_2 > 0$ the output shifts by 0.3. The overall error grows too little to raise an alarm at the threshold of 1.5. `PerformanceMonitor.check` compares region by region and flags the regions that contain the change.

On a stream, `update` runs the Page-Hinkley test. Its two parameters trade speed against false alarms: `delta` is the increase of the error that is tolerated, `threshold` the evidence required. The change here affects a quarter of the samples, and the default setting is too tolerant to see it. A smaller `delta` detects it after a few dozen samples. Lowering both goes too far: the alarm is raised during the unchanged part of the stream.

```Python
[monitor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.PerformanceMonitor.html#hingekit.uncertainty.PerformanceMonitor) = [hk.PerformanceMonitor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.PerformanceMonitor.html#hingekit.uncertainty.PerformanceMonitor)([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), ratio_threshold=1.5).fit(
    [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[cal](https://docs.python.org/3/builtins/functions.html#slice)], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[cal](https://docs.python.org/3/builtins/functions.html#slice)]
)
[shift](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = 0.3 * (([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice), 0] < 0) & ([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice), 1] > 0))
[report](https://docs.python.org/3/builtins/stdtypes.html#dict) = [monitor.check](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.PerformanceMonitor.html#hingekit.uncertainty.PerformanceMonitor.check)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)] + [shift](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print(
    f"overall: RMSE {[report](https://docs.python.org/3/builtins/stdtypes.html#dict)['reference_rmse']:.3f} -> {[report](https://docs.python.org/3/builtins/stdtypes.html#dict)['rmse']:.3f} "
    f"(ratio {[report](https://docs.python.org/3/builtins/stdtypes.html#dict)['ratio']:.2f}), alarm: {[report](https://docs.python.org/3/builtins/stdtypes.html#dict)['degraded']}"
)
print("region  samples  reference  now    ratio  flag")
for [row](https://docs.python.org/3/builtins/stdtypes.html#dict) in [report](https://docs.python.org/3/builtins/stdtypes.html#dict)["regions"]:
    print(
        f"{[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['region']:>6s}  {[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['n_samples']:7d}  {[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['reference_rmse']:9.3f}  "
        f"{[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['rmse']:.3f}  {[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['ratio']:5.2f}  {'yes' if [row](https://docs.python.org/3/builtins/stdtypes.html#dict)['flag'] else ''}"
    )
print(
    "\nPage-Hinkley test on the stream: 500 unchanged samples, then the changed process"
)
print("delta  threshold  false alarm  alarm after the change")
for [delta](https://docs.python.org/3/builtins/functions.html#float), [threshold](https://docs.python.org/3/builtins/functions.html#float) in ((0.5, 25.0), (0.2, 25.0), (0.1, 15.0)):
    [stream](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.PerformanceMonitor.html#hingekit.uncertainty.PerformanceMonitor) = [hk.PerformanceMonitor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.PerformanceMonitor.html#hingekit.uncertainty.PerformanceMonitor)(
        [tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [delta](https://docs.python.org/3/builtins/functions.html#float)=[delta](https://docs.python.org/3/builtins/functions.html#float), [threshold](https://docs.python.org/3/builtins/functions.html#float)=[threshold](https://docs.python.org/3/builtins/functions.html#float)
    ).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[cal](https://docs.python.org/3/builtins/functions.html#slice)], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[cal](https://docs.python.org/3/builtins/functions.html#slice)])
    [stream.update](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.PerformanceMonitor.html#hingekit.uncertainty.PerformanceMonitor.update)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[cal](https://docs.python.org/3/builtins/functions.html#slice)][:500], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[cal](https://docs.python.org/3/builtins/functions.html#slice)][:500])
    [false_alarm](https://docs.python.org/3/builtins/functions.html#bool) = [stream.alarm_at_](https://docs.python.org/3/builtins/functions.html#int) is not None
    [stream.update](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.PerformanceMonitor.html#hingekit.uncertainty.PerformanceMonitor.update)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)] + [shift](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    if [false_alarm](https://docs.python.org/3/builtins/functions.html#bool):
        [after](https://docs.python.org/3/builtins/stdtypes.html#str) = "(alarm was already raised)"
    elif [stream.alarm_at_](https://docs.python.org/3/builtins/functions.html#int) is None:
        [after](https://docs.python.org/3/builtins/stdtypes.html#str) = "none in 2000 samples"
    else:
        [after](https://docs.python.org/3/builtins/stdtypes.html#str) = f"{[stream.alarm_at_](https://docs.python.org/3/builtins/functions.html#int) - 500} samples"
    print(
        f"{[delta](https://docs.python.org/3/builtins/functions.html#float):5.1f}  {[threshold](https://docs.python.org/3/builtins/functions.html#float):9.0f}  {[false_alarm](https://docs.python.org/3/builtins/functions.html#bool)!s:11}  {[after](https://docs.python.org/3/builtins/stdtypes.html#str)}"
    )

```

```
overall: RMSE 0.303 -> 0.347 (ratio 1.15), alarm: False
region  samples  reference  now    ratio  flag
   3:0      240      0.359  0.381   1.06
   3:1      173      0.171  0.175   1.02
   4:0      205      0.413  0.419   1.01
   4:1      407      0.391  0.410   1.05
   5:0      472      0.107  0.253   2.36  yes
   5:1      149      0.134  0.327   2.45  yes
   6:0      191      0.405  0.401   0.99
   6:1      163      0.293  0.351   1.20

Page-Hinkley test on the stream: 500 unchanged samples, then the changed process
delta  threshold  false alarm  alarm after the change
  0.5         25  False        none in 2000 samples
  0.2         25  False        71 samples
  0.1         15  True         (alarm was already raised)

```

**Total running time of the script:** (0 minutes 1.454 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
