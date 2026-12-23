> Run: python examples/12_uncertainty.py [–plot] Chapter 11 of the book, How far to trust a prediction, explains the method.

Source: https://complexsystemsintelligence.github.io/hingekit/auto_examples/12_uncertainty.html

# How far to trust a prediction: intervals by region and monitoring of the error

Run: python examples/12_uncertainty.py [–plot]

In the book

[Chapter 11 of the book](https://complexsystemsintelligence.github.io/hingekit/book/11-how-far-to-trust-a.html), *How far to trust a prediction*, explains the method. Its worked example, [Intervals and error monitoring on a process model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch11_trust.html#sphx-glr-auto-examples-book-ch11-trust-py), goes through the functions and their parameters step by step.

![12 uncertainty](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_12_uncertainty_001.png)

```
90 % prediction intervals     width left  width right  coverage left  coverage right
  one width                        0.508        0.508          1.000           0.776
  width by region                  0.065        0.656          0.887           0.893

95 % confidence band of the local plane: +-0.003 (left), +-0.027 (right)

Error after the change: 0.362 against 0.274 before; overall alarm: False
  region 0:0: RMSE 0.399 -> 0.414  (x1.0)
  region 0:1: RMSE 0.040 -> 0.302  (x7.5)  FLAGGED
Page-Hinkley alarm after 83 samples of the changed process

```

```Python
from __future__ import annotations

import sys

import numpy as np

import hingekit as hk

# The noise is ten times larger on the right-hand side of the hinge.
[rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.Generator) = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(0)
[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [rng.uniform](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html#numpy.random.Generator.uniform)(-1, 1, (4000, 1))
[y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.abs](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0]) + [np.where](https://numpy.org/doc/stable/reference/generated/numpy.where.html#numpy.where)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0] > 0, 0.4, 0.04) * [rng.normal](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html#numpy.random.Generator.normal)(size=4000)
[fit](https://docs.python.org/3/builtins/functions.html#slice), [cal](https://docs.python.org/3/builtins/functions.html#slice), [test](https://docs.python.org/3/builtins/functions.html#slice) = slice(0, 1500), slice(1500, 3000), slice(3000, 4000)
[tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [hk.HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(max_depth=0, random_state=0).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[fit](https://docs.python.org/3/builtins/functions.html#slice)], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[fit](https://docs.python.org/3/builtins/functions.html#slice)])

# Split conformal prediction: one width for all data, or one per linear region.
[left](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [right](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice), 0] < 0, [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice), 0] > 0
print("90 % prediction intervals     width left  width right  coverage left  coverage right")
for [label](https://docs.python.org/3/builtins/stdtypes.html#str), [by_region](https://docs.python.org/3/builtins/functions.html#bool) in (("one width", False), ("width by region", True)):
    [ci](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html#hingekit.uncertainty.ConformalIntervals) = [hk.ConformalIntervals](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html#hingekit.uncertainty.ConformalIntervals)([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), alpha=0.1, [by_region](https://docs.python.org/3/builtins/functions.html#bool)=[by_region](https://docs.python.org/3/builtins/functions.html#bool)).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[cal](https://docs.python.org/3/builtins/functions.html#slice)], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[cal](https://docs.python.org/3/builtins/functions.html#slice)])
    [w](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [ci.widths](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html#hingekit.uncertainty.ConformalIntervals.widths)([np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([[-0.5], [0.5]]))
    [_](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [low](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [high](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [ci.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html#hingekit.uncertainty.ConformalIntervals.predict)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)])
    [inside](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = ([y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)] >= [low](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)) & ([y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)] <= [high](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    print(f"  {[label](https://docs.python.org/3/builtins/stdtypes.html#str):26s}  {[w](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0]:10.3f}  {[w](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[1]:11.3f}  {[inside](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[left](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)].mean():13.3f}"
          f"  {[inside](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[right](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)].mean():14.3f}")

# Confidence band of the local planes: narrow, because it is about the mean.
[band](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = hk.local_confidence_band([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[fit](https://docs.python.org/3/builtins/functions.html#slice)], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[fit](https://docs.python.org/3/builtins/functions.html#slice)], [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([[-0.5], [0.5]]))
print(f"\n95 % confidence band of the local plane: +-{[band](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0]:.3f} (left), +-{[band](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[1]:.3f} (right)")

# Monitoring the error once labels arrive: the process changes on the left side only.
[monitor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.PerformanceMonitor.html#hingekit.uncertainty.PerformanceMonitor) = [hk.PerformanceMonitor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.PerformanceMonitor.html#hingekit.uncertainty.PerformanceMonitor)([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[cal](https://docs.python.org/3/builtins/functions.html#slice)], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[cal](https://docs.python.org/3/builtins/functions.html#slice)])
[changed](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)] + 0.3 * ([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice), 0] < 0)
[report](https://docs.python.org/3/builtins/stdtypes.html#dict) = [monitor.check](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.PerformanceMonitor.html#hingekit.uncertainty.PerformanceMonitor.check)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)], [changed](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print(f"\nError after the change: {[report](https://docs.python.org/3/builtins/stdtypes.html#dict)['rmse']:.3f} against {[report](https://docs.python.org/3/builtins/stdtypes.html#dict)['reference_rmse']:.3f}"
      f" before; overall alarm: {[report](https://docs.python.org/3/builtins/stdtypes.html#dict)['degraded']}")
for [row](https://docs.python.org/3/builtins/stdtypes.html#dict) in [report](https://docs.python.org/3/builtins/stdtypes.html#dict)["regions"]:
    print(f"  region {[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['region']}: RMSE {[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['reference_rmse']:.3f} -> {[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['rmse']:.3f}"
          f"  (x{[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['ratio']:.1f}){'  FLAGGED' if [row](https://docs.python.org/3/builtins/stdtypes.html#dict)['flag'] else ''}")
[monitor.update](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.PerformanceMonitor.html#hingekit.uncertainty.PerformanceMonitor.update)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[cal](https://docs.python.org/3/builtins/functions.html#slice)][:300], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[cal](https://docs.python.org/3/builtins/functions.html#slice)][:300])
[monitor.update](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.PerformanceMonitor.html#hingekit.uncertainty.PerformanceMonitor.update)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)], [changed](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print(f"Page-Hinkley alarm after {[monitor.alarm_at_](https://docs.python.org/3/builtins/functions.html#int) - 300} samples of the changed process")

if "--plot" in [sys.argv](https://docs.python.org/3/builtins/stdtypes.html#list):
    from hingekit import plotting

    [ci](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html#hingekit.uncertainty.ConformalIntervals) = [hk.ConformalIntervals](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html#hingekit.uncertainty.ConformalIntervals)([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[cal](https://docs.python.org/3/builtins/functions.html#slice)], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[cal](https://docs.python.org/3/builtins/functions.html#slice)])
    [centre](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [low](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [high](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [ci.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html#hingekit.uncertainty.ConformalIntervals.predict)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)])
    with [plotting.style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html#hingekit.plotting.style)():
        [ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes) = [plotting.plot_intervals](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_intervals.html#hingekit.plotting.plot_intervals)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice), 0], [centre](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [low](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [high](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[test](https://docs.python.org/3/builtins/functions.html#slice)])
        [ax.figure.savefig](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.figure.html#matplotlib.axes.Axes.figure)("intervals.png", dpi=150)

```

**Total running time of the script:** (0 minutes 0.293 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
