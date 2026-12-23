> A sum of eight hinges is fitted to y = sin(x_1),x_2 and then examined with the tools of Chapter 8 of the book: its regions are listed, its extrema and its monotonicity are settled exactly, its sensitivities are summarised, and…

Source: https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html

# Questioning a fitted model: regions, exact answers and the hinges that matter

A sum of eight hinges is fitted to $y = \sin(x_1)\,x_2$ and then examined with the tools of [Chapter 8 of the book](https://complexsystemsintelligence.github.io/hingekit/book/08-reading-and-questioning-a-fitted.html): its regions are listed, its extrema and its monotonicity are settled exactly, its sensitivities are summarised, and its hinges are ranked, pruned and merged.

In the book

This page is the worked example of [Chapter 8 of the book](https://complexsystemsintelligence.github.io/hingekit/book/08-reading-and-questioning-a-fitted.html), *Reading and questioning a fitted model*, which gives the theory, the algorithms and the parameters behind it. The same code and output close the chapter in the [web edition](https://complexsystemsintelligence.github.io/hingekit/book/08-reading-and-questioning-a-fitted.html#worked-example) and in the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf). Every function used below links to its page in the API reference.

## The list of regions

`linear_regions` returns one `Region` per linear piece that meets the box: the inequalities `Ax<=b` of its polyhedron, the plane `coef`, `intercept` that holds in it, a label (the pattern of active hinges) and the number of samples inside. The listing shows the four regions with the most samples, and counts the regions that no sample has visited: their planes are pure extrapolation from the neighbours.

```Python
import numpy as np

import hingekit as hk

[rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.Generator) = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(0)
f = lambda Z: [np.sin](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)(Z[:, 0]) * Z[:, 1]
[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [rng.uniform](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html#numpy.random.Generator.uniform)(-2, 2, (800, 2))
[y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = f([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)) + 0.05 * [rng.normal](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html#numpy.random.Generator.normal)(size=800)
[box](https://docs.python.org/3/builtins/stdtypes.html#list) = [[-2, 2], [-2, 2]]
[model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor) = [hk.AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor)(8, random_state=0).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))

[regions](https://docs.python.org/3/builtins/stdtypes.html#list) = hk.linear_regions([model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [bounds](https://docs.python.org/3/builtins/stdtypes.html#list)=[box](https://docs.python.org/3/builtins/stdtypes.html#list))
print(
    len([regions](https://docs.python.org/3/builtins/stdtypes.html#list)),
    "regions in the box;",
    sum([r.n_samples](https://docs.python.org/3/builtins/functions.html#int) == 0 for [r](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.Region.html#hingekit.analysis.Region) in [regions](https://docs.python.org/3/builtins/stdtypes.html#list)),
    "without samples",
)
print("samples   plane (x1, x2, 1)            active hinges")
for [r](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.Region.html#hingekit.analysis.Region) in sorted([regions](https://docs.python.org/3/builtins/stdtypes.html#list), key=lambda [r](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.Region.html#hingekit.analysis.Region): -[r.n_samples](https://docs.python.org/3/builtins/functions.html#int))[:4]:
    print(
        f"{[r.n_samples](https://docs.python.org/3/builtins/functions.html#int):7d}   {[r.coef](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0]:+.2f} {[r.coef](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[1]:+.2f} {[r.intercept](https://docs.python.org/3/builtins/functions.html#float):+.2f}          {[r.label](https://docs.python.org/3/builtins/stdtypes.html#tuple)}"
    )
[first](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.Region.html#hingekit.analysis.Region) = max([regions](https://docs.python.org/3/builtins/stdtypes.html#list), key=lambda [r](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.Region.html#hingekit.analysis.Region): [r.n_samples](https://docs.python.org/3/builtins/functions.html#int))
[inside](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[first](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.Region.html#hingekit.analysis.Region).contains([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))]
print(
    f"the largest region: A has shape {[first.A.shape](https://docs.python.org/3/builtins/stdtypes.html#tuple)}; contains() finds {len([inside](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))} samples in it"
)

```

```
28 regions in the box; 1 without samples
samples   plane (x1, x2, 1)            active hinges
    176   -0.02 +0.97 +0.03          (1, 1, 1, 0, 0, 0, 0, 0)
    158   -0.01 -0.98 -0.01          (0, 0, 0, 1, 1, 1, 1, 1)
     50   +0.72 +0.68 -0.49          (1, 1, 1, 0, 0, 1, 0, 0)
     47   -0.83 -0.63 -0.51          (0, 1, 0, 1, 1, 1, 1, 1)
the largest region: A has shape (8, 2); contains() finds 176 samples in it

```

## Exact extrema against sampling

The usual way to find the largest value of a model is to evaluate it at many random points. On a piecewise-linear model the answer can be computed: one linear programme per region. The listing compares the two. Sampling approaches the exact value from below and never certifies it; the exact method returns the value, the point, and with it a guarantee. The Lipschitz constant, the steepest slope of the model anywhere in the box, is read from the same list; it is a little above that of the true function, because a few small regions near the corners have steep planes.

```Python
[exact](https://docs.python.org/3/builtins/stdtypes.html#dict) = hk.extrema([model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [box](https://docs.python.org/3/builtins/stdtypes.html#list))
print(
    f"exact maximum {[exact](https://docs.python.org/3/builtins/stdtypes.html#dict)['max']:.4f} at {[np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)([exact](https://docs.python.org/3/builtins/stdtypes.html#dict)['argmax'], 3)}"
    f"   exact minimum {[exact](https://docs.python.org/3/builtins/stdtypes.html#dict)['min']:.4f} at {[np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)([exact](https://docs.python.org/3/builtins/stdtypes.html#dict)['argmin'], 3)}"
)
for [n](https://docs.python.org/3/builtins/functions.html#int) in (100, 10_000, 1_000_000):
    [sample](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [rng.uniform](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html#numpy.random.Generator.uniform)(-2, 2, ([n](https://docs.python.org/3/builtins/functions.html#int), 2))
    print(
        f"largest of {[n](https://docs.python.org/3/builtins/functions.html#int):9,d} random evaluations: {[model.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor.predict)([sample](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)).max():.4f}"
    )
print(
    f"Lipschitz constant on the box: {hk.lipschitz_constant([regions](https://docs.python.org/3/builtins/stdtypes.html#list)):.3f}"
    "   (true function: 2.000, at x1 = 0 and x2 = 2)"
)

```

```
exact maximum 1.9596 at [-2. -2.]   exact minimum -2.0551 at [-1.7  2. ]
largest of       100 random evaluations: 1.6456
largest of    10,000 random evaluations: 1.9592
largest of 1,000,000 random evaluations: 1.9593
Lipschitz constant on the box: 2.237   (true function: 2.000, at x1 = 0 and x2 = 2)

```

## A proof of monotonicity, and a counterexample

The true function increases in $x_2$ where $\sin(x_1) > 0$. `verify_monotone` checks the sign of the coefficient in every region of a box. On the right half of the square the model is proven monotone. On the whole square it is not, and the report gives the most negative coefficient, which is the size of the violation.

```Python
for [label](https://docs.python.org/3/builtins/stdtypes.html#str), [bounds](https://docs.python.org/3/builtins/stdtypes.html#list) in (
    ("x1 in [0.5, 2]", [[0.5, 2], [-2, 2]]),
    ("whole square", [box](https://docs.python.org/3/builtins/stdtypes.html#list)),
):
    [report](https://docs.python.org/3/builtins/stdtypes.html#dict) = hk.verify_monotone([model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), feature=1, [bounds](https://docs.python.org/3/builtins/stdtypes.html#list)=[bounds](https://docs.python.org/3/builtins/stdtypes.html#list))
    print(
        f"{[label](https://docs.python.org/3/builtins/stdtypes.html#str):15s} increasing in x2: {[report](https://docs.python.org/3/builtins/stdtypes.html#dict)['local']!s:5}  smallest coefficient "
        f"{[report](https://docs.python.org/3/builtins/stdtypes.html#dict)['worst_coefficient']:+.3f}"
    )

```

```
x1 in [0.5, 2]  increasing in x2: True   smallest coefficient +0.149
whole square    increasing in x2: False  smallest coefficient -1.373

```

## Sensitivities

The local coefficient of an input is the sensitivity of the output at that point. `local_sensitivity` summarises its distribution over the data. Both inputs have a mean sensitivity near zero and a wide range with both signs: their effect reverses across the square, which a single importance number would hide. `feature_importance` gives that number for completeness.

```Python
[sens](https://docs.python.org/3/builtins/stdtypes.html#dict) = hk.local_sensitivity([model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print("input   mean     min     max    share positive")
for [j](https://docs.python.org/3/builtins/functions.html#int), [name](https://docs.python.org/3/builtins/stdtypes.html#str) in enumerate(("x1", "x2")):
    print(
        f"{[name](https://docs.python.org/3/builtins/stdtypes.html#str):5s}  {[sens](https://docs.python.org/3/builtins/stdtypes.html#dict)['mean'][[j](https://docs.python.org/3/builtins/functions.html#int)]:+.2f}   {[sens](https://docs.python.org/3/builtins/stdtypes.html#dict)['min'][[j](https://docs.python.org/3/builtins/functions.html#int)]:+.2f}   {[sens](https://docs.python.org/3/builtins/stdtypes.html#dict)['max'][[j](https://docs.python.org/3/builtins/functions.html#int)]:+.2f}"
        f"   {[sens](https://docs.python.org/3/builtins/stdtypes.html#dict)['share_positive'][[j](https://docs.python.org/3/builtins/functions.html#int)]:.2f}"
    )
print("importance:", [np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)(hk.feature_importance([model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), 2))

```

```
input   mean     min     max    share positive
x1     +0.00   -2.24   +2.21   0.30
x2     +0.05   -1.37   +1.21   0.54
importance: [0.49 0.51]

```

## Ranking, pruning and merging the hinges

`rank_hinges` orders the hinges by the share of the output variance each explains once the earlier ones are in the model. `prune_hinges` keeps the leading ones and refits the weights. The two leading hinges explain more than nine tenths of the variance, and the model built from them alone has the right shape. The table shows that accuracy is another matter: every reduction costs, and going from eight hinges to six doubles the test error. The ranking tells which hinges carry the shape of the model; the table tells what a smaller model costs. `merge_hinges` removes near-duplicates by similarity instead of by contribution.

Error reduction ratios of the eight hinges in the order of their selection.

```Python
import matplotlib.pyplot as plt

from hingekit import plotting

[X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [rng.uniform](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html#numpy.random.Generator.uniform)(-2, 2, (4000, 2))
[ranking](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ols.OLSResult.html#hingekit.ols.OLSResult) = hk.rank_hinges([model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print(
    "order of the hinges:",
    [ranking.order](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray),
    "  error reduction ratios:",
    [np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)([ranking.err](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), 3),
)
print("\nhinges kept  test RMSE")
for [keep](https://docs.python.org/3/builtins/functions.html#int) in (8, 6, 4, 3, 2):
    [small](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor) = hk.prune_hinges([model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), n_keep=[keep](https://docs.python.org/3/builtins/functions.html#int))
    print(
        f"{[keep](https://docs.python.org/3/builtins/functions.html#int):11d}  {[hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)(f([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), [small.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor.predict)([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):.3f}"
    )
[merged](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [pairs](https://docs.python.org/3/builtins/stdtypes.html#list) = hk.merge_hinges([model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), threshold=0.8)
[joined](https://docs.python.org/3/builtins/stdtypes.html#str) = ", ".join(
    f"{i} and {[j](https://docs.python.org/3/builtins/functions.html#int)} (similarity {s:.2f})" for i, [j](https://docs.python.org/3/builtins/functions.html#int), s in [pairs](https://docs.python.org/3/builtins/stdtypes.html#list)
)
print(f"\nmerging at similarity 0.8 joins the hinges {[joined](https://docs.python.org/3/builtins/stdtypes.html#str)}:")
print(
    f"{[merged.hinges_.shape](https://docs.python.org/3/builtins/stdtypes.html#tuple)[0]} hinges left, test RMSE "
    f"{[hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)(f([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), [merged.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor.predict)([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):.3f}"
)
with [plotting.style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html#hingekit.plotting.style)():
    [fig](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.html#matplotlib.figure.Figure), [ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes) = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(4.6, 2.7), layout="constrained")
    [plotting.plot_error_reduction](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_error_reduction.html#hingekit.plotting.plot_error_reduction)([ranking](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ols.OLSResult.html#hingekit.ols.OLSResult), [ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes)=[ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes))

```

![ch08 reading](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_ch08_reading_001.png)

```
order of the hinges: [4 6 3 7 2 1 5 0]   error reduction ratios: [0.71 0.22 0.04 0.01 0.01 0.   0.01 0.  ]

hinges kept  test RMSE
          8  0.041
          6  0.087
          4  0.130
          3  0.152
          2  0.237

merging at similarity 0.8 joins the hinges 0 and 3 (similarity 0.87), 1 and 6 (similarity 0.82):
6 hinges left, test RMSE 0.072

```

## The jumps of a tree

A tree is not continuous across the boundaries of its inner nodes. `continuity_gaps` measures the jump at each such boundary on the samples that lie closest to it. The largest jumps of a depth-three tree on these data are several times its average error. A model that is accurate on average can thus change abruptly between two neighbouring operating points, which is the motivation for the soft tree of [Chapter 9 of the book](https://complexsystemsintelligence.github.io/hingekit/book/09-the-model-as-a-fuzzy.html).

```Python
[tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [hk.HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(3, random_state=0).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print(
    f"tree: {len(hk.linear_regions([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)))} linear regions, test RMSE "
    f"{[hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)(f([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), [tree.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):.3f}"
)
for [gap](https://docs.python.org/3/builtins/stdtypes.html#dict) in hk.continuity_gaps([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))[:4]:
    print(
        {
            k: (round(v, 3) if isinstance(v, float) else v)
            for k, v in [gap](https://docs.python.org/3/builtins/stdtypes.html#dict).items()
        }
    )

```

```
tree: 16 linear regions, test RMSE 0.046
{'node': 0, 'max_gap': 0.36, 'mean_gap': 0.077}
{'node': 1, 'max_gap': 0.177, 'mean_gap': 0.047}
{'node': 2, 'max_gap': 0.256, 'mean_gap': 0.079}
{'node': 3, 'max_gap': 0.198, 'mean_gap': 0.085}

```

**Total running time of the script:** (0 minutes 2.022 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
