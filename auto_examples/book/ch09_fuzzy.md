> The fuzzy view of Chapter 9 of the book applied to a tree: the rules and their degrees of fulfilment, the one-input sets behind an oblique gate, the effect of the sharpness, and the comparison of gates in a sum of hinges.

Source: https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch09_fuzzy.html

# From a hinge tree to a rule base and a tree without jumps

The fuzzy view of [Chapter 9 of the book](https://complexsystemsintelligence.github.io/hingekit/book/09-the-model-as-a-fuzzy.html) applied to a tree: the rules and their degrees of fulfilment, the one-input sets behind an oblique gate, the effect of the sharpness, and the comparison of gates in a sum of hinges.

In the book

This page is the worked example of [Chapter 9 of the book](https://complexsystemsintelligence.github.io/hingekit/book/09-the-model-as-a-fuzzy.html), *The model as a fuzzy rule base*, which gives the theory, the algorithms and the parameters behind it. The same code and output close the chapter in the [web edition](https://complexsystemsintelligence.github.io/hingekit/book/09-the-model-as-a-fuzzy.html#worked-example) and in the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf). Every function used below links to its page in the API reference.

## The rule base of a tree

A tree of depth one on $y = \sin(x_1)\,x_2$ has three gates (the root and its two leaf hinges) and four rules, one per plane. `rules` prints them. `rule_memberships` gives the degree to which each rule applies at a point; the degrees sum to one. Where a point lies well inside a region, one rule has all the weight; near a hinge, as at the first of the three points, two rules share it and the prediction is a blend of their planes.

```Python
import numpy as np

import hingekit as hk

[rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.Generator) = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(0)
f = lambda Z: [np.sin](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)(Z[:, 0]) * Z[:, 1]
[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [rng.uniform](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html#numpy.random.Generator.uniform)(-2, 2, (800, 2))
[y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = f([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)) + 0.05 * [rng.normal](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html#numpy.random.Generator.normal)(size=800)
[X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [rng.uniform](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html#numpy.random.Generator.uniform)(-2, 2, (4000, 2))

[tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [hk.HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(1, random_state=0).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[view](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel) = [hk.FuzzyHingeModel.from_tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.from_tree)([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), sharpness=20.0)
for [line](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) in [view.rules](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.rules)(["x1", "x2"]):
    print([line](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:150])
[points](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([[1.5, 1.5], [0.0, 1.0], [-1.5, 1.5]])
[np.set_printoptions](https://numpy.org/doc/stable/reference/generated/numpy.set_printoptions.html#numpy.set_printoptions)(precision=2, suppress=True)
print(
    "\nrule memberships at three points (rows), rules R1..R4 (columns):"
)
print([view.rule_memberships](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.rule_memberships)([points](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)))
print("predictions:", [view.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.predict)([points](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), "  true:", f([points](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)))

```

```
R1: IF (x1 is high (> -0.00912) * x2 is low (< 0.0664)) AND (x1 is low (< -0.0262) * x2 is low (< -0.0969)) THEN y = -1.24*x1 -0.00873*x2 -0.063
R2: IF (x1 is high (> -0.00912) * x2 is low (< 0.0664)) AND (x1 is high (> -0.0262) * x2 is high (> -0.0969)) THEN y = -0.0419*x1 +0.944*x2 +0.0609
R3: IF (x1 is low (< -0.00912) * x2 is high (> 0.0664)) AND (x1 is high (> 0.159) * x2 is high (> 0.0496)) THEN y = +1.34*x1 +0.0488*x2 -0.125
R4: IF (x1 is low (< -0.00912) * x2 is high (> 0.0664)) AND (x1 is low (< 0.159) * x2 is low (< 0.0496)) THEN y = +0.0785*x1 -0.949*x2 +0.125

rule memberships at three points (rows), rules R1..R4 (columns):
[[0.   0.86 0.14 0.  ]
 [0.   0.   1.   0.  ]
 [0.   0.   0.   1.  ]]
predictions: [ 1.49 -0.08 -1.42]   true: [ 1.5  0.  -1.5]

```

## One-input sets behind an oblique gate

The gate of the root is a sigmoid of a weighted sum of both inputs. The interactive-or operator factorises it exactly into one sigmoid per input. `univariate_sets` returns these sets: for each input a centre, a slope, a label and a relevance. The check at the end multiplies the two one-input memberships with the operator and recovers the membership of the gate, to rounding error: the factorisation is an identity, not an approximation.

The one-input sets of the three gates of the tree. Each row is a gate, each panel an input.

```Python
from hingekit import plotting
from hingekit.fuzzy import [interactive_or](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.interactive_or.html#hingekit.fuzzy.interactive_or)

for [item](https://docs.python.org/3/builtins/stdtypes.html#dict) in [view.univariate_sets](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.univariate_sets)(0):
    print(
        {
            k: (round(v, 3) if isinstance(v, float) else v)
            for k, v in [item](https://docs.python.org/3/builtins/stdtypes.html#dict).items()
        }
    )
[sets](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [view.set_memberships](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.set_memberships)(0, [points](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[gate](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [view.gate_memberships](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.gate_memberships)([points](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))[:, 0]
print("one-input memberships:\n", [sets](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print(
    "their interactive-or:",
    [interactive_or](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.interactive_or.html#hingekit.fuzzy.interactive_or)([sets](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0], [sets](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 1]),
    "  gate:",
    [gate](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray),
)
with [plotting.style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html#hingekit.plotting.style)():
    [plotting.plot_memberships](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_memberships.html#hingekit.plotting.plot_memberships)([view](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), feature_names=["x1", "x2"])

```

![ch09 fuzzy](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_ch09_fuzzy_001.png)

```
{'feature': 0, 'center': -0.009, 'label': 'high', 'slope': 12.101, 'relevance': 0.513}
{'feature': 1, 'center': 0.066, 'label': 'low', 'slope': -11.492, 'relevance': 0.487}
one-input memberships:
 [[1.   0.  ]
 [0.53 0.  ]
 [0.   0.  ]]
their interactive-or: [0.86 0.   0.  ]   gate: [0.86 0.   0.  ]

```

## The sharpness

The sharpness sets how wide the transition between two rules is. An infinite sharpness reproduces the crisp tree. A small one blends the rules over a wide band and blurs the model. `fit_sharpness` finds the value that minimises the error, and `refit_consequents` then re-estimates the planes for the blended model. The table follows a tree of depth three through these steps; the last column is the largest change of the prediction between neighbouring points of a fine grid along a line, which measures the jumps.

A cut through the depth-three tree along $x_2 = 0.3$: crisp splits, and soft splits with the fitted sharpness and refitted planes.

```Python
import matplotlib.pyplot as plt

[deep](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [hk.HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(3, random_state=0).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[line](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.column_stack](https://numpy.org/doc/stable/reference/generated/numpy.column_stack.html#numpy.column_stack)([[np.linspace](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html#numpy.linspace)(-2, 2, 4001), [np.full](https://numpy.org/doc/stable/reference/generated/numpy.full.html#numpy.full)(4001, 0.3)])
print(
    "model                               sharpness  test RMSE  largest step"
)
[rows](https://docs.python.org/3/builtins/stdtypes.html#list) = [
    ("crisp tree", [np.inf](https://docs.python.org/3/builtins/functions.html#float)),
    ("soft, sharpness 3", 3.0),
    ("soft, sharpness 10", 10.0),
]
for [label](https://docs.python.org/3/builtins/stdtypes.html#str), [kappa](https://docs.python.org/3/builtins/functions.html#float) in [rows](https://docs.python.org/3/builtins/stdtypes.html#list):
    [soft](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel) = [hk.FuzzyHingeModel.from_tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.from_tree)([deep](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), sharpness=[kappa](https://docs.python.org/3/builtins/functions.html#float))
    print(
        f"{[label](https://docs.python.org/3/builtins/stdtypes.html#str):34s}  {[kappa](https://docs.python.org/3/builtins/functions.html#float):9.0f}  {[hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)(f([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), [soft.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.predict)([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):9.4f}"
        f"  {[np.abs](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)([np.diff](https://numpy.org/doc/stable/reference/generated/numpy.diff.html#numpy.diff)([soft.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.predict)([line](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)))).max():12.4f}"
    )
[soft](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel) = [hk.FuzzyHingeModel.from_tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.from_tree)([deep](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)).fit_sharpness([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print(
    f"{'soft, fitted sharpness':34s}  {[soft.sharpness](https://docs.python.org/3/builtins/functions.html#float):9.0f}  "
    f"{[hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)(f([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), [soft.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.predict)([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):9.4f}"
    f"  {[np.abs](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)([np.diff](https://numpy.org/doc/stable/reference/generated/numpy.diff.html#numpy.diff)([soft.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.predict)([line](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)))).max():12.4f}"
)
[soft.refit_consequents](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.refit_consequents)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print(
    f"{'soft, fitted, planes refitted':34s}  {[soft.sharpness](https://docs.python.org/3/builtins/functions.html#float):9.0f}  "
    f"{[hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)(f([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), [soft.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.predict)([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):9.4f}"
    f"  {[np.abs](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)([np.diff](https://numpy.org/doc/stable/reference/generated/numpy.diff.html#numpy.diff)([soft.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.predict)([line](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)))).max():12.4f}"
)
with [plotting.style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html#hingekit.plotting.style)():
    [fig](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.html#matplotlib.figure.Figure), [ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes) = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(5.4, 2.9), layout="constrained")
    [ax.plot](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.plot.html#matplotlib.axes.Axes.plot)(
        [line](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0],
        f([line](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)),
        color=[plotting.INK](https://docs.python.org/3/builtins/stdtypes.html#str),
        linewidth=0.9,
        linestyle=(0, (4, 2)),
        [label](https://docs.python.org/3/builtins/stdtypes.html#str)="true",
    )
    [ax.plot](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.plot.html#matplotlib.axes.Axes.plot)(
        [line](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0],
        [deep.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([line](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)),
        color=[plotting.COLORS](https://docs.python.org/3/builtins/stdtypes.html#tuple)[1],
        linewidth=1.2,
        [label](https://docs.python.org/3/builtins/stdtypes.html#str)="crisp splits",
    )
    [ax.plot](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.plot.html#matplotlib.axes.Axes.plot)(
        [line](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0],
        [soft.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.predict)([line](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)),
        color=[plotting.COLORS](https://docs.python.org/3/builtins/stdtypes.html#tuple)[0],
        [label](https://docs.python.org/3/builtins/stdtypes.html#str)="soft splits",
    )
    [ax.set_xlabel](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_xlabel.html#matplotlib.axes.Axes.set_xlabel)("x1")
    [ax.set_ylabel](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_ylabel.html#matplotlib.axes.Axes.set_ylabel)("y")
    [ax.legend](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.legend.html#matplotlib.axes.Axes.legend)()

```

![ch09 fuzzy](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_ch09_fuzzy_002.png)

```
model                               sharpness  test RMSE  largest step
crisp tree                                inf     0.0463        0.1204
soft, sharpness 3                           3     0.0709        0.0003
soft, sharpness 10                         10     0.0446        0.0006
soft, fitted sharpness                     26     0.0438        0.0008
soft, fitted, planes refitted              26     0.0424        0.0010

```

## Comparing the gates of a sum of hinges

For a sum of hinges every hinge is a gate. `gate_similarity` compares the gates as fuzzy sets over the data, and `gate_map` places them on a plane so that similar gates lie close. Pairs with a similarity near one do nearly the same work and are candidates for merging.

Map of the eight gates of a sum of hinges by classical multidimensional scaling of their dissimilarities.

```Python
[net](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor) = [hk.AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor)(8, random_state=0).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[gates](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel) = [hk.FuzzyHingeModel.from_additive](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.from_additive)([net](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), sharpness=5.0)
[S](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [gates.gate_similarity](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.gate_similarity)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[pairs](https://docs.python.org/3/builtins/stdtypes.html#list) = [([i](https://docs.python.org/3/builtins/functions.html#int), [j](https://docs.python.org/3/builtins/functions.html#int), [S](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[i](https://docs.python.org/3/builtins/functions.html#int), [j](https://docs.python.org/3/builtins/functions.html#int)]) for [i](https://docs.python.org/3/builtins/functions.html#int) in range(8) for [j](https://docs.python.org/3/builtins/functions.html#int) in range([i](https://docs.python.org/3/builtins/functions.html#int) + 1, 8)]
print("most similar pairs of gates:")
for [i](https://docs.python.org/3/builtins/functions.html#int), [j](https://docs.python.org/3/builtins/functions.html#int), [s](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64) in sorted([pairs](https://docs.python.org/3/builtins/stdtypes.html#list), key=lambda t: -t[2])[:3]:
    print(f"  gates {[i](https://docs.python.org/3/builtins/functions.html#int)} and {[j](https://docs.python.org/3/builtins/functions.html#int)}: similarity {[s](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64):.2f}")
[coords](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [share](https://docs.python.org/3/builtins/functions.html#float) = [gates.gate_map](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.gate_map)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print(
    f"the two coordinates of the map carry {100 * [share](https://docs.python.org/3/builtins/functions.html#float):.0f} per cent of the structure"
)
with [plotting.style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html#hingekit.plotting.style)():
    [fig](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.html#matplotlib.figure.Figure), [ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes) = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(4.4, 3.4), layout="constrained")
    [plotting.plot_gate_map](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_gate_map.html#hingekit.plotting.plot_gate_map)([coords](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes)=[ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes), [share](https://docs.python.org/3/builtins/functions.html#float)=[share](https://docs.python.org/3/builtins/functions.html#float))

```

![ch09 fuzzy](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_ch09_fuzzy_003.png)

```
most similar pairs of gates:
  gates 0 and 3: similarity 0.90
  gates 0 and 2: similarity 0.83
  gates 3 and 4: similarity 0.82
the two coordinates of the map carry 89 per cent of the structure

```

**Total running time of the script:** (0 minutes 1.599 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
