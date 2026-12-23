> A hinge tree is fitted to a noisy surface with four hills and valleys. The example goes through the choices of Chapter 3 of the book in the order in which they come up in practice: how deep, which growth mode, which method for…

Source: https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch03_trees.html

# Growing, reading and pruning a hinge tree

A hinge tree is fitted to a noisy surface with four hills and valleys. The example goes through the choices of [Chapter 3 of the book](https://complexsystemsintelligence.github.io/hingekit/book/03-hinge-trees.html) in the order in which they come up in practice: how deep, which growth mode, which method for the hinges, how to read the result, and how to cut it back.

In the book

This page is the worked example of [Chapter 3 of the book](https://complexsystemsintelligence.github.io/hingekit/book/03-hinge-trees.html), *Hinge trees*, which gives the theory, the algorithms and the parameters behind it. The same code and output close the chapter in the [web edition](https://complexsystemsintelligence.github.io/hingekit/book/03-hinge-trees.html#worked-example) and in the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf). Every function used below links to its page in the API reference.

## The data

The surface is $y = 3\sin(x_1)\sin(x_2)$ on $[-3, 3]^2$ with noise of standard deviation 0.3. One thousand samples are used for fitting, 500 for validation, and the test error is measured against the noise-free surface.

```Python
import time

import numpy as np

import hingekit as hk
from hingekit.datasets import [make_sine_product](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_sine_product.html#hingekit.datasets.make_sine_product)

[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [make_sine_product](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_sine_product.html#hingekit.datasets.make_sine_product)(1500, noise=0.3, random_state=0)
[X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [make_sine_product](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_sine_product.html#hingekit.datasets.make_sine_product)(3000, random_state=1)
[X_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [X_val](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_val](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:1000], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:1000], [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[1000:], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[1000:]

```

## How deep

The depth is the main size parameter. The table grows balanced trees of depth zero (a single hinge) to five. The training error falls with every level. The validation error falls quickly up to depth four and hardly at all after it: the fifth level adds seven leaves and gains almost nothing on new data. From depth four on, the number of leaves stays below $2^{depth}$, because a node is not split when its data show no bend or when its children would be too small.

```Python
print("depth  leaves  train RMSE  validation RMSE  test RMSE")
[trees](https://docs.python.org/3/builtins/stdtypes.html#dict) = {}
for [depth](https://docs.python.org/3/builtins/functions.html#int) in range(6):
    [tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [hk.HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(
        max_depth=[depth](https://docs.python.org/3/builtins/functions.html#int), random_state=0
    ).fit([X_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    [trees](https://docs.python.org/3/builtins/stdtypes.html#dict)[[depth](https://docs.python.org/3/builtins/functions.html#int)] = [tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)
    print(
        f"{[depth](https://docs.python.org/3/builtins/functions.html#int):5d}  {[tree.n_leaves_](https://docs.python.org/3/builtins/functions.html#int):6d}  {[hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([y_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [tree.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([X_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):10.3f}"
        f"  {[hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([y_val](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [tree.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([X_val](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):15.3f}  {[hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([y_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [tree.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):9.3f}"
    )

```

```
depth  leaves  train RMSE  validation RMSE  test RMSE
    0       1       1.141            1.144      1.117
    1       2       0.963            0.995      0.946
    2       4       0.808            0.823      0.760
    3       8       0.454            0.484      0.372
    4      15       0.334            0.362      0.215
    5      22       0.306            0.358      0.189

```

## Growth mode, leaf size and the method for the hinges

The table compares five settings with about eight leaves. Greedy growth spends the leaves where the error is largest, goes one level deeper on one side, and is clearly more accurate than the balanced tree with the same number of leaves; the two criteria for choosing the next leaf agree here. A large `min_samples_leaf` refuses two of the splits and costs accuracy on this surface, which needs small regions; its place is with noisy data and few samples. `method="newton"` replaces the clustering at every node by the damped Newton search. It is eight times faster and, on this surface, also more accurate, which makes it the first choice when no constraints are needed.

```Python
print(
    "setting                               leaves depth  test RMSE  time, s"
)
for [label](https://docs.python.org/3/builtins/stdtypes.html#str), [params](https://docs.python.org/3/builtins/stdtypes.html#dict) in (
    ("balanced, depth 3", {"max_depth": 3}),
    (
        "greedy, 8 leaves, largest SSE",
        {"max_depth": 6, "growth": "greedy", "max_leaves": 8},
    ),
    (
        "greedy, 8 leaves, largest RMSE",
        {
            "max_depth": 6,
            "growth": "greedy",
            "max_leaves": 8,
            "split_criterion": "rmse",
        },
    ),
    (
        "balanced, depth 3, leaves >= 60",
        {"max_depth": 3, "min_samples_leaf": 60},
    ),
    ("balanced, depth 3, Newton", {"max_depth": 3, "method": "newton"}),
):
    [start](https://docs.python.org/3/builtins/functions.html#float) = [time.perf_counter](https://docs.python.org/3/library/time.html#time.perf_counter)()
    [tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [hk.HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(random_state=0, **[params](https://docs.python.org/3/builtins/stdtypes.html#dict)).fit(
        [X_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)
    )
    [seconds](https://docs.python.org/3/builtins/functions.html#float) = [time.perf_counter](https://docs.python.org/3/library/time.html#time.perf_counter)() - [start](https://docs.python.org/3/builtins/functions.html#float)
    print(
        f"{[label](https://docs.python.org/3/builtins/stdtypes.html#str):36s}  {[tree.n_leaves_](https://docs.python.org/3/builtins/functions.html#int):5d} {[tree.depth_](https://docs.python.org/3/builtins/functions.html#int):5d}  "
        f"{[hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([y_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [tree.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):9.3f}  {[seconds](https://docs.python.org/3/builtins/functions.html#float):7.2f}"
    )

```

```
setting                               leaves depth  test RMSE  time, s
balanced, depth 3                         8     3      0.372     1.14
greedy, 8 leaves, largest SSE             8     4      0.270     1.12
greedy, 8 leaves, largest RMSE            8     4      0.270     1.11
balanced, depth 3, leaves >= 60           6     3      0.443     0.86
balanced, depth 3, Newton                 8     3      0.225     0.20

```

## Reading the tree

A fitted tree is inspected in three ways. `node_table` gives one row per node; `describe` prints the nodes with their planes and routing rules; and for a given point `apply` names the leaf and `local_models` returns the plane that produces the prediction. The check at the end confirms that the prediction is that plane evaluated at the point. The prediction is still far from the true value: four leaves are too few for this surface, as the first table showed.

```Python
[tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [trees](https://docs.python.org/3/builtins/stdtypes.html#dict)[2]
print("node depth leaf samples  RMSE kind")
for [row](https://docs.python.org/3/builtins/stdtypes.html#dict) in [tree.node_table](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.node_table)():
    print(
        f"{[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['node']:4d} {[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['depth']:5d} {[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['leaf']!s:5} {[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['n_samples']:6d} "
        f"{[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['rmse']:5.3f} {[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['kind']}"
    )
print()
print("\n".join([tree.describe](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.describe)(["x1", "x2"]).splitlines()[:9]))
[point](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([[1.5, 1.5]])
[coef](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [intercept](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [tree.local_models](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.local_models)([point](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print(
    f"\nat (1.5, 1.5): leaf {[tree.apply](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.apply)([point](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))[0]}, local model "
    f"y = {[coef](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0, 0]:+.2f} x1 {[coef](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0, 1]:+.2f} x2 {[intercept](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0]:+.2f}"
)
print(
    f"plane at the point {[coef](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0] @ [point](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0] + [intercept](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0]:.3f}, "
    f"prediction {[tree.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([point](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))[0]:.3f}, true value {3 * [np.sin](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)(1.5) ** 2:.3f}"
)

```

```
node depth leaf samples  RMSE kind
   0     0 False   1000 1.141 max
   1     1 False    506 0.951 min
   2     1 False    494 0.975 min
   3     2 True     249 0.672 min
   4     2 True     257 0.597 max
   5     2 True     106 0.282 min
   6     2 True     388 1.065 min

node 0 [N=1000, RMSE=1.14, rho=0.98]: y = max(h1, h2)
  h1 = +0.75*x1 +0.698*x2 -1.46
  h2 = -0.786*x1 -0.768*x2 -1.46
  if h1 >= h2:
    node 1 [N=506, RMSE=0.951, rho=0.91]: y = min(h1, h2)
      h1 = +0.872*x1 -0.309*x2 +0.607
      h2 = +0.412*x1 +1.05*x2 -0.642
      if h1 <= h2:
        node 3 [N=249, RMSE=0.672, rho=0.83]: y = min(h1, h2)

at (1.5, 1.5): leaf 3, local model y = +1.53 x1 +0.49 x2 -0.75
plane at the point 2.291, prediction 2.291, true value 2.985

```

The regions of the depth-two tree show how the oblique splits follow the diagonal structure of the surface.

Regions of the tree of depth two, with the leaf of each region. The dots are the training samples.

```Python
import matplotlib.pyplot as plt

from hingekit import plotting

with [plotting.style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html#hingekit.plotting.style)():
    [fig](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.html#matplotlib.figure.Figure), [ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes) = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(4.6, 4.0), layout="constrained")
    [plotting.plot_regions_2d](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_regions_2d.html#hingekit.plotting.plot_regions_2d)([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [-3, -3], [3, 3], [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)=[X_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes)=[ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes))

```

![ch03 trees](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_ch03_trees_001.png)

## Pruning

The tree of depth five is deliberately too large. `pruning_path` lists the nested subtrees of cost-complexity pruning with their validation error, and `prune_tree` picks one. The validation error is flat from 22 leaves down to about ten, so more than half of the tree can be removed at no cost. The one-standard-error rule returns the tree with ten leaves; its test error is close to that of the best subtree with less than half the parameters, and the information criterion, which needs no validation data, prefers it.

```Python
[deep](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [trees](https://docs.python.org/3/builtins/stdtypes.html#dict)[5]
[path](https://docs.python.org/3/builtins/stdtypes.html#list) = hk.pruning_path([deep](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [X_val](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_val](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print("leaves:", [[row](https://docs.python.org/3/builtins/stdtypes.html#dict)["n_leaves"] for [row](https://docs.python.org/3/builtins/stdtypes.html#dict) in [path](https://docs.python.org/3/builtins/stdtypes.html#list)])
print("validation RMSE:", [round([row](https://docs.python.org/3/builtins/stdtypes.html#dict)["rmse"], 3) for [row](https://docs.python.org/3/builtins/stdtypes.html#dict) in [path](https://docs.python.org/3/builtins/stdtypes.html#list)])
[best](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = hk.prune_tree([deep](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [X_val](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)=[X_val](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_val](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)=[y_val](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[small](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = hk.prune_tree([deep](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [X_val](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)=[X_val](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_val](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)=[y_val](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), one_se=True)
print("\ntree             leaves  test RMSE  parameters      BIC")
for [label](https://docs.python.org/3/builtins/stdtypes.html#str), [model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) in (
    ("as grown", [deep](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)),
    ("best subtree", [best](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)),
    ("one-SE subtree", [small](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)),
):
    [ic](https://docs.python.org/3/builtins/stdtypes.html#dict) = hk.information_criteria([model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [X_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    print(
        f"{[label](https://docs.python.org/3/builtins/stdtypes.html#str):15s}  {[model.n_leaves_](https://docs.python.org/3/builtins/functions.html#int):6d}  {[hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([y_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [model.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):9.3f}"
        f"  {[ic](https://docs.python.org/3/builtins/stdtypes.html#dict)['n_parameters']:10.0f}  {[ic](https://docs.python.org/3/builtins/stdtypes.html#dict)['bic']:7.0f}"
    )

```

```
leaves: [22, 21, 20, 19, 18, 17, 16, 15, 14, 12, 11, 10, 9, 8, 7, 6, 5, 3, 2, 1]
validation RMSE: [0.358, 0.356, 0.356, 0.356, 0.356, 0.355, 0.356, 0.358, 0.356, 0.358, 0.361, 0.362, 0.372, 0.392, 0.471, 0.551, 0.598, 0.857, 0.995, 1.144]

tree             leaves  test RMSE  parameters      BIC
as grown             22      0.189         192    -1045
best subtree         17      0.182         150    -1322
one-SE subtree       10      0.202          87    -1624

```

**Total running time of the script:** (0 minutes 11.706 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
