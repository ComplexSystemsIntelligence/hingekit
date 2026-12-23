# 3 Hinge trees

> A hinge divides the data into two parts, and each part can be treated as a new, smaller problem. Repeating this gives a tree.

Source: https://complexsystemsintelligence.github.io/hingekit/book/03-hinge-trees.html

## Chapter 3
Hinge trees

A hinge divides the data into two parts, and each part can be treated as a new, smaller problem. Repeating this gives a tree. The chapter describes the structure of the tree and how a prediction is made, the growing algorithm with its two modes and its stopping rules, how the tree is printed and inspected, and how its size is chosen: by pruning a tree that was grown too large, and by information criteria.

### 3.1 The structure of a hinge tree

A hinge tree is a binary tree in which every node holds a hinge [[1], [13]]. The hinge of a node was fitted to the samples that reached the node. It plays two roles. In an inner node it defines the split: the samples for which its first plane is in force go to the left child, the others to the right child. In a leaf it is the model: the prediction for a sample that ends in the leaf is the value of the leaf’s hinge.

![Figure 3.1](https://complexsystemsintelligence.github.io/hingekit/book/main_web5x.svg)

Figure 3.1. A hinge tree with three leaves. Inner nodes use their hinge to route the samples, leaves use theirs to predict. A leaf whose data showed no bend holds a single plane.

Figure [3.1] shows a tree with three leaves. Two consequences of the structure are worth stating. A tree of depth zero is a single hinge, so the tree contains the model of chapter [2] as its smallest member. And a leaf holds up to two linear models, so a tree with L leaves has up to 2L linear regions; a balanced tree of depth three has up to eight leaves and sixteen local models.

The tree differs from the familiar regression tree in two respects. Its splits are oblique: the boundary is the hinge itself, a hyperplane in any direction, not a threshold on one input. And its leaves are piecewise-linear models, so few of them are needed.

![Figure 3.2](https://complexsystemsintelligence.github.io/hingekit/book/figures/tree_panels.png)

Figure 3.2. A hinge tree approximating a sine wave. Each panel shows one node with the data that reached it and the hinge fitted there; the shading marks the two sides of the hinge, which are passed on to the children.

Figure [3.2] follows the construction on a sine wave. The root hinge captures the main bend; the left child refines its part with a second hinge, and so on. The right child of the root received a nearly straight piece of the curve and stays a leaf.

### 3.2 Growing the tree

The tree is grown from the root (algorithm [3.1]). A node is split when it is allowed to be and when splitting helps. Four rules stop the growth of a branch: the depth limit is reached; the node’s data showed no bend, so its model is a single plane and there is no hinge to split by; one of the children would receive fewer than min_samples_leaf samples; or the two children together do not fit their data better than the parent did (require_improvement).

![Algorithm](https://complexsystemsintelligence.github.io/hingekit/book/main_web6x.svg)

Two growth modes are available. Balanced growth splits every node down to the depth limit, level by level. Greedy growth always splits the leaf whose error is the largest, until a given number of leaves exists; it spends the leaves where the function is hard, and gives unbalanced trees such as the one in fig. [3.2]. On the sine-product surface of chapter [13], with a budget of eight leaves, balanced growth reaches a test error of 0.372 with 8 leaves at depth 3, and greedy growth 0.27 with 8 leaves at depth 4.

```
tree = hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(max_depth=3, min_samples_leaf=20, random_state=0).fit(X, y)
greedy = hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(max_depth=6, growth="greedy", max_leaves=8,
                                  random_state=0).fit(X, y)
tree.predict(X_new)
tree.apply(X_new)                             # the leaf of every row
coef, intercept = tree.local_models(X_new)    # the plane in force at each row
```

HingingHyperplaneTree(max_depth=3, *, growth="balanced", max_leaves=None, split_criterion="sse", min_samples_leaf=None, require_improvement=True, method="fcrm", constraints=None, equality_constraints=None, random_state=None, ...)

max_depth: depth limit; the root alone is depth 0. growth: "balanced" or "greedy". max_leaves: leaf budget of greedy growth, by default 2max_depth. split_criterion: greedy growth splits the leaf with the largest sum of squared errors ("sse") or the largest RMSE ("rmse"); the first favours large leaves, the second poorly fitted ones. min_samples_leaf: smallest number of samples in a child, by default four times the number of parameters of a plane. require_improvement: keep a split only if it reduces the error. method: "fcrm", "newton" or "hfa" for the hinge of every node; constraints need "fcrm". The remaining arguments (m, n_init, init, estimation, orientation, refine_steps) are those of [fit_hinge](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.fit_hinge.html) and are passed to every node. Fitted attributes: tree_ (the root), nodes_, leaves_, n_nodes_, n_leaves_, depth_.

### 3.3 Reading the tree

A fitted tree prints itself. The method describe writes every node with its number of samples, its error, and its two planes, indented by depth; the conditions if h1 >= h2 are the routing rules.

```
node 0 [N=300, RMSE=0.356, rho=0.83]: y = max(h1, h2)
  h1 = -0.388*x +1.08
  h2 = +0.836*x -5.29
  if h1 >= h2:
    node 1 [N=234, RMSE=0.151, rho=1.00]: y = min(h1, h2)
      h1 = -0.664*x +2.13
      h2 = +0.706*x +0.0973
      if h1 <= h2:
        node 3 [N=171, RMSE=0.0911, rho=0.95]: y = max(h1, h2)
          h1 = -0.805*x +2.51
          h2 = +0.041*x -1.16
      else:
        node 4 [N=63, RMSE=0.0463, rho=0.97]: y = min(h1, h2)
          h1 = +0.95*x +0.0102
          h2 = +0.49*x +0.33
  else:
    node 2 [N=66, RMSE=0.0445, rho=0.88]: y = max(h1, h2)
      h1 = +0.907*x -5.72
      h2 = +0.636*x -4.2
```

This is the tree of fig. [3.2]. The error falls from 0.356 at the root to between 0.04 and 0.09 in the leaves, and the slopes of the leaf planes trace the sine wave: about 0.95 at the start, −0.8 through the descent, 0.9 at the end. The value rho compares the sizes of the fuzzy and the crisp split of the node; a value near one says that the clustering separated the two sides cleanly. The same information is available as a table through node_table(), with one dictionary per node, and the node objects themselves are in nodes_.

In two inputs the regions can be drawn (fig. [3.3]). Each region is a polygon bounded by the hinges of the inner nodes above it and by the hinge of its own leaf.

![Figure 3.3](https://complexsystemsintelligence.github.io/hingekit/book/figures/tree_regions.png)

Figure 3.3. The regions of a hinge tree of depth one in two inputs, drawn by [plot_regions_2d](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_regions_2d.html). One linear model holds inside each region.

One property of the tree should be kept in mind. A hinge is continuous across its own boundary, but the children of a node are fitted separately, so the model of a tree with more than one leaf can jump at the boundary of an inner node. Chapter [8] measures these jumps and chapter [9] removes them.

### 3.4 Pruning a tree that was grown too large

The stopping rules look one step ahead: a split is refused when it does not help at once. A better strategy, taken from classification and regression trees [[14]], is to grow the tree larger than needed and then cut it back. In a hinge tree the cut has a natural meaning. Every inner node already holds a hinge that was fitted to its data, so collapsing the node replaces the subtree below it with that hinge.

Cost-complexity pruning orders the possible cuts. For an inner node t with the subtree Tt below it, let R(t) be the squared error of the node’s own hinge and R(Tt) the summed error of the leaves of the subtree. The quantity

| α(t)=R(t)−R(Tt)\|Tt\|−1 | (3.1) |
|---|---|

is the increase of the training error per leaf saved when t is collapsed. Collapsing the node with the smallest α, and repeating, gives a nested sequence of subtrees from the full tree down to the single hinge of the root (algorithm [3.2]). Validation data then choose a member of the sequence.

![Algorithm](https://complexsystemsintelligence.github.io/hingekit/book/main_web7x.svg)

```
deep = hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(max_depth=5, random_state=0).fit(X_train, y_train)
path = hk.[pruning_path](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.pruning_path.html)(deep, X_val, y_val)      # one row per subtree: alpha, leaves, RMSE
best = hk.[prune_tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.prune_tree.html)(deep, X_val=X_val, y_val=y_val)
small = hk.[prune_tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.prune_tree.html)(deep, X_val=X_val, y_val=y_val, one_se=True)
four = hk.[prune_tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.prune_tree.html)(deep, n_leaves=4)          # or by a number of leaves, or by alpha=...
```

![Figure 3.4](https://complexsystemsintelligence.github.io/hingekit/book/figures/size_selection.png)

Figure 3.4. Left: validation error along the pruning sequence of a tree grown to depth five; the dashed line marks the subtree chosen by the one-standard-error rule. Right: cross-validated error of a sum of hinges against the number of hinges, with the spread over the folds.

The left panel of fig. [3.4] shows the sequence for a tree with 22 leaves on a noisy surface. The validation error is flat over the larger half of the sequence and rises steeply once fewer than about ten leaves remain. The subtree with the smallest validation error has 17 leaves, the one-standard-error rule keeps 10. Table [3.1] compares the three trees. The pruned trees predict about as well as the full one, with fewer parameters, and the information criterion of the next section prefers the smallest.

Table 3.1. A deep tree and two of its subtrees: test error against the noise-free surface, number of parameters, and the Bayesian information criterion on the training data (smaller is better).

| Tree | Leaves | Test RMSE | Parameters | BIC |
|---|---|---|---|---|
| As grown | 22 | 0.189 | 192 | −1045 |
| Smallest validation error | 17 | 0.182 | 150 | −1322 |
| One-standard-error rule | 10 | 0.202 | 87 | −1624 |

### 3.5 Information criteria

When no data can be set aside for validation, the size can be judged from the training data by a criterion that charges for parameters. With N samples, p parameters and the residual sum of squares SSE, the package reports

| AIC=Nln⁡SSEN+2p,BIC=Nln⁡SSEN+pln⁡N,GCV=SSE∕N(1−p∕N)2. | (3.2) |
|---|---|

A plane in d inputs counts d+1 parameters. A tree counts the planes of its leaves and one boundary for each inner node. The criteria apply to every regression model of the package, so they also compare a tree with a sum of hinges fitted to the same data.

```
hk.[information_criteria](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.information_criteria.html)(small, X_train, y_train)
# {’n_parameters’: ..., ’rmse’: ..., ’aic’: ..., ’bic’: ..., ’gcv’: ...}
```

### 3.6 Worked example: growing, reading and pruning a hinge tree

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/hingekit/blob/gh-pages/notebooks/auto_examples/book/ch03_trees.ipynb)[This example in the gallery, with its notebook and script: `ch03_trees.py`](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch03_trees.html)

A hinge tree is fitted to a noisy surface with four hills and valleys. The example goes through the choices of chapter [3] in the order in which they come up in practice: how deep, which growth mode, which method for the hinges, how to read the result, and how to cut it back.

The example is the script examples/book/ch03_trees.py of the repository; the [example gallery of the documentation](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch03_trees.html) shows it with its outputs and offers it as a notebook.

#### 3.6.1 The data

The surface is y=3sin ⁡(x1)sin ⁡(x2) on [−3,3]2 with noise of standard deviation 0.3. One thousand samples are used for fitting, 500 for validation, and the test error is measured against the noise-free surface.

```
import time

import numpy as np

import hingekit as hk
from hingekit.datasets import make_sine_product

X, y = make_sine_product(1500, noise=0.3, random_state=0)
X_test, y_test = make_sine_product(3000, random_state=1)
X_fit, y_fit, X_val, y_val = X[:1000], y[:1000], X[1000:], y[1000:]
```

#### 3.6.2 How deep

The depth is the main size parameter. The table grows balanced trees of depth zero (a single hinge) to five. The training error falls with every level. The validation error falls quickly up to depth four and hardly at all after it: the fifth level adds seven leaves and gains almost nothing on new data. From depth four on, the number of leaves stays below 2depth, because a node is not split when its data show no bend or when its children would be too small.

```
print("depth  leaves  train RMSE  validation RMSE  test RMSE")
trees = {}
for depth in range(6):
    tree = hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(
        max_depth=depth, random_state=0
    ).fit(X_fit, y_fit)
    trees[depth] = tree
    print(
        f"{depth:5d}  {tree.n_leaves_:6d}  {hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(y_fit, tree.predict(X_fit)):10.3f}"
        f"  {hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(y_val, tree.predict(X_val)):15.3f}  {hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(y_test, tree.predict(X_test)):9.3f}"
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

#### 3.6.3 Growth mode, leaf size and the method for the hinges

The table compares five settings with about eight leaves. Greedy growth spends the leaves where the error is largest, goes one level deeper on one side, and is clearly more accurate than the balanced tree with the same number of leaves; the two criteria for choosing the next leaf agree here. A large min_samples_leaf refuses two of the splits and costs accuracy on this surface, which needs small regions; its place is with noisy data and few samples. method="newton" replaces the clustering at every node by the damped Newton search. It is eight times faster and, on this surface, also more accurate, which makes it the first choice when no constraints are needed.

```
print(
    "setting                               leaves depth  test RMSE  time, s"
)
for label, params in (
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
    start = time.perf_counter()
    tree = hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(random_state=0, **params).fit(
        X_fit, y_fit
    )
    seconds = time.perf_counter() - start
    print(
        f"{label:36s}  {tree.n_leaves_:5d} {tree.depth_:5d}  "
        f"{hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(y_test, tree.predict(X_test)):9.3f}  {seconds:7.2f}"
    )
```

```
setting                               leaves depth  test RMSE  time, s
balanced, depth 3                         8     3      0.372     0.98
greedy, 8 leaves, largest SSE             8     4      0.270     0.94
greedy, 8 leaves, largest RMSE            8     4      0.270     0.95
balanced, depth 3, leaves >= 60           6     3      0.443     0.77
balanced, depth 3, Newton                 8     3      0.225     0.12
```

#### 3.6.4 Reading the tree

A fitted tree is inspected in three ways. node_table gives one row per node; describe prints the nodes with their planes and routing rules; and for a given point apply names the leaf and local_models returns the plane that produces the prediction. The check at the end confirms that the prediction is that plane evaluated at the point. The prediction is still far from the true value: four leaves are too few for this surface, as the first table showed.

```
tree = trees[2]
print("node depth leaf samples  RMSE kind")
for row in tree.node_table():
    print(
        f"{row[’node’]:4d} {row[’depth’]:5d} {row[’leaf’]!s:5} {row[’n_samples’]:6d} "
        f"{row[’rmse’]:5.3f} {row[’kind’]}"
    )
print()
print("\n".join(tree.describe(["x1", "x2"]).splitlines()[:9]))
point = np.array([[1.5, 1.5]])
coef, intercept = tree.local_models(point)
print(
    f"\nat (1.5, 1.5): leaf {tree.apply(point)[0]}, local model "
    f"y = {coef[0, 0]:+.2f} x1 {coef[0, 1]:+.2f} x2 {intercept[0]:+.2f}"
)
print(
    f"plane at the point {coef[0] @ point[0] + intercept[0]:.3f}, "
    f"prediction {tree.predict(point)[0]:.3f}, true value {3 * np.sin(1.5) ** 2:.3f}"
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

```
import matplotlib.pyplot as plt

from hingekit import plotting

with plotting.[style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html)():
    fig, ax = plt.subplots(figsize=(4.6, 4.0), layout="constrained")
    plotting.[plot_regions_2d](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_regions_2d.html)(tree, [-3, -3], [3, 3], X=X_fit, ax=ax)
```

![Figure 3.5](https://complexsystemsintelligence.github.io/hingekit/book/figures/worked_ch03_1.png)

Figure 3.5. Regions of the tree of depth two, with the leaf of each region. The dots are the training samples.

#### 3.6.5 Pruning

The tree of depth five is deliberately too large. [pruning_path](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.pruning_path.html) lists the nested subtrees of cost-complexity pruning with their validation error, and [prune_tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.prune_tree.html) picks one. The validation error is flat from 22 leaves down to about ten, so more than half of the tree can be removed at no cost. The one-standard-error rule returns the tree with ten leaves; its test error is close to that of the best subtree with less than half the parameters, and the information criterion, which needs no validation data, prefers it.

```
deep = trees[5]
path = hk.[pruning_path](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.pruning_path.html)(deep, X_val, y_val)
print("leaves:", [row["n_leaves"] for row in path])
print("validation RMSE:", [round(row["rmse"], 3) for row in path])
best = hk.[prune_tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.prune_tree.html)(deep, X_val=X_val, y_val=y_val)
small = hk.[prune_tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.prune_tree.html)(deep, X_val=X_val, y_val=y_val, one_se=True)
print("\ntree             leaves  test RMSE  parameters      BIC")
for label, model in (
    ("as grown", deep),
    ("best subtree", best),
    ("one-SE subtree", small),
):
    ic = hk.[information_criteria](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.information_criteria.html)(model, X_fit, y_fit)
    print(
        f"{label:15s}  {model.n_leaves_:6d}  {hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(y_test, model.predict(X_test)):9.3f}"
        f"  {ic[’n_parameters’]:10.0f}  {ic[’bic’]:7.0f}"
    )
```

```
leaves: [22, 21, 20, 19, 18, 17, 16, 15, 14, 12, 11, 10, 9, 8, 7, 6, 5, 3, 2, 1]
validation RMSE: [0.358, 0.356, 0.356, 0.356, 0.356, 0.355, 0.356, 0.358, 0.356, 0.358, 0.36 ...

tree             leaves  test RMSE  parameters      BIC
as grown             22      0.189         192    -1045
best subtree         17      0.182         150    -1322
one-SE subtree       10      0.202          87    -1624
```

In a nutshell: Working with hinge trees

Grow with growth="greedy" when the difficulty is unevenly spread. Use method="newton" for speed and the default for constraints. Grow one or two levels deeper than seems necessary and prune with validation data; the one-standard-error rule gives the smaller, more readable tree. Print the result with describe.
