# The hinging hyperplane tree

`HingingHyperplaneTree` is a binary regression tree whose nodes are hinges. The hinge of
a node splits its data into the samples where plane 1 is active (left child) and the
rest (right child), and each child is modelled by a hinge again.

- No splitting variable is searched for; the splits are oblique.
- A tree of depth $d$ has at most $2^d$ leaves.
- The leaves form the final model: two linear pieces per leaf.

```python
from sklearn.datasets import make_friedman1
from hingekit import HingingHyperplaneTree

X, y = make_friedman1(1500, noise=1.0, random_state=0)
tree = HingingHyperplaneTree(max_depth=2, random_state=0).fit(X, y)
tree.n_leaves_, tree.depth_
```

## One hinge at a time: `fit_hinge`

The tree calls `fit_hinge` at every node. It can be used on its own:

```python
from hingekit import fit_hinge

fit = fit_hinge(X, y, random_state=0)
fit.hinge.theta  # (2, n_features + 1), intercept last
fit.hinge.kind  # "max" or "min"
fit.membership  # fuzzy partition of the samples, (n_samples, 2)
fit.rmse, fit.condition
```

The [concepts page](../concepts.md) describes the two stages of the identification:
fuzzy c-regression under a crossing constraint, then least-squares steps on the crisp
partition.

## Growing

| `growth` | Behaviour |
|---|---|
| `"balanced"` | Split every node down to `max_depth`. |
| `"greedy"` | Repeatedly split the worst leaf until `max_leaves` leaves exist. `split_criterion` chooses "worst" by sum of squared errors (default) or by RMSE. |

Growth stops at a node when the depth limit is reached, when a child would hold fewer
than `min_samples_leaf` samples (default $4(n+1)$ for $n$ inputs), or, with
`require_improvement=True` (the default), when the two children together do not have a
smaller squared error than the parent.

```python
greedy = HingingHyperplaneTree(growth="greedy", max_leaves=5, max_depth=6, random_state=0)
greedy.fit(X, y).n_leaves_
```

## Reading the tree

```python
print(tree.describe())  # nested text, one block per node
table = tree.node_table()  # list of records, ready for a data frame
coef, intercept = tree.local_models(X[:5])
leaves = tree.apply(X[:5])
```

`node_table` reports, for every node, the RMSE of its hinge on its own data and the
**condition**

$$
\varrho = 1 - \frac{\left|m_1 - \sum_k \mu_{1,k}\right|}{\sum_{i}\sum_k \mu_{i,k}},
$$

where $m_1$ is the number of samples the crisp hinge sends to plane 1 and $\mu$ is the
fuzzy partition. A value close to one means the hinge did not override the partition
found by the clustering: the split at that node is well supported by the data. A low
value marks a node to look at before trusting it.

For a model with two inputs the regions can be drawn. `plotting.plot_regions_2d(tree,
lower, upper)` shows where each local model applies and writes the model into its
region:

![The input plane split into four regions with the linear model of each, and a bar chart of test error by tree depth](../img/tree_regions.png)

*Left: the four local models of a depth-1 tree fitted to a surface made of four linear pieces; the dashed lines are the lines along which the true surface bends. Right: test error by depth; every leaf holds two local models. From `examples/01_quickstart.py --plot`.*

For a model with one input the whole tree can be drawn. `plotting.plot_tree_1d(tree, X,
y)` gives every node a small panel with the samples that reach it and the hinge fitted
to them, and puts the children under their parent, as Figure 2.4 of Kenesei's thesis
(2014) does:

![A tree drawn as five small charts joined by dotted lines: the root on top, an internal node and a leaf below it, two leaves at the bottom](../img/tree_panels.png)

<!-- numbers: 01_quickstart -->
*A greedy tree with three leaves on 300 noisy samples of one period of a sine wave. The
tints mark the two sides of each hinge: the samples on the left side go to the child on
the left, those on the right side to the child on the right. A panel with a heavy frame
is a leaf, and its two sides are two local models of the tree. The hinge of the root
leaves an RMSE of 0.179; the hinges of the three leaves leave 0.026, 0.028 and 0.043 on
their own samples.*

The picture is also a check. It was such a picture that first showed a hinge with one
plane resting on a handful of samples at the edge of its node. A plane like that can
point almost anywhere, and a tree no longer accepts it: each plane of a hinge has to be
the active one for a minimum number of samples (see `min_samples_leaf` below), or the
node gets a single plane.

## Choosing the depth

Depth is the only parameter that usually needs tuning. Cross-validation works as for
any estimator:

```python
from sklearn.model_selection import GridSearchCV

search = GridSearchCV(HingingHyperplaneTree(random_state=0), {"max_depth": [0, 1, 2, 3]}, cv=5).fit(
    X, y
)
search.best_params_
```

Because a split must lower the error, a generous `max_depth` does not force a large
tree; the tree stops where the data stop supporting it.

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `max_depth` | `3` | Depth of the tree; the root alone is depth 0. |
| `growth`, `max_leaves` | `"balanced"`, `None` | See above. |
| `min_samples_leaf` | `4 * (n_features + 1)` | Smallest admissible child. Each plane of a hinge has to be active for at least half as many samples, and for no fewer than `n_features + 2`; otherwise the node gets one plane. |
| `require_improvement` | `True` | Keep a split only if it lowers the squared error. |
| `n_init`, `init` | `3`, `"gk"` | Starts per node; `"gk"` begins from a two-cluster Gustafson-Kessel partition of the joint input-output data, `"random"` from a random partition. |
| `refine_steps` | `5` | Least-squares steps on the crisp partition after the clustering; `0` switches them off. |
| `estimation` | `"local"` | `"local"`: each plane by membership-weighted least squares. `"global"`: fit the membership-weighted blend of both planes. `"tls"`: each plane by weighted total least squares. |
| `orientation` | `"objective"` | Which of the two sign patterns of the crossing constraint is kept: the one with the smaller clustering objective, or (`"error"`) the one whose hinge has the smaller squared error. |
| `m` | `2.0` | Fuzziness exponent of the clustering. |
| `constraints`, `equality_constraints` | `None` | Prior knowledge, applied at every node; see [constraints](constraints.md). |
| `random_state` | `None` | Seed for reproducible fits. |

### Errors in the regressors

Ordinary least squares assumes that only the output is noisy. When the regressors are
measured as well, as the lagged outputs of a dynamic model are, it underestimates the
slopes. `estimation="tls"` fits each plane by membership-weighted *total* least squares,
which minimises the orthogonal distances to the plane. There is no quadratic programme
in this variant, so the crossing constraint is not imposed and user constraints are not
available.

## Limits

- The tree is continuous within a leaf, across the leaf's own hinge. Across a split
  made higher up, the models of two neighbouring leaves are estimated separately and
  the prediction may jump. For a model that is continuous everywhere use the
  [additive model](additive-model.md).
- Every node needs enough samples for two planes. With many inputs and few samples,
  reduce `max_depth` or select inputs first.
