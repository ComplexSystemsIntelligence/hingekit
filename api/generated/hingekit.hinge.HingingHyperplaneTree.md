> Binary regression tree whose nodes are hinging hyperplanes. Every node holds a hinge identified by constrained fuzzy c-regression (fit_hinge()).

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html

# hingekit.hinge.HingingHyperplaneTree

classhingekit.hinge.HingingHyperplaneTree(*max_depth=3*, ***, *growth='balanced'*, *max_leaves=None*, *split_criterion='sse'*, *min_samples_leaf=None*, *require_improvement=True*, *m=2.0*, *max_iter=50*, *tol=1e-06*, *n_init=3*, *init='gk'*, *estimation='local'*, *orientation='objective'*, *refine_steps=5*, *constraints=None*, *equality_constraints=None*, *method='fcrm'*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/hinge.html#HingingHyperplaneTree)

Bases: [`RegressorMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.RegressorMixin.html#sklearn.base.RegressorMixin), [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

Binary regression tree whose nodes are hinging hyperplanes.

Every node holds a hinge identified by constrained fuzzy c-regression ([`fit_hinge()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.fit_hinge.html#hingekit.hinge.fit_hinge)). The hinge splits the node’s data into the operating regions of its two planes, and each region is modelled by a hinge again. Splits are therefore oblique and no splitting variable has to be searched for. The terminal nodes together form a continuous-within-leaf, piecewise-linear model with two affine pieces per leaf.

Parameters:

**max_depth**int, default=3

Maximum depth of the tree; the root alone is depth 0. A tree of depth `d` holds at most `2**(d+1)-1` hinges.

**growth**{“balanced”, “greedy”}, default=”balanced”

`"balanced"` splits every node down to `max_depth`. `"greedy"` repeatedly splits the worst-performing leaf until `max_leaves` leaves exist.

**max_leaves**int, optional

Leaf budget for greedy growth. Defaults to `2**max_depth`.

**split_criterion**{“sse”, “rmse”}, default=”sse”

How greedy growth picks the leaf to split: the largest sum of squared errors, or the largest root mean squared error.

**min_samples_leaf**int, optional

A node is split only if both children receive at least this many samples. Defaults to `4*(n_features+1)`. The hinge of a node is accepted only if each of its two planes is the active one for at least half as many samples, and for no fewer than `n_features+2`; otherwise the node gets a single plane. This keeps a plane from resting on one or two samples.

**require_improvement**bool, default=True

Keep a split only if the two children together have a smaller sum of squared errors than their parent. `False` splits whenever enough samples are available.

**m**float, default=2.0

Fuzziness exponent of the regression clustering.

**max_iter**int, default=50

**tol**float, default=1e-6

**n_init**int, default=3

Number of starts per node.

**init**{“gk”, “random”}, default=”gk”

**estimation**{“local”, “global”, “tls”}, default=”local”

How the planes are estimated; see [`fit_hinge()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.fit_hinge.html#hingekit.hinge.fit_hinge).

**orientation**{“objective”, “error”}, default=”objective”

How the orientation of the crossing constraint is chosen; see [`fit_hinge()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.fit_hinge.html#hingekit.hinge.fit_hinge).

**refine_steps**int, default=5

Crisp hinge-finding steps after the fuzzy clustering; see [`fit_hinge()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.fit_hinge.html#hingekit.hinge.fit_hinge). `0` switches them off.

**constraints**tuple (A, b), optional

Linear inequality constraints applied to the hinge of every node; see [`fit_hinge()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.fit_hinge.html#hingekit.hinge.fit_hinge).

**equality_constraints**tuple (A, b), optional

Linear equality constraints applied to the hinge of every node; see [`fit_hinge()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.fit_hinge.html#hingekit.hinge.fit_hinge).

**method**{“fcrm”, “newton”, “hfa”}, default=”fcrm”

How the hinge of a node is found: by constrained fuzzy c-regression ([`fit_hinge()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.fit_hinge.html#hingekit.hinge.fit_hinge)), or by the damped Newton or the plain hinge-finding algorithm (`fit_hinge_classical()`). Constraints need `"fcrm"`.

**random_state**int, RandomState instance or None, default=None

Attributes:

**tree_**HingeNode

Root of the fitted tree.

**nodes_**list of HingeNode

All nodes in breadth-first order; `node_id` indexes this list.

**leaves_**list of HingeNode

**n_nodes_, n_leaves_, depth_**int

**n_iter_**int

Largest number of alternating-optimisation steps used at any node.

**n_features_in_**int

References

T. Kenesei, J. Abonyi, “Hinging hyperplane based regression tree identified by fuzzy clustering and its application”, Applied Soft Computing 13(2), 782-792, 2013.

L. Breiman, “Hinging hyperplanes for regression, classification, and function approximation”, IEEE Trans. Information Theory 39(3), 999-1013, 1993.

R. J. Hathaway, J. C. Bezdek, “Switching regression models and fuzzy clustering”, IEEE Trans. Fuzzy Systems 1(3), 195-204, 1993.

Examples

```
>>> import numpy as np
>>> from hingekit import HingingHyperplaneTree
>>> rng = np.random.default_rng(0)
>>> X = rng.uniform(-2, 2, size=(300, 1))
>>> y = np.maximum(0.5 * X[:, 0], -X[:, 0] + 0.3)
>>> tree = HingingHyperplaneTree(max_depth=0, random_state=0).fit(X, y)
>>> bool(tree.score(X, y) > 0.99)
True

```

apply(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/hinge.html#HingingHyperplaneTree.apply)

Return the `node_id` of the leaf every sample ends up in.

describe(*feature_names=None*, *digits=3*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/hinge.html#HingingHyperplaneTree.describe)

Readable listing of the tree: hinge planes, split rules and node statistics.

fit(*X*, *y*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/hinge.html#HingingHyperplaneTree.fit)

Grow the tree on the training data `(X,y)`.

local_models(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/hinge.html#HingingHyperplaneTree.local_models)

Affine model that is active at each sample.

Returns `(coef,intercept)` with shapes `(n_samples,n_features)` and `(n_samples,)` such that `predict(X)==(coef*X).sum(1)+intercept`. This is the local linearisation a model-based controller needs at an operating point.

node_table()[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/hinge.html#HingingHyperplaneTree.node_table)

Per-node statistics as a list of records (ready for `pandas.DataFrame`).

predict(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/hinge.html#HingingHyperplaneTree.predict)

Piecewise-linear prediction, shape `(n_samples,)`.

In the book

Explained in [Chapter 3, Hinge trees](https://complexsystemsintelligence.github.io/hingekit/book/03-hinge-trees.html); also used in [Chapter 1](https://complexsystemsintelligence.github.io/hingekit/book/01-one-function-two-literatures.html), [Chapter 6](https://complexsystemsintelligence.github.io/hingekit/book/06-telling-the-model-what-is.html), [Chapter 8](https://complexsystemsintelligence.github.io/hingekit/book/08-reading-and-questioning-a-fitted.html), [Chapter 9](https://complexsystemsintelligence.github.io/hingekit/book/09-the-model-as-a-fuzzy.html), [Chapter 10](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html), [Chapter 11](https://complexsystemsintelligence.github.io/hingekit/book/11-how-far-to-trust-a.html), [Chapter 12](https://complexsystemsintelligence.github.io/hingekit/book/12-from-a-fitted-model-to.html). Worked examples with parameter studies: [Growing, reading and pruning a hinge tree](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch03_trees.html#sphx-glr-auto-examples-book-ch03-trees-py), [Prior knowledge as constraints, from a matrix to a safer model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html#sphx-glr-auto-examples-book-ch06-constraints-py), [Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html#sphx-glr-auto-examples-book-ch08-reading-py), [From a hinge tree to a rule base and a tree without jumps](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch09_fuzzy.html#sphx-glr-auto-examples-book-ch09-fuzzy-py), [A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html#sphx-glr-auto-examples-book-ch10-dynamics-control-py), [Intervals and error monitoring on a process model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch11_trust.html#sphx-glr-auto-examples-book-ch11-trust-py), [A model in use: file, card, export, optimisation, monitoring and updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html#sphx-glr-auto-examples-book-ch12-use-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use HingingHyperplaneTree

!

[Hinging hyperplane tree: from one hinge to a piecewise-linear surface](https://complexsystemsintelligence.github.io/hingekit/auto_examples/01_quickstart.html)

Hinging hyperplane tree: from one hinge to a piecewise-linear surface

!

[The additive hinge model is a ReLU network, and a hinge tree can start it](https://complexsystemsintelligence.github.io/hingekit/auto_examples/02_relu_network.html)

The additive hinge model is a ReLU network, and a hinge tree can start it

!

[Prior knowledge as constraints on the local linear models](https://complexsystemsintelligence.github.io/hingekit/auto_examples/03_constraints.html)

Prior knowledge as constraints on the local linear models

!

[Identifying a nonlinear dynamic model: one-step prediction and free run](https://complexsystemsintelligence.github.io/hingekit/auto_examples/04_dynamic_model.html)

Identifying a nonlinear dynamic model: one-step prediction and free run

!

[Model predictive control on the local linear models of a hinge tree](https://complexsystemsintelligence.github.io/hingekit/auto_examples/05_predictive_control.html)

Model predictive control on the local linear models of a hinge tree

!

[Beyond the two-plane hinge: convex, difference-of-convex and adaptive models](https://complexsystemsintelligence.github.io/hingekit/auto_examples/06_generalised_and_adaptive.html)

Beyond the two-plane hinge: convex, difference-of-convex and adaptive models

!

[Reading a hinge model: regions, exact checks, ranking, merging, and fuzzy rules](https://complexsystemsintelligence.github.io/hingekit/auto_examples/08_reading_the_model.html)

Reading a hinge model: regions, exact checks, ranking, merging, and fuzzy rules

!

[A model in use: file, ONNX, optimisation, drift monitoring and recursive updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/09_deployment.html)

A model in use: file, ONNX, optimisation, drift monitoring and recursive updating

!

[A process whose gain changes by orders of magnitude: the pH of a stirred tank](https://complexsystemsintelligence.github.io/hingekit/auto_examples/10_ph_process.html)

A process whose gain changes by orders of magnitude: the pH of a stirred tank

!

[How large should the model be: pruning a tree and choosing the number of hinges](https://complexsystemsintelligence.github.io/hingekit/auto_examples/11_model_size.html)

How large should the model be: pruning a tree and choosing the number of hinges

!

[How far to trust a prediction: intervals by region and monitoring of the error](https://complexsystemsintelligence.github.io/hingekit/auto_examples/12_uncertainty.html)

How far to trust a prediction: intervals by region and monitoring of the error

!

[Dynamic models with a structure: Hammerstein, Wiener, and fitting to the free run](https://complexsystemsintelligence.github.io/hingekit/auto_examples/13_structured_dynamics.html)

Dynamic models with a structure: Hammerstein, Wiener, and fitting to the free run

!

[Growing, reading and pruning a hinge tree](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch03_trees.html)

Growing, reading and pruning a hinge tree

!

[Prior knowledge as constraints, from a matrix to a safer model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html)

Prior knowledge as constraints, from a matrix to a safer model

!

[Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html)

Questioning a fitted model: regions, exact answers and the hinges that matter

!

[From a hinge tree to a rule base and a tree without jumps](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch09_fuzzy.html)

From a hinge tree to a rule base and a tree without jumps

!

[A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html)

A process model from the record to the controller

!

[Intervals and error monitoring on a process model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch11_trust.html)

Intervals and error monitoring on a process model

!

[A model in use: file, card, export, optimisation, monitoring and updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html)

A model in use: file, card, export, optimisation, monitoring and updating
