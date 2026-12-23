> Efficient hinging hyperplanes network with Lasso selection of its nodes. A source node is a one-input hinge max(0, x_j - beta) with a knot beta at a quantile of input j.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.EHHRegressor.html

# hingekit.lattice.EHHRegressor

classhingekit.lattice.EHHRegressor(*n_knots=8*, ***, *n_intermediate=400*, *max_degree=2*, *alpha=None*, *penalty=3.0*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/lattice.html#EHHRegressor)

Bases: [`RegressorMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.RegressorMixin.html#sklearn.base.RegressorMixin), [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

Efficient hinging hyperplanes network with Lasso selection of its nodes.

A *source node* is a one-input hinge `max(0,x_j-beta)` with a knot `beta` at a quantile of input `j`. An *intermediate node* is the minimum of two or more source nodes of different inputs, and expresses an interaction of those inputs. The output is a linear combination of the nodes. The structure is found in two stages: a first selection among the source nodes and a thin sample of interactions shows the inputs that matter; intermediate nodes are then drawn among those inputs, and a second selection keeps a sparse subset of all nodes, whose weights are re-estimated by least squares. Each selection is a Lasso path followed by a backward pass, both scored by generalised cross-validation.

The model is continuous and piecewise linear, and it decomposes like an analysis of variance: nodes on one input form a curve, nodes on two inputs an interaction surface.

Parameters:

**n_knots**int, default=8

Knots, and therefore source nodes, per input.

**n_intermediate**int, default=400

Number of randomly drawn candidate intermediate nodes.

**max_degree**int, default=2

Largest number of inputs in one intermediate node.

**alpha**float, optional

Lasso penalty. By default the whole Lasso path is computed and the support with the best generalised cross-validation score is kept.

**penalty**float, default=3.0

Charge per node in the generalised cross-validation score.

**random_state**int, RandomState instance or None, default=None

Attributes:

**nodes_**list of tuple

The selected nodes; each is a tuple of `(feature,knot)` pairs.

**coef_**ndarray

**intercept_**float

**alpha_**float

**feature_importances_**ndarray

**selected_features_**ndarray

anova_table(*feature_names=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/lattice.html#EHHRegressor.anova_table)

Nodes grouped by the inputs they use, with the number of nodes of each group.

fit(*X*, *y*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/lattice.html#EHHRegressor.fit)

Build the network on `(X,y)`.

local_models(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/lattice.html#EHHRegressor.local_models)

Affine model that is active at each sample: `(coef,intercept)`.

In the book

Explained in [Chapter 5, Models that find their own structure](https://complexsystemsintelligence.github.io/hingekit/book/05-models-that-find-their-own.html). Worked examples with parameter studies: [Selecting inputs and interactions on Friedman’s function](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch05_structure.html#sphx-glr-auto-examples-book-ch05-structure-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use EHHRegressor

!

[Three more members of the family: EHH networks, PARC, and shared hinges](https://complexsystemsintelligence.github.io/hingekit/auto_examples/14_ehh_parc_multioutput.html)

Three more members of the family: EHH networks, PARC, and shared hinges

!

[Selecting inputs and interactions on Friedman’s function](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch05_structure.html)

Selecting inputs and interactions on Friedman's function
