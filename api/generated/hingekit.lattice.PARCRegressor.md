> Piecewise affine regression with a piecewise-linear partition (PARC). The input space is divided into n_regions polyhedra by a piecewise- linear separator: region j is where omega_j^T x + gamma_j is the largest of the n_regions…

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.PARCRegressor.html

# hingekit.lattice.PARCRegressor

classhingekit.lattice.PARCRegressor(*n_regions=4*, ***, *sigma=1.0*, *alpha=0.001*, *max_iter=30*, *n_init=3*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/lattice.html#PARCRegressor)

Bases: [`RegressorMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.RegressorMixin.html#sklearn.base.RegressorMixin), [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

Piecewise affine regression with a piecewise-linear partition (PARC).

The input space is divided into `n_regions` polyhedra by a piecewise- linear separator: region `j` is where `omega_j^Tx+gamma_j` is the largest of the `n_regions` scores. A linear model holds in every region. The algorithm alternates three steps until the assignment of the samples stops changing: ridge regression in every cluster, a multinomial logistic fit of the separator to the cluster labels, and re-assignment of each sample to the cluster `j` that minimises

`(y-a_j^Tx-b_j)^2/s^2+sigma*(max_hscore_h(x)-score_j(x))`,

the fit error plus the cost of lying on the wrong side of the separator.

The model is piecewise linear but, unlike a sum of hinges, it need not be continuous across the region boundaries.

Parameters:

**n_regions**int, default=4

**sigma**float, default=1.0

Weight of the separation term; `0` clusters on the fit error alone.

**alpha**float, default=1e-3

Ridge penalty of the local models.

**max_iter**int, default=30

**n_init**int, default=3

Number of starts; the partition with the smallest training error is kept. The first start clusters local planes fitted through every sample and its neighbours, the second clusters the inputs, the others cluster inputs and output together.

**random_state**int, RandomState instance or None, default=None

Attributes:

**planes_**ndarray of shape (n_regions, n_features + 1)

Local models, intercept last.

**separator_**ndarray of shape (n_regions, n_features + 1)

The scores `[omega_j,gamma_j]`.

**n_regions_**int

Regions left after empty clusters were removed.

**n_iter_**int

apply(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/lattice.html#PARCRegressor.apply)

Index of the region of every sample.

local_models(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/lattice.html#PARCRegressor.local_models)

Affine model that is active at each sample: `(coef,intercept)`.

In the book

Explained in [Chapter 5, Models that find their own structure](https://complexsystemsintelligence.github.io/hingekit/book/05-models-that-find-their-own.html). Worked examples with parameter studies: [Selecting inputs and interactions on Friedman’s function](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch05_structure.html#sphx-glr-auto-examples-book-ch05-structure-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use PARCRegressor

!

[Three more members of the family: EHH networks, PARC, and shared hinges](https://complexsystemsintelligence.github.io/hingekit/auto_examples/14_ehh_parc_multioutput.html)

Three more members of the family: EHH networks, PARC, and shared hinges

!

[Selecting inputs and interactions on Friedman’s function](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch05_structure.html)

Selecting inputs and interactions on Friedman's function
