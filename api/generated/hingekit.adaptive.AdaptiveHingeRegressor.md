> Adaptive hinging hyperplanes (AHH): forward selection and backward deletion. Largest number of basis functions (with the constant) after the forward pass.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html

# hingekit.adaptive.AdaptiveHingeRegressor

classhingekit.adaptive.AdaptiveHingeRegressor(*max_terms=21*, ***, *max_degree=2*, *n_knots=10*, *penalty=3.0*, *min_span=0.05*, *pruning='gcv'*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/adaptive.html#AdaptiveHingeRegressor)

Bases: [`RegressorMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.RegressorMixin.html#sklearn.base.RegressorMixin), [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

Adaptive hinging hyperplanes (AHH): forward selection and backward deletion.

Parameters:

**max_terms**int, default=21

Largest number of basis functions (with the constant) after the forward pass.

**max_degree**int, default=2

Largest number of inputs one basis function may combine. 1 gives an additive model, a sum of curves of single inputs.

**n_knots**int, default=10

Candidate knots per input, placed at quantiles of the data.

**penalty**float, default=3.0

Cost of a knot in the generalised cross-validation score that the backward pass minimises; larger values give smaller models.

**pruning**{“gcv”, “lasso”}, default=”gcv”

How the forward model is cut back: stepwise deletion scored by GCV, or one Lasso path over the terms scored by GCV (faster with many terms).

**min_span**float, default=0.05

A candidate hinge is tried only if it is non-zero for at least this fraction of the samples and zero for at least the same fraction.

Attributes:

**basis_**list of BasisFunction

The basis functions that were kept; the first is the constant.

**coef_**ndarray of shape (n_basis,)

**gcv_**float

Generalised cross-validation score of the final model.

**feature_importances_**ndarray of shape (n_features,)

Share of the variance of the output that the terms using each input account for (a term of two inputs counts for both); they sum to 1 when any input is used.

**selected_features_**ndarray of int

Inputs that at least one basis function uses.

References

J. Xu, X. Huang, S. Wang, “Adaptive hinging hyperplanes and its applications in dynamic system identification”, Automatica 45(10), 2325-2332, 2009.

J. H. Friedman, “Multivariate adaptive regression splines”, The Annals of Statistics 19(1), 1-67, 1991.

anova_table(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/adaptive.html#AdaptiveHingeRegressor.anova_table)

The model split by the inputs its terms use.

One record per group of inputs, with the number of basis functions and the standard deviation of the group’s contribution on `X`, the largest first.

basis_matrix(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/adaptive.html#AdaptiveHingeRegressor.basis_matrix)

Values of the basis functions, shape `(n_samples,n_terms)`.

component(*X*, *features*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/adaptive.html#AdaptiveHingeRegressor.component)

Contribution of the terms that use exactly the inputs `features`.

describe(*feature_names=None*, *digits=3*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/adaptive.html#AdaptiveHingeRegressor.describe)

The model as a formula; `(a)+` stands for `max(0,a)`.

fit(*X*, *y*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/adaptive.html#AdaptiveHingeRegressor.fit)

Build the model on `(X,y)`.

local_models(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/adaptive.html#AdaptiveHingeRegressor.local_models)

Affine model that is active at each sample.

Inside a basis function the smallest of its hinges is the active one; if it is positive, the function is linear in that input there.

predict(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/adaptive.html#AdaptiveHingeRegressor.predict)

Piecewise-linear prediction, shape `(n_samples,)`.

In the book

Explained in [Chapter 5, Models that find their own structure](https://complexsystemsintelligence.github.io/hingekit/book/05-models-that-find-their-own.html). Worked examples with parameter studies: [Selecting inputs and interactions on Friedman’s function](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch05_structure.html#sphx-glr-auto-examples-book-ch05-structure-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use AdaptiveHingeRegressor

!

[Beyond the two-plane hinge: convex, difference-of-convex and adaptive models](https://complexsystemsintelligence.github.io/hingekit/auto_examples/06_generalised_and_adaptive.html)

Beyond the two-plane hinge: convex, difference-of-convex and adaptive models

!

[A process whose gain changes by orders of magnitude: the pH of a stirred tank](https://complexsystemsintelligence.github.io/hingekit/auto_examples/10_ph_process.html)

A process whose gain changes by orders of magnitude: the pH of a stirred tank

!

[Three more members of the family: EHH networks, PARC, and shared hinges](https://complexsystemsintelligence.github.io/hingekit/auto_examples/14_ehh_parc_multioutput.html)

Three more members of the family: EHH networks, PARC, and shared hinges

!

[Selecting inputs and interactions on Friedman’s function](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch05_structure.html)

Selecting inputs and interactions on Friedman's function
