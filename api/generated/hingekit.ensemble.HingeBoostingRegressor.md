> Gradient boosting of hinging hyperplane trees for the squared error. Depth of every tree; 0 boosts single hinges. Fraction of the samples, drawn without replacement, each tree sees.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ensemble.HingeBoostingRegressor.html

# hingekit.ensemble.HingeBoostingRegressor

classhingekit.ensemble.HingeBoostingRegressor(*n_estimators=50*, ***, *learning_rate=0.1*, *max_depth=1*, *subsample=1.0*, *n_iter_no_change=None*, *method='newton'*, *tree_params=None*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/ensemble.html#HingeBoostingRegressor)

Bases: [`RegressorMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.RegressorMixin.html#sklearn.base.RegressorMixin), [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

Gradient boosting of hinging hyperplane trees for the squared error.

Parameters:

**n_estimators**int, default=50

**learning_rate**float, default=0.1

**max_depth**int, default=1

Depth of every tree; 0 boosts single hinges.

**subsample**float, default=1.0

Fraction of the samples, drawn without replacement, each tree sees.

**n_iter_no_change**int, optional

Stop when the error on a held-out tenth of the data has not improved for this many stages.

**method**{“newton”, “fcrm”, “hfa”}, default=”newton”

How the hinges are found; the damped Newton search is the fastest.

**tree_params**dict, optional

Further parameters for `HingingHyperplaneTree`.

**random_state**int, RandomState instance or None, default=None

Attributes:

**init_**float

The mean of the target, the model before the first stage.

**estimators_**list of HingingHyperplaneTree

**train_score_**ndarray

Mean squared error on the training samples after each stage.

fit(*X*, *y*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/ensemble.html#HingeBoostingRegressor.fit)

Fit the stages on `(X,y)`.

local_models(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/ensemble.html#HingeBoostingRegressor.local_models)

Affine model that is active at each sample: the sum over the stages.

predict(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/ensemble.html#HingeBoostingRegressor.predict)

Piecewise-linear prediction, shape `(n_samples,)`.

staged_predict(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/ensemble.html#HingeBoostingRegressor.staged_predict)

Yield the prediction after each stage.

In the book

Explained in [Chapter 5, Models that find their own structure](https://complexsystemsintelligence.github.io/hingekit/book/05-models-that-find-their-own.html). Worked examples with parameter studies: [Selecting inputs and interactions on Friedman’s function](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch05_structure.html#sphx-glr-auto-examples-book-ch05-structure-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use HingeBoostingRegressor

!

[Beyond the two-plane hinge: convex, difference-of-convex and adaptive models](https://complexsystemsintelligence.github.io/hingekit/auto_examples/06_generalised_and_adaptive.html)

Beyond the two-plane hinge: convex, difference-of-convex and adaptive models

!

[Selecting inputs and interactions on Friedman’s function](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch05_structure.html)

Selecting inputs and interactions on Friedman's function
