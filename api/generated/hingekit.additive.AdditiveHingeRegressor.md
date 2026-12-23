> Sum of hinge functions fitted by nonlinear least squares. Number of hinges added to the linear part. Number of starts; the fit with the smallest squared error is kept.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html

# hingekit.additive.AdditiveHingeRegressor

classhingekit.additive.AdditiveHingeRegressor(*n_hinges=4*, ***, *n_restarts=5*, *init='random'*, *max_nfev=2000*, *min_active=0.1*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/additive.html#AdditiveHingeRegressor)

Bases: [`RegressorMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.RegressorMixin.html#sklearn.base.RegressorMixin), [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

Sum of hinge functions fitted by nonlinear least squares.

Parameters:

**n_hinges**int, default=4

Number of hinges added to the linear part.

**n_restarts**int, default=5

Number of starts; the fit with the smallest squared error is kept. The problem is not convex, and the sign of every hinge is fixed within a start, so several starts are worth their cost.

**init**{“random”, “tree”}, default=”random”

`"random"` draws every start at random. `"tree"` takes the first start from a `HingingHyperplaneTree` grown on the same data: the positions of its hinges become the positions of the units and their amplitudes are set by linear least squares. The remaining `n_restarts-1` starts are random, so `n_restarts=1` gives a single, structured start.

**max_nfev**int, default=2000

Maximum number of residual evaluations per start.

**min_active**float, default=0.1

Every randomly placed hinge starts so that it is active for at least this fraction of the samples and inactive for at least the same fraction, which keeps units from starting outside the data.

**random_state**int, RandomState instance or None, default=None

Attributes:

**linear_**ndarray of shape (n_features + 1,)

Parameters of the linear part; the intercept is the last entry.

**hinges_**ndarray of shape (n_hinges, n_features + 1)

Parameter vector of every hinge, intercept last.

**signs_**ndarray of shape (n_hinges,)

`+1` for a hinge that adds `max(0,.)` and `-1` for one that adds `min(0,.)`.

**cost_**float

Sum of squared errors of the fit that was kept.

**n_iter_**int

Residual evaluations used by that fit.

**n_features_in_**int

References

L. Breiman, “Hinging hyperplanes for regression, classification, and function approximation”, IEEE Trans. Information Theory 39(3), 999-1013, 1993.

P. Pucar, J. Sjöberg, “Parameterization and conditioning of hinging hyperplane models”, Technical Report LiTH-ISY-R-1809, Linköping University, 1995.

Examples

```
>>> import numpy as np
>>> from hingekit import AdditiveHingeRegressor
>>> X = np.linspace(-2, 2, 200)[:, None]
>>> y = np.abs(X[:, 0])
>>> model = AdditiveHingeRegressor(n_hinges=1, random_state=0).fit(X, y)
>>> bool(model.score(X, y) > 0.999)
True

```

active(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/additive.html#AdditiveHingeRegressor.active)

Boolean matrix of shape `(n_samples,n_hinges)`: which hinges are active.

fit(*X*, *y*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/additive.html#AdditiveHingeRegressor.fit)

Estimate the linear part and all hinges on `(X,y)`.

local_models(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/additive.html#AdditiveHingeRegressor.local_models)

Affine model that is active at each sample.

Returns `(coef,intercept)` with shapes `(n_samples,n_features)` and `(n_samples,)` such that `predict(X)==(coef*X).sum(1)+intercept`: the linear part plus the parameter vectors of the hinges that are active at the sample.

predict(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/additive.html#AdditiveHingeRegressor.predict)

Piecewise-linear prediction, shape `(n_samples,)`.

In the book

Explained in [Chapter 4, Sums, maxima and shared hinges](https://complexsystemsintelligence.github.io/hingekit/book/04-sums-maxima-and-shared-hinges.html); also used in [Chapter 8](https://complexsystemsintelligence.github.io/hingekit/book/08-reading-and-questioning-a-fitted.html), [Chapter 9](https://complexsystemsintelligence.github.io/hingekit/book/09-the-model-as-a-fuzzy.html), [Chapter 10](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html), [Chapter 12](https://complexsystemsintelligence.github.io/hingekit/book/12-from-a-fitted-model-to.html). Worked examples with parameter studies: [A sum of hinges from the first fit to the choice of its size](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch04_sums.html#sphx-glr-auto-examples-book-ch04-sums-py), [Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html#sphx-glr-auto-examples-book-ch08-reading-py), [From a hinge tree to a rule base and a tree without jumps](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch09_fuzzy.html#sphx-glr-auto-examples-book-ch09-fuzzy-py), [A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html#sphx-glr-auto-examples-book-ch10-dynamics-control-py), [A model in use: file, card, export, optimisation, monitoring and updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html#sphx-glr-auto-examples-book-ch12-use-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use AdditiveHingeRegressor

!

[The additive hinge model is a ReLU network, and a hinge tree can start it](https://complexsystemsintelligence.github.io/hingekit/auto_examples/02_relu_network.html)

The additive hinge model is a ReLU network, and a hinge tree can start it

!

[Identifying a nonlinear dynamic model: one-step prediction and free run](https://complexsystemsintelligence.github.io/hingekit/auto_examples/04_dynamic_model.html)

Identifying a nonlinear dynamic model: one-step prediction and free run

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

[Dynamic models with a structure: Hammerstein, Wiener, and fitting to the free run](https://complexsystemsintelligence.github.io/hingekit/auto_examples/13_structured_dynamics.html)

Dynamic models with a structure: Hammerstein, Wiener, and fitting to the free run

!

[A sum of hinges from the first fit to the choice of its size](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch04_sums.html)

A sum of hinges from the first fit to the choice of its size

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

[A model in use: file, card, export, optimisation, monitoring and updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html)

A model in use: file, card, export, optimisation, monitoring and updating
