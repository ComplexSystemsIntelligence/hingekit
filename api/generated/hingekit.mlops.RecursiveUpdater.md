> Follow a slowly changing process by recursive least squares. The structure of the model stays as it was identified: the splits of a tree and the positions of the hinges of a sum do not move.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.RecursiveUpdater.html

# hingekit.mlops.RecursiveUpdater

classhingekit.mlops.RecursiveUpdater(*model*, ***, *forgetting=0.995*, *initial_covariance=1.0*, *X_reference=None*, *max_trace='auto'*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/mlops.html#RecursiveUpdater)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Follow a slowly changing process by recursive least squares.

The structure of the model stays as it was identified: the splits of a tree and the positions of the hinges of a sum do not move. What is re-estimated, one sample at a time and with exponential forgetting, is the part of the model that is linear in its parameters:

- for a `HingingHyperplaneTree`, the plane of the linear piece a sample falls into;

- for an `AdditiveHingeRegressor`, the linear part and the amplitude of every hinge.

Parameters:

**model**fitted HingingHyperplaneTree or AdditiveHingeRegressor

Updated in place.

**forgetting**float, default=0.995

Forgetting factor in (0, 1]; a sample that is `1/(1-forgetting)` steps old has lost most of its weight.

**initial_covariance**float, default=1.0

Scale of the initial covariance, in standardised regressors. Larger values let the first samples move the parameters more.

**X_reference**array-like, optional

Data that define the scaling of the regressors; without it the first batch passed to [`partial_fit()`] is used.

**max_trace**float, “auto” or None, default=”auto”

Forgetting stops while the trace of a covariance matrix exceeds this limit. Otherwise the matrix grows exponentially as long as the inputs stay constant, and the next informative sample spoils the model. `"auto"` is ten times the initial trace; `None` removes the limit.

partial_fit(*X*, *y*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/mlops.html#RecursiveUpdater.partial_fit)

Update the model with the samples `(X,y)`, in the order given.

In the book

Explained in [Chapter 12, From a fitted model to a model in use](https://complexsystemsintelligence.github.io/hingekit/book/12-from-a-fitted-model-to.html). Worked examples with parameter studies: [A model in use: file, card, export, optimisation, monitoring and updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html#sphx-glr-auto-examples-book-ch12-use-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use RecursiveUpdater

!

[A model in use: file, ONNX, optimisation, drift monitoring and recursive updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/09_deployment.html)

A model in use: file, ONNX, optimisation, drift monitoring and recursive updating

!

[A model in use: file, card, export, optimisation, monitoring and updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html)

A model in use: file, card, export, optimisation, monitoring and updating
