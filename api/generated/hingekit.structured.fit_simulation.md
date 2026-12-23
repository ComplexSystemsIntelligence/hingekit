> Re-estimate the planes of a fitted NARX hinge model on the free-run error. A model fitted to the one-step-ahead error can be accurate from one sample to the next and still drift when it is fed its own predictions.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.fit_simulation.html

# hingekit.structured.fit_simulation

hingekit.structured.fit_simulation(*model*, *y*, *u*, ***, *max_nfev=12*, *ridge=0.001*, *clip=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/structured.html#fit_simulation)

Re-estimate the planes of a fitted NARX hinge model on the free-run error.

A model fitted to the one-step-ahead error can be accurate from one sample to the next and still drift when it is fed its own predictions. This function keeps the structure of the model (for a tree the splits of the inner nodes; for a sum of hinges the number and the signs of the hinges) and minimises the error of the free run over the record, `sum_k(y(k)-y_sim(k))^2`, by nonlinear least squares, starting from the fitted model. A small ridge term keeps the parameters near the start.

Parameters:

**model**NARXModel

Fitted, with a `HingingHyperplaneTree` or an `AdditiveHingeRegressor` as estimator. It is changed in place.

**y, u**array-like

The identification record.

**max_nfev**int, default=12

Number of iterations; each needs one simulation per parameter.

**ridge**float, default=1e-3

**clip**tuple, optional

Bounds for the simulated output during the fit.

Returns:

dict

Free-run RMSE on the record `before` and `after`.

In the book

Explained in [Chapter 10, Dynamic systems, local linear models and predictive control](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html). Worked examples with parameter studies: [A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html#sphx-glr-auto-examples-book-ch10-dynamics-control-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use fit_simulation

!

[Dynamic models with a structure: Hammerstein, Wiener, and fitting to the free run](https://complexsystemsintelligence.github.io/hingekit/auto_examples/13_structured_dynamics.html)

Dynamic models with a structure: Hammerstein, Wiener, and fitting to the free run

!

[A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html)

A process model from the record to the controller
