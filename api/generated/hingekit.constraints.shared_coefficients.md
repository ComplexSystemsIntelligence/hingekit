> Give both planes the same coefficients for the listed features. The two local models of a hinge then differ only in the remaining features and in the intercept.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.shared_coefficients.html

# hingekit.constraints.shared_coefficients

hingekit.constraints.shared_coefficients(*n_features*, *features*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/constraints.html#shared_coefficients)

Give both planes the same coefficients for the listed features.

The two local models of a hinge then differ only in the remaining features and in the intercept. With the lagged outputs of a NARX model this gives every operating region the same dynamics, a Hammerstein-type structure in which only the effect of the input changes.

Returns:

(A, b) for the `equality_constraints` argument.

In the book

Explained in [Chapter 6, Telling the model what is known](https://complexsystemsintelligence.github.io/hingekit/book/06-telling-the-model-what-is.html); also used in [Chapter 10](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html). Worked examples with parameter studies: [Prior knowledge as constraints, from a matrix to a safer model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html#sphx-glr-auto-examples-book-ch06-constraints-py), [A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html#sphx-glr-auto-examples-book-ch10-dynamics-control-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use shared_coefficients

!

[Identifying a nonlinear dynamic model: one-step prediction and free run](https://complexsystemsintelligence.github.io/hingekit/auto_examples/04_dynamic_model.html)

Identifying a nonlinear dynamic model: one-step prediction and free run

!

[Model predictive control on the local linear models of a hinge tree](https://complexsystemsintelligence.github.io/hingekit/auto_examples/05_predictive_control.html)

Model predictive control on the local linear models of a hinge tree

!

[Prior knowledge as constraints, from a matrix to a safer model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html)

Prior knowledge as constraints, from a matrix to a safer model

!

[A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html)

A process model from the record to the controller
