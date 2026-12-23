> Arrange a measured series into NARX regressors and targets. Input series. Without it the model is purely autoregressive. Number of past outputs used. Number of past inputs used.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.narx_regressors.html

# hingekit.dynamics.narx_regressors

hingekit.dynamics.narx_regressors(*y*, *u=None*, ***, *n_y=1*, *n_u=1*, *delay=1*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/dynamics.html#narx_regressors)

Arrange a measured series into NARX regressors and targets.

Parameters:

**y**array-like of shape (n_samples,)

Output series.

**u**array-like of shape (n_samples,), optional

Input series. Without it the model is purely autoregressive.

**n_y**int, default=1

Number of past outputs used.

**n_u**int, default=1

Number of past inputs used.

**delay**int, default=1

Dead time of the input in samples: the newest input used to predict `y(k)` is `u(k-delay)`.

Returns:

**X**ndarray of shape (n_samples - lag, n_y + n_u)

Columns `[y(k-1),...,y(k-n_y),u(k-delay),...,u(k-delay-n_u+1)]`.

**target**ndarray of shape (n_samples - lag,)

`y(k)`, where `lag=max(n_y,delay+n_u-1)`.

In the book

Explained in [Chapter 10, Dynamic systems, local linear models and predictive control](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html); also used in [Chapter 6](https://complexsystemsintelligence.github.io/hingekit/book/06-telling-the-model-what-is.html). Worked examples with parameter studies: [Prior knowledge as constraints, from a matrix to a safer model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html#sphx-glr-auto-examples-book-ch06-constraints-py), [A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html#sphx-glr-auto-examples-book-ch10-dynamics-control-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use narx_regressors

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

[Prior knowledge as constraints, from a matrix to a safer model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html)

Prior knowledge as constraints, from a matrix to a safer model

!

[A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html)

A process model from the record to the controller
