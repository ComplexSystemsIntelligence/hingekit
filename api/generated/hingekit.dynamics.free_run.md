> Simulate a NARX model on its own predictions (free run, parallel model). The model’s past outputs are fed back in place of measurements, so errors accumulate; this is the demanding test of a dynamic model.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.free_run.html

# hingekit.dynamics.free_run

hingekit.dynamics.free_run(*predict*, *y_init*, *u=None*, ***, *n_y=1*, *n_u=1*, *delay=1*, *n_steps=None*, *clip=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/dynamics.html#free_run)

Simulate a NARX model on its own predictions (free run, parallel model).

The model’s past outputs are fed back in place of measurements, so errors accumulate; this is the demanding test of a dynamic model.

Parameters:

**predict**callable

Maps a regressor matrix of shape `(1,n_y+n_u)`, laid out as by [`narx_regressors()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.narx_regressors.html#hingekit.dynamics.narx_regressors), to a prediction. Typically `model.predict`.

**y_init**array-like

Measured outputs used to start the simulation; at least `max(n_y,delay+n_u-1)` values.

**u**array-like, optional

Input series aligned with the output series (same time index).

**n_y, n_u, delay**int

Model orders, as in [`narx_regressors()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.narx_regressors.html#hingekit.dynamics.narx_regressors).

**n_steps**int, optional

Total length of the returned series. Defaults to `len(u)`.

**clip**tuple (low, high), optional

Bounds applied to every simulated output, to keep an unstable model from running away.

Returns:

ndarray of shape (n_steps,)

The initial values followed by the simulated outputs.

In the book

Explained in [Chapter 10, Dynamic systems, local linear models and predictive control](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use free_run

!

[Prior knowledge as constraints on the local linear models](https://complexsystemsintelligence.github.io/hingekit/auto_examples/03_constraints.html)

Prior knowledge as constraints on the local linear models

!

[Identifying a nonlinear dynamic model: one-step prediction and free run](https://complexsystemsintelligence.github.io/hingekit/auto_examples/04_dynamic_model.html)

Identifying a nonlinear dynamic model: one-step prediction and free run
