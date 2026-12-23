> A static regressor used as a dynamic model. The object keeps the orders next to the estimator, so that fitting, one-step prediction, simulation and the analysis of the local models need no further arguments.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html

# hingekit.dynamics.NARXModel

classhingekit.dynamics.NARXModel(*estimator*, ***, *n_y=1*, *n_u=1*, *delay=1*, *sample_time=1.0*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/dynamics.html#NARXModel)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A static regressor used as a dynamic model.

The object keeps the orders next to the estimator, so that fitting, one-step prediction, simulation and the analysis of the local models need no further arguments.

Parameters:

**estimator**regressor

Any regressor with `fit` and `predict`; the analysis methods need `local_models` as well, which every estimator of this package has.

**n_y, n_u, delay**int

Orders and dead time, as in [`narx_regressors()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.narx_regressors.html#hingekit.dynamics.narx_regressors).

**sample_time**float, default=1.0

Sampling period, used for time constants.

Examples

```
>>> from hingekit import HingingHyperplaneTree, NARXModel
>>> from hingekit.datasets import make_water_heater
>>> record = make_water_heater(600, random_state=0)
>>> model = NARXModel(HingingHyperplaneTree(max_depth=1, random_state=0), n_y=2, n_u=2, delay=3)
>>> model = model.fit(record.y, record.u)
>>> bool(model.free_run_rmse(record.y, record.u) < 1.0)
True

```

fit(*y*, *u*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/dynamics.html#NARXModel.fit)

Fit the estimator on the regressors of the record `(y,u)`.

free_run_rmse(*y*, *u*, ***, *clip=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/dynamics.html#NARXModel.free_run_rmse)

Root mean squared error of the free run against the record.

propertylag

Number of past samples the model needs before its first prediction.

local_arx(*y_past*, *u_past*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/dynamics.html#NARXModel.local_arx)

The linear ARX model that holds at an operating point.

`y_past` holds `y(k-1),...,y(k-n_y)` and `u_past` holds `u(k-delay),...,u(k-delay-n_u+1)`. The result of [`arx_properties()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.arx_properties.html#hingekit.dynamics.arx_properties) is returned together with the coefficients `a`, `b` and the offset `c`.

predict(*y*, *u*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/dynamics.html#NARXModel.predict)

One-step-ahead predictions of `y(k)` for `k>=lag`.

simulate(*y_init*, *u*, ***, *clip=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/dynamics.html#NARXModel.simulate)

Free run on the input `u`, started from the measured values `y_init`.

static_curve(*u_grid*, ***, *y_start=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/dynamics.html#NARXModel.static_curve)

Steady-state output and local gain along a grid of inputs.

Each point starts from the steady state of the previous one, so a model with several steady states is followed along one branch.

steady_state(*u*, ***, *y_start=None*, *max_steps=2000*, *tol=1e-09*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/dynamics.html#NARXModel.steady_state)

Output the model settles at when the input is held at `u`.

Found by simulating with a constant input; `nan` if the simulation does not settle within `max_steps`.

In the book

Explained in [Chapter 10, Dynamic systems, local linear models and predictive control](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html); also used in [Chapter 6](https://complexsystemsintelligence.github.io/hingekit/book/06-telling-the-model-what-is.html), [Chapter 12](https://complexsystemsintelligence.github.io/hingekit/book/12-from-a-fitted-model-to.html), [Chapter 13](https://complexsystemsintelligence.github.io/hingekit/book/13-benchmarks-and-honest-limits.html). Worked examples with parameter studies: [Prior knowledge as constraints, from a matrix to a safer model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html#sphx-glr-auto-examples-book-ch06-constraints-py), [A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html#sphx-glr-auto-examples-book-ch10-dynamics-control-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use NARXModel

!

[A process whose gain changes by orders of magnitude: the pH of a stirred tank](https://complexsystemsintelligence.github.io/hingekit/auto_examples/10_ph_process.html)

A process whose gain changes by orders of magnitude: the pH of a stirred tank

!

[Dynamic models with a structure: Hammerstein, Wiener, and fitting to the free run](https://complexsystemsintelligence.github.io/hingekit/auto_examples/13_structured_dynamics.html)

Dynamic models with a structure: Hammerstein, Wiener, and fitting to the free run

!

[Prior knowledge as constraints, from a matrix to a safer model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html)

Prior knowledge as constraints, from a matrix to a safer model

!

[A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html)

A process model from the record to the controller
