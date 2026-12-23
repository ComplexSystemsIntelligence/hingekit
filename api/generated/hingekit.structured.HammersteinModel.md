> Static piecewise-linear nonlinearity of the input, then linear dynamics. y(k) = sum_i a_i y(k-i) + sum_j b_j f(u(k-d-j+1)) + c with f(u) = w_0 u + sum_m w_m max(0, u - kappa_m).

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.HammersteinModel.html

# hingekit.structured.HammersteinModel

classhingekit.structured.HammersteinModel(*n_knots=4*, ***, *n_y=1*, *n_u=1*, *delay=1*, *sample_time=1.0*, *refine=True*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/structured.html#HammersteinModel)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Static piecewise-linear nonlinearity of the input, then linear dynamics.

`y(k)=sum_ia_iy(k-i)+sum_jb_jf(u(k-d-j+1))+c` with `f(u)=w_0u+sum_mw_mmax(0,u-kappa_m)`.

The model is identified in two steps. With the knots at quantiles of the input, the model is linear in the products `b_jw_m`; these are estimated by least squares and separated by a rank-one decomposition (the over-parameterisation method of Bai, 1998). All parameters, the knots included, are then refined by nonlinear least squares on the one-step-ahead error. The curve is scaled so that `sum_jb_j=1-sum_ia_i`: the linear part has unit gain and `f`*is* the steady-state curve up to the offset.

Parameters:

**n_knots**int, default=4

Number of hinges of the static curve.

**n_y, n_u, delay**int

Orders and dead time of the linear part.

**sample_time**float, default=1.0

**refine**bool, default=True

Whether to run the nonlinear refinement.

Attributes:

**a_, b_**ndarray

Coefficients of the linear part.

**c_**float

**weights_, knots_**ndarray

The static curve.

fit(*y*, *u*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/structured.html#HammersteinModel.fit)

Identify the model from a record.

linear_properties()[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/structured.html#HammersteinModel.linear_properties)

Gain, poles and time constants of the linear part.

nonlinearity(*u*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/structured.html#HammersteinModel.nonlinearity)

The static curve `f(u)`.

predict(*y*, *u*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/structured.html#HammersteinModel.predict)

One-step-ahead predictions of `y(k)` for `k>=lag`.

simulate(*y_init*, *u*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/structured.html#HammersteinModel.simulate)

Free run on the input `u` from the measured start `y_init`.

static_curve(*u_grid*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/structured.html#HammersteinModel.static_curve)

Steady-state output for constant inputs.

In the book

Explained in [Chapter 10, Dynamic systems, local linear models and predictive control](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html). Worked examples with parameter studies: [A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html#sphx-glr-auto-examples-book-ch10-dynamics-control-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use HammersteinModel

!

[Dynamic models with a structure: Hammerstein, Wiener, and fitting to the free run](https://complexsystemsintelligence.github.io/hingekit/auto_examples/13_structured_dynamics.html)

Dynamic models with a structure: Hammerstein, Wiener, and fitting to the free run

!

[A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html)

A process model from the record to the controller
