> Linear dynamics, then a static piecewise-linear nonlinearity of its output. x(k) = sum_i a_i x(k-i) + sum_j b_j u(k-d-j+1), y(k) = c + g(x(k)) with g(x) = w_0 x + sum_m w_m max(0, x - kappa_m).

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.WienerModel.html

# hingekit.structured.WienerModel

classhingekit.structured.WienerModel(*n_knots=4*, ***, *n_y=1*, *n_u=1*, *delay=1*, *sample_time=1.0*, *max_nfev=200*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/structured.html#WienerModel)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Linear dynamics, then a static piecewise-linear nonlinearity of its output.

`x(k)=sum_ia_ix(k-i)+sum_jb_ju(k-d-j+1)`, `y(k)=c+g(x(k))` with `g(x)=w_0x+sum_mw_mmax(0,x-kappa_m)`.

The intermediate signal `x` is not measured, so the model is fitted to the simulated output (output error) by nonlinear least squares, starting from a linear model. The linear part is scaled to unit gain, so `g` is the steady-state curve of the model. The record should start at rest.

Parameters:

**n_knots**int, default=4

**n_y, n_u, delay**int

**sample_time**float, default=1.0

**max_nfev**int, default=200

Attributes:

**a_, b_**ndarray

**c_**float

**weights_, knots_**ndarray

fit(*y*, *u*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/structured.html#WienerModel.fit)

Identify the model from a record.

linear_properties()[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/structured.html#WienerModel.linear_properties)

Gain, poles and time constants of the linear part.

nonlinearity(*x*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/structured.html#WienerModel.nonlinearity)

The static curve `g(x)` without the offset.

predict(*u*)

Output of the model for the input series `u`.

simulate(*u*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/structured.html#WienerModel.simulate)

Output of the model for the input series `u`.

static_curve(*u_grid*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/structured.html#WienerModel.static_curve)

Steady-state output for constant inputs.

In the book

Explained in [Chapter 10, Dynamic systems, local linear models and predictive control](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use WienerModel

!

[Dynamic models with a structure: Hammerstein, Wiener, and fitting to the free run](https://complexsystemsintelligence.github.io/hingekit/auto_examples/13_structured_dynamics.html)

Dynamic models with a structure: Hammerstein, Wiener, and fitting to the free run
