> Bound the steady-state gain of every local model of a NARX model. The regressors are laid out as by hingekit.narx_regressors(): n_y past outputs followed by n_u past inputs.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.gain_bounds.html

# hingekit.constraints.gain_bounds

hingekit.constraints.gain_bounds(*n_y*, *n_u*, ***, *lower=None*, *upper=None*, *margin=0.001*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/constraints.html#gain_bounds)

Bound the steady-state gain of every local model of a NARX model.

The regressors are laid out as by `hingekit.narx_regressors()`: `n_y` past outputs followed by `n_u` past inputs. A plane $y(k) = \sum_i a_i y(k-i) + \sum_j b_j u(k-d-j+1) + c$ has the steady-state gain $K = \sum_j b_j / (1 - \sum_i a_i)$. For $\sum_i a_i < 1$ the conditions $K \le K_{max}$ and $K \ge K_{min}$ are linear in the parameters, which is how they are imposed here; $\sum_i a_i \le 1 - \text{margin}$ is added so that the assumption holds.

Parameters:

**n_y, n_u**int

Numbers of past outputs and past inputs among the regressors.

**lower, upper**float, optional

Bounds on the gain; at least one is required.

**margin**float, default=1e-3

Distance kept between the sum of the output coefficients and 1.

Returns:

(A, b) for the `constraints` argument.

In the book

Explained in [Chapter 6, Telling the model what is known](https://complexsystemsintelligence.github.io/hingekit/book/06-telling-the-model-what-is.html). Worked examples with parameter studies: [Prior knowledge as constraints, from a matrix to a safer model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html#sphx-glr-auto-examples-book-ch06-constraints-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use gain_bounds

!

[Prior knowledge as constraints on the local linear models](https://complexsystemsintelligence.github.io/hingekit/auto_examples/03_constraints.html)

Prior knowledge as constraints on the local linear models

!

[Prior knowledge as constraints, from a matrix to a safer model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html)

Prior knowledge as constraints, from a matrix to a safer model
