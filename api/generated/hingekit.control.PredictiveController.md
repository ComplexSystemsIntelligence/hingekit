> Receding-horizon controller built on a NARX model and its local linearisation. The cost minimised at every sampling instant is with the prediction mathbf y = mathbf S,Δmathbf u + mathbf p split into the effect of the future moves…

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.PredictiveController.html

# hingekit.control.PredictiveController

classhingekit.control.PredictiveController(*model*, ***, *n_y*, *n_u*, *delay*, *horizon=9*, *control_horizon=2*, *move_penalty=1.0*, *error_filter=0.95*, *u_bounds=(0.0,1.0)*, *max_move=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/control.html#PredictiveController)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Receding-horizon controller built on a NARX model and its local linearisation.

The cost minimised at every sampling instant is

$$
J = \sum_{j=1}^{H_p} \bigl(w(k+j) - \hat y(k+j)\bigr)^2
    + \lambda \sum_{j=1}^{H_c} \Delta u(k+j-1)^2,
$$

with the prediction $\hat{\mathbf y} = \mathbf S\,\Delta\mathbf u + \mathbf p$ split into the effect of the future moves (step-response matrix $\mathbf S$ of the local linear model) and the free response $\mathbf p$ of the nonlinear model.

Parameters:

**model**fitted regressor

One-step-ahead NARX model with a `predict` method. Its regressors must be laid out as by `hingekit.narx_regressors()`.

**n_y, n_u, delay**int

Orders and dead time of the model.

**horizon**int, default=9

Prediction horizon $H_p$.

**control_horizon**int, default=2

Number of free input moves $H_c$.

**move_penalty**float, default=1.0

Weight $\lambda$ on the squared input moves.

**error_filter**float in (0, 1], default=0.95

Coefficient $\alpha$ of the first-order filter $e_f(k) = \alpha\,e(k) + (1-\alpha)\,e_f(k-1)$ applied to the model error $e(k) = y(k) - y_m(k)$, where $y_m$ is the output of the model running in parallel with the process. The filtered error shifts the setpoint; it is the only feedback path, and it removes the steady-state offset of an imperfect model. Smaller values make the loop slower and more robust.

**u_bounds**tuple (low, high), default=(0.0, 1.0)

Limits of the manipulated variable.

**max_move**float, optional

Limit on the size of a single move.

Attributes:

**error_**float

Current filtered model error.

**gain_**float

Steady-state gain of the local linear model used at the last call.

Notes

Because the internal model is simulated on its own outputs, it has to be stable in free run; check that with `hingekit.free_run()` before closing the loop.

control(*y_history*, *u_history*, *setpoint*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/control.html#PredictiveController.control)

Compute the input to apply now.

The controller carries the state of its internal model, so the method has to be called once per sampling instant, in order; call [`reset()`] before starting a new run.

Parameters:

**y_history**sequence of float

Measured outputs up to and including the current one, newest last.

**u_history**sequence of float

Inputs applied so far, newest last; its last element is the input of the previous sampling instant.

**setpoint**float or array-like

Reference for the output. A scalar is held over the prediction horizon. A sequence gives the references for the coming sampling instants `k+1,k+2,...` (its last value is held if it is shorter than the horizon), which lets the controller act ahead of a known setpoint change.

Returns:

float

The input for the current sampling instant, within `u_bounds`.

reset()[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/control.html#PredictiveController.reset)

Forget the internal model state and the filtered model error.

In the book

Explained in [Chapter 10, Dynamic systems, local linear models and predictive control](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html). Worked examples with parameter studies: [A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html#sphx-glr-auto-examples-book-ch10-dynamics-control-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use PredictiveController

!

[Model predictive control on the local linear models of a hinge tree](https://complexsystemsintelligence.github.io/hingekit/auto_examples/05_predictive_control.html)

Model predictive control on the local linear models of a hinge tree

!

[A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html)

A process model from the record to the controller
