> Model predictive control with a locally linearised NARX model. A piecewise-linear model is convenient for control because the linear model that is valid at the current operating point can simply be read off.

Source: https://complexsystemsintelligence.github.io/hingekit/api/control.html

# Predictive control

Model predictive control with a locally linearised NARX model.

A piecewise-linear model is convenient for control because the linear model that is valid at the current operating point can simply be read off. At every sampling instant the controller here does four things:

1. the nonlinear model predicts the *free response*, i.e. the future outputs if the input were held at its last value;

2. the local linear model supplies the step response, which describes the effect of future input moves;

3. a small quadratic programme finds the moves that minimise the predicted tracking error plus a penalty on the moves, subject to input constraints;

4. only the first move is applied (receding horizon).

Feedback comes from the internal model control scheme: the model runs in parallel with the process, driven by the same inputs, and the filtered difference between the measurement and the model output shifts the setpoint.

Model predictive controller scheduled by the local linear models.

## Classes

| [`PredictiveController`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.PredictiveController.html#hingekit.control.PredictiveController)(model, *, n_y, n_u, delay) | Receding-horizon controller built on a NARX model and its local linearisation. |
|---|---|

## Functions

| [`arx_step_response`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.arx_step_response.html#hingekit.control.arx_step_response)(a, b, delay, horizon) | Step response of the linear difference equation behind a NARX regressor. |
|---|---|
| [`local_linear_model`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.local_linear_model.html#hingekit.control.local_linear_model)(model, x, *[, step]) | Affine model `y~coef@x+intercept` of a regressor around the point `x`. |
| [`run_closed_loop`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.run_closed_loop.html#hingekit.control.run_closed_loop)(controller, process, ...[, ...]) | Run `controller` against `process` along a setpoint sequence. |
