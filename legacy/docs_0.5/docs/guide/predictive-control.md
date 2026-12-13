# Predictive control with local linear models

A piecewise-linear model is convenient in model-based control because the linear model
that is valid at the current operating point does not have to be computed: it is read
off the model. `PredictiveController` uses this to run a linear predictive controller
whose model follows the process through its operating range.

## The algorithm

At every sampling instant the controller minimises

$$
J = \sum_{j=1}^{H_p}\bigl(w(k+j) - \hat y(k+j)\bigr)^2
  + \lambda \sum_{j=1}^{H_c} \Delta u(k+j-1)^2
$$

subject to limits on the input and, optionally, on the size of a move. The prediction is
split into two parts, $\hat{\mathbf y} = \mathbf S\,\Delta\mathbf u + \mathbf p$:

- the **free response** $\mathbf p$ is what the nonlinear model predicts if the input is
  held at its last value;
- the **step-response matrix** $\mathbf S$ describes the effect of the future moves and
  is built from the local linear model at the current operating point
  (`local_linear_model`, `arx_step_response`).

The cost is then quadratic in the moves and is solved exactly by a small quadratic
programme. Only the first move is applied, and the calculation is repeated at the next
instant with a new local model.

Feedback comes from internal model control. The model runs in parallel with the
process, driven by the same inputs, and the difference between measurement and model
output is filtered,

$$
e_f(k) = \alpha\,e(k) + (1 - \alpha)\,e_f(k-1),
$$

and subtracted from the setpoint. This removes the steady-state offset of an imperfect
model; a smaller $\alpha$ trades speed for robustness.

## Usage

```python
import numpy as np
from hingekit import HingingHyperplaneTree, PredictiveController, narx_regressors, run_closed_loop
from hingekit.datasets import make_water_heater
from hingekit.processes import WaterHeater

record = make_water_heater(1000, random_state=0)
X, target = narx_regressors(record.y, record.u, n_y=2, n_u=2, delay=3)
tree = HingingHyperplaneTree(max_depth=1, random_state=0).fit(X, target)

controller = PredictiveController(
    tree,
    n_y=2,
    n_u=2,
    delay=3,
    horizon=9,  # H_p
    control_horizon=2,  # H_c
    move_penalty=20.0,  # lambda
    error_filter=0.95,  # alpha
    u_bounds=(0.0, 1.0),
)

heater = WaterHeater()
heater.reset(0.5)
setpoint = np.repeat([25.0, 30.0], 60)
y, u = run_closed_loop(controller, heater, setpoint, u_start=0.5, preview=True)
```

`run_closed_loop` is a convenience for simulations. In an application, call
`controller.control(y_history, u_history, setpoint)` once per sampling instant with the
measurements and the inputs applied so far; it returns the input to apply now. With
`preview=True`, or with a sequence passed as `setpoint`, the controller is told the
coming references and starts to move before a known setpoint change.

| Parameter | Default | Meaning |
|---|---|---|
| `n_y`, `n_u`, `delay` | required | Structure of the NARX model, as in `narx_regressors`. |
| `horizon` | `9` | Prediction horizon $H_p$; at least the dead time. |
| `control_horizon` | `2` | Number of free moves $H_c$. |
| `move_penalty` | `1.0` | $\lambda$; larger values give calmer inputs. |
| `error_filter` | `0.95` | $\alpha$ of the model-error filter, in (0, 1]. |
| `u_bounds`, `max_move` | `(0, 1)`, `None` | Limits on the input and on a single move. Both hold exactly, for any control horizon. An input that starts outside the bounds comes back by `max_move` per step. |

## Which models can drive it

Any one-step-ahead NARX model with a `predict` method. The local linear model is taken

- exactly from `local_models` for the estimators of this package,
- from `coef_` and `intercept_` for fitted linear models, after a check that the two
  reproduce `predict`: a model with a link function, such as a Poisson regressor, has a
  `coef_` as well and is not linear in its inputs,
- by central finite differences for any other regressor.

Two requirements follow from the scheme. The model must be stable when simulated on its
own output (check with `free_run`), because the internal model runs in parallel with the
process. And the local model must be meaningful at every operating point the loop
visits; [gain bounds](constraints.md) are a direct way of ensuring that.

## What to expect

`hingekit.processes.WaterHeater` simulates water flowing through a pair of pipes that
contain a cartridge heater. The heater power is a static nonlinear function of the
heating signal $u \in [0, 1]$,

$$
Q(u) = Q_M\left[u - \frac{\sin(2\pi u)}{2\pi}\right],
$$

followed by linear heat-transfer dynamics. The gain of the process is small near both
ends of the input range and large in the middle, and the outlet temperature spans 14.5
to 35.3 °C at the default flow rate.

![Steady-state gain against heating signal: a smooth bump for the process, a flat line for the linear model and steps for the two hinge models](../img/dynamic_gains.png)

<!-- numbers: 04_dynamic_model -->
*The steady-state gain along the operating range: the process, and what three models show a controller. One linear model has one gain, 22.9; the hinge tree has 4.7, 30.5 and 1.1. From `examples/04_dynamic_model.py --plot`.*

`examples/05_predictive_control.py` runs the same controller with three models through
setpoints of 25, 34, 25, 16, 25 and 34 °C:

<!-- numbers: 05_predictive_control -->
| Model in the controller | SSE | CE | Overshoot at 34 °C | Undershoot at 16 °C |
|---|---|---|---|---|
| Linear model | 700 | 0.83 | 0.71 | 0.78 |
| Hinge tree, 4 local models | 679 | 0.88 | 0.33 | 0.19 |
| Hinge tree, shared dynamics | 702 | 0.85 | 0.13 | 0.19 |

SSE is the sum of squared tracking errors and CE the sum of squared input moves. The
tracking errors are close, because they are dominated by the setpoint steps themselves.
The difference is at the two outer setpoints. A single line through the static curve is
right in the middle of the range and wrong at 34 and 16 °C, so the controller with the
linear model arrives there with the input still too far out and overshoots until the
model-error feedback pulls it back. The trees follow the bend of the curve and arrive
with nearly the right input.

![Setpoint steps and the outlet temperature under two controllers, with the heating signal below](../img/control_closed_loop.png)

*The closed loop with the linear model and with the hinge tree of four local models. From `examples/05_predictive_control.py --plot`, drawn by `plotting.plot_closed_loop`.*
