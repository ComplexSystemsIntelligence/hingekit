# Dynamic models

A static regressor becomes a model of a dynamic system when its inputs are past
outputs and past inputs of the system:

$$
y(k) = f\bigl(y(k-1), \dots, y(k-n_y),\ u(k-d), \dots, u(k-d-n_u+1)\bigr).
$$

This is the NARX structure. With a piecewise-linear $f$, every region holds an ordinary
linear ARX model, so the usual notions (gain, time constant, stability) apply region by
region.

## From a record to regressors

```python
from hingekit import HingingHyperplaneTree, narx_regressors
from hingekit.datasets import make_water_heater

record = make_water_heater(1000, random_state=0)  # heating signal u, outlet temperature y
X, target = narx_regressors(record.y, record.u, n_y=2, n_u=2, delay=3)
tree = HingingHyperplaneTree(max_depth=1, random_state=0).fit(X, target)
```

`narx_regressors` arranges the series into the columns
`[y(k-1), ..., y(k-n_y), u(k-delay), ..., u(k-delay-n_u+1)]` and the target `y(k)`.
`delay` is the dead time in samples: the newest input that can affect `y(k)`.

## One-step prediction and free run

A one-step-ahead prediction uses measured past outputs and is easy to get right. The
demanding test is the **free run**, in which the model is fed its own past outputs and
errors accumulate:

```python
from hingekit import free_run, rmse

test = make_water_heater(1000, random_state=1)
lag = 4  # max(n_y, delay + n_u - 1)
simulated = free_run(tree.predict, test.y[:lag], test.u, n_y=2, n_u=2, delay=3, clip=(0.0, 60.0))
rmse(test.y[lag:], simulated[lag:])
```

`free_run` accepts any function that maps a regressor row to a prediction, so models
from other libraries can be simulated in the same way. `clip` keeps a diverging model
from overflowing.

On the simulated water heater (`examples/04_dynamic_model.py`, RMSE in degrees Celsius):

<!-- numbers: 04_dynamic_model -->
| Model | Train | Test | Free run |
|---|---|---|---|
| Linear model | 0.0503 | 0.0505 | 0.732 |
| Hinge tree, 4 local models | 0.0298 | 0.0309 | 0.341 |
| Hinge tree, shared dynamics | 0.0281 | 0.0291 | 0.278 |
| Additive hinge model, 3 hinges | 0.0190 | 0.0204 | 0.114 |

The one-step errors differ by a factor of less than three; the free-run errors by more
than six. For a dynamic model, judge by the free run. Here the additive model simulates
best, which is typical: it is continuous everywhere, and a simulation crosses region
boundaries many times.

![Outlet temperature of the process and of three models in free run, with the heating signal below](../img/dynamic_free_run.png)

*Free run of three of the models on the test record, samples 100 to 520. From `examples/04_dynamic_model.py --plot`, drawn by `plotting.plot_simulation`.*

## Building in what is known

A process whose dynamics do not depend on the operating point, with a nonlinearity only
in the effect of the input, is a Hammerstein system. That knowledge is one line:

```python
from hingekit import constraints

shared = constraints.shared_coefficients(4, [0, 1])  # the two lagged outputs
hammerstein = HingingHyperplaneTree(max_depth=1, equality_constraints=shared, random_state=0).fit(
    X, target
)
print(hammerstein.describe(["y(k-1)", "y(k-2)", "u(k-3)", "u(k-4)"]))
```

<!-- numbers: 04_dynamic_model -->
In the table above this lowers the free-run error of the tree from 0.341 to 0.278.
Bounds on the steady-state gain are described on the [constraints](constraints.md) page.

## Practical notes

- **Choosing the orders.** Start from the smallest structure that a linear model
  simulates acceptably, then add the nonlinearity.
- **Dead time.** Too small a `delay` gives the model inputs that cannot yet have an
  effect; the corresponding coefficients come out near zero and waste parameters.
- **Excitation.** A piecewise-linear model can only place regions where the record has
  data. The input signal has to visit the whole operating range and hold each level
  long enough for the dynamics to show.
- **Errors in the regressors.** Lagged outputs are measured quantities;
  `estimation="tls"` of the [tree](hinge-tree.md) allows for noise in them.
