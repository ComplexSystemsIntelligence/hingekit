> Identification record of the simulated electrical water heater. The heating signal is a random staircase: every level is held for 1 to max_hold samples and drawn so that a quarter of the levels sit at each end of the range, which…

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_water_heater.html

# hingekit.datasets.make_water_heater

hingekit.datasets.make_water_heater(*n_samples=1000*, ***, *flow=70.0*, *max_hold=11*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/datasets.html#make_water_heater)

Identification record of the simulated electrical water heater.

The heating signal is a random staircase: every level is held for 1 to `max_hold` samples and drawn so that a quarter of the levels sit at each end of the range, which excites the low-gain regions as well as the middle one. The record starts from the steady state of the first level. See [`hingekit.processes.WaterHeater`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.WaterHeater.html#hingekit.processes.WaterHeater) for the process.

Returns:

Bunch with the heating signal `u` and the outlet temperature `y` in

degrees Celsius, both of shape (n_samples,), and `sample_time` in seconds.

In the book

Explained in [Chapter 10, Dynamic systems, local linear models and predictive control](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html); also used in [Chapter 6](https://complexsystemsintelligence.github.io/hingekit/book/06-telling-the-model-what-is.html). Worked examples with parameter studies: [Prior knowledge as constraints, from a matrix to a safer model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html#sphx-glr-auto-examples-book-ch06-constraints-py), [A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html#sphx-glr-auto-examples-book-ch10-dynamics-control-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use make_water_heater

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

[Dynamic models with a structure: Hammerstein, Wiener, and fitting to the free run](https://complexsystemsintelligence.github.io/hingekit/auto_examples/13_structured_dynamics.html)

Dynamic models with a structure: Hammerstein, Wiener, and fitting to the free run

!

[Prior knowledge as constraints, from a matrix to a safer model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html)

Prior knowledge as constraints, from a matrix to a safer model

!

[A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html)

A process model from the record to the controller
