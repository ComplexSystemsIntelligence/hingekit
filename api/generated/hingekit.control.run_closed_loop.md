> Run controller against process along a setpoint sequence. The process must offer an output attribute with the current measurement and a step(u) method that applies an input for one sampling period, as…

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.run_closed_loop.html

# hingekit.control.run_closed_loop

hingekit.control.run_closed_loop(*controller*, *process*, *setpoint*, ***, *u_start*, *preview=False*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/control.html#run_closed_loop)

Run `controller` against `process` along a setpoint sequence.

The process must offer an `output` attribute with the current measurement and a `step(u)` method that applies an input for one sampling period, as [`hingekit.processes.WaterHeater`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.WaterHeater.html#hingekit.processes.WaterHeater) does. The process is taken as it is; put it in the desired initial state beforehand. `u_start` is the input that was applied before the run and fills the controller’s input history. With `preview=True` the controller is given the coming setpoints over its prediction horizon instead of the current one, as a controller with a known reference trajectory would be.

Returns:

**y, u**ndarray of shape (n_steps,)

Measured output at every instant and the input applied at that instant.

In the book

Explained in [Chapter 10, Dynamic systems, local linear models and predictive control](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html). Worked examples with parameter studies: [A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html#sphx-glr-auto-examples-book-ch10-dynamics-control-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use run_closed_loop

!

[Model predictive control on the local linear models of a hinge tree](https://complexsystemsintelligence.github.io/hingekit/auto_examples/05_predictive_control.html)

Model predictive control on the local linear models of a hinge tree

!

[A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html)

A process model from the record to the controller
