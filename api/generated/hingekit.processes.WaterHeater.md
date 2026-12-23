> Simulation model of a laboratory electrical water heater. Water flows through a pair of pipes that contain a cartridge heater.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.WaterHeater.html

# hingekit.processes.WaterHeater

classhingekit.processes.WaterHeater(*flow=70.0*, ***, *sample_time=2.0*, *dead_time=4.0*, *n_compartments=8*, *max_power=2017.0*, *inlet_temperature=11.8*, *ambient_temperature=21.6*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/processes.html#WaterHeater)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Simulation model of a laboratory electrical water heater.

Water flows through a pair of pipes that contain a cartridge heater. The manipulated variable is the heating signal $u \in [0, 1]$ and the controlled variable is the outlet temperature. The heater power is a static nonlinear function of the signal,

$$
Q(u) = Q_M \left[u - \frac{\sin(2\pi u)}{2\pi}\right],
$$

followed by linear heat-transfer dynamics, so the process is of Hammerstein type: its gain is small near both ends of the input range and large in the middle.

The model is the one described by Kenesei and Abonyi (2015): heat balances for the cartridge, the water and the pipe wall, with the pipe divided into compartments of equal volume. Between two sampling instants the input is constant and the balances are linear, so the state is advanced with the exact matrix exponential rather than a numerical integrator.

Parameters:

**flow**float, default=70.0

Water flow rate in litres per hour.

**sample_time**float, default=2.0

Sampling period in seconds.

**dead_time**float, default=4.0

Transport delay of the heating signal in seconds; a multiple of `sample_time`.

**n_compartments**int, default=8

**max_power**float, default=2017.0

$Q_M$ in watts.

**inlet_temperature, ambient_temperature**float, default=11.8, 21.6

In degrees Celsius.

Attributes:

**state**ndarray of shape (3 * n_compartments,)

Temperatures of the cartridge, the water and the wall, compartment by compartment along the pipe.

**output**float

Current outlet temperature.

Notes

With the default settings the output at sample `k` responds to inputs up to `u(k-3)`: two samples of dead time plus the sampling delay. A NARX model of the heater therefore uses `delay=3`.

References

T. Kenesei, J. Abonyi, *Interpretability of Computational Intelligence-Based Regression Models*, SpringerBriefs in Computer Science, Springer, 2015 (appendix: model of the electrical water heater).

Examples

```
>>> from hingekit.processes import WaterHeater
>>> heater = WaterHeater()
>>> round(float(heater.static_output(0.5)), 1)
24.9

```

heating_power(*u*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/processes.html#WaterHeater.heating_power)

Power of the cartridge heater in watts for the heating signal `u`.

reset(*u=0.0*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/processes.html#WaterHeater.reset)

Put the process in the steady state of the heating signal `u`; return the output.

simulate(*u*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/processes.html#WaterHeater.simulate)

Apply the input sequence `u` and return the outlet temperature series.

`y[k]` is the temperature at the instant `u[k]` is applied, so `y[0]` is the output before the call and the two series are aligned like measured data. The process is left at the end of the sequence.

static_output(*u*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/processes.html#WaterHeater.static_output)

Steady-state outlet temperature for the heating signal `u` (vectorised).

steady_state(*u*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/processes.html#WaterHeater.steady_state)

State the process settles at when the heating signal is held at `u`.

step(*u*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/processes.html#WaterHeater.step)

Apply `u` for one sampling period and return the new outlet temperature.

Values outside `[0,1]` are clipped, as the actuator would do.

In the book

Explained in [Chapter 10, Dynamic systems, local linear models and predictive control](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html). Worked examples with parameter studies: [A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html#sphx-glr-auto-examples-book-ch10-dynamics-control-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use WaterHeater

!

[Identifying a nonlinear dynamic model: one-step prediction and free run](https://complexsystemsintelligence.github.io/hingekit/auto_examples/04_dynamic_model.html)

Identifying a nonlinear dynamic model: one-step prediction and free run

!

[Model predictive control on the local linear models of a hinge tree](https://complexsystemsintelligence.github.io/hingekit/auto_examples/05_predictive_control.html)

Model predictive control on the local linear models of a hinge tree

!

[A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html)

A process model from the record to the controller
