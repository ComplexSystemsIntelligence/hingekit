# C Data sets and process simulators

> The functions of hingekit.datasets generate the data of the examples. Each returns the inputs and the output, or for dynamic data a record with the series u and y; all take random_state.

Source: https://complexsystemsintelligence.github.io/hingekit/book/c-data-sets-and-process-simulators.html

## Appendix C
Data sets and process simulators

### C.1 Synthetic data

The functions of hingekit.datasets generate the data of the examples. Each returns the inputs and the output, or for dynamic data a record with the series u and y; all take random_state.

| Function | Data |
|---|---|
| [make_hinge ](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_hinge.html) | one hinge in one input with noise |
| [make_sine_product ](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_sine_product.html) | y=3sin ⁡(x1)sin ⁡(x2)on[−3,3]2 |
| [make_sinc_surface ](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_sinc_surface.html) | a two-input surface with one sharp peak |
| [make_piecewise_classes](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_piecewise_classes.html) | classes cut from the level lines of a hinge |
| [make_hammerstein ](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_hammerstein.html) | y(k+1)=0.9y(k)+0.1u(k)2with a random staircase input |
| [make_water_heater ](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_water_heater.html) | identification record of the water heater |
| [make_ph_process ](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_ph_process.html) | identification record of the pH process |

### C.2 The water heater

The class processes.[WaterHeater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.WaterHeater.html) simulates a laboratory electrical water heater [[2], [24]]. Water flows through a pair of pipes that contain a cartridge heater. The manipulated variable is the heating signal u∈[0,1], the controlled variable the outlet temperature. The power of the heater is a static nonlinear function of the signal,

| Q(u)=QM[u−sin⁡(2πu)2π], | (C.1) |
|---|---|

followed by linear heat-transfer dynamics: heat balances for the cartridge, the water and the pipe wall, with the pipe divided into compartments. The process is therefore of Hammerstein type; its gain, the derivative QM[1−cos ⁡(2πu)] times a constant, is zero at both ends of the input range and largest in the middle. The sampling period is two seconds and the transport delay of the signal four seconds. Between two samples the balances are linear, and the simulator advances the state with the exact matrix exponential. The methods reset(u), step(u) and static_output(u) run and characterise the process.

### C.3 The pH process

The class processes.[PHProcess](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.PHProcess.html) simulates the neutralisation of acetic acid with sodium hydroxide in a continuous stirred tank [[32]]. The manipulated variable is the flow rate of the base, the controlled variable the pH in the tank. The concentrations follow linear mixing balances; the pH follows from them through the electroneutrality condition, a static relation that is very steep near the equivalence point. The process is of Wiener type, with a gain that changes by more than an order of magnitude over the operating range.

The function [make_ph_process](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_ph_process.html) excites the simulator with a random sequence of steps of the base flow and returns the record. The method static_output gives the titration curve, which the figures of chapter [10] use as the reference.
