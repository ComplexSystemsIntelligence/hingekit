> Identification record of the simulated pH process. The NaOH flow rate is a random staircase inside flow_range (litres per minute); every level is held for 1 to max_hold samples. See hingekit.processes.PHProcess.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_ph_process.html

# hingekit.datasets.make_ph_process

hingekit.datasets.make_ph_process(*n_samples=1500*, ***, *flow_range=(505.0,525.0)*, *max_hold=30*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/datasets.html#make_ph_process)

Identification record of the simulated pH process.

The NaOH flow rate is a random staircase inside `flow_range` (litres per minute); every level is held for 1 to `max_hold` samples. See [`hingekit.processes.PHProcess`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.PHProcess.html#hingekit.processes.PHProcess).

Returns:

Bunch with the flow rate `u` and the pH `y`, both of shape

(n_samples,), and `sample_time` in minutes.

In the book

Described in Appendix C of the [book](https://complexsystemsintelligence.github.io/hingekit/book/index.html). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use make_ph_process

!

[A process whose gain changes by orders of magnitude: the pH of a stirred tank](https://complexsystemsintelligence.github.io/hingekit/auto_examples/10_ph_process.html)

A process whose gain changes by orders of magnitude: the pH of a stirred tank
