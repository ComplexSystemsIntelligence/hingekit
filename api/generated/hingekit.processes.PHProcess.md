> Neutralisation of acetic acid with sodium hydroxide in a stirred tank. A stream of acetic acid and a stream of NaOH enter a tank of constant volume.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.PHProcess.html

# hingekit.processes.PHProcess

classhingekit.processes.PHProcess(*acid_flow=81.0*, ***, *volume=1000.0*, *acid_concentration=0.32*, *base_concentration=0.05*, *sample_time=0.2*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/processes.html#PHProcess)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Neutralisation of acetic acid with sodium hydroxide in a stirred tank.

A stream of acetic acid and a stream of NaOH enter a tank of constant volume. The manipulated variable is the flow rate of NaOH and the output is the pH of the tank. The balances of sodium and of total acetate are linear; the pH follows from them through the acid-base equilibrium and electroneutrality, a cubic equation in the hydrogen ion concentration. The result is the classical titration curve: flat far from the equivalence point and very steep around it, so the gain of the process changes by orders of magnitude over a few litres per minute.

The model and its parameters are those of Bhat and McAvoy (1990), as used by Kenesei and Abonyi (2015).

Parameters:

**acid_flow**float, default=81.0

Flow rate of acetic acid in litres per minute.

**volume**float, default=1000.0

Volume of the tank in litres.

**acid_concentration, base_concentration**float, default=0.32, 0.05

Inlet concentrations in mol per litre.

**sample_time**float, default=0.2

Sampling period in minutes.

Attributes:

**state**ndarray of shape (2,)

Concentrations of sodium and of total acetate in the tank.

**output**float

Current pH.

ph(*sodium*, *acetate*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/processes.html#PHProcess.ph)

pH for given concentrations of sodium and total acetate (vectorised).

reset(*base_flow=515.0*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/processes.html#PHProcess.reset)

Put the tank in the steady state of `base_flow`; return the pH.

simulate(*base_flow*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/processes.html#PHProcess.simulate)

Apply the sequence of flow rates and return the pH series.

static_output(*base_flow*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/processes.html#PHProcess.static_output)

Steady-state pH for the NaOH flow rate `base_flow` (vectorised).

step(*base_flow*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/processes.html#PHProcess.step)

Apply `base_flow` for one sampling period and return the new pH.

In the book

Described in Appendix C of the [book](https://complexsystemsintelligence.github.io/hingekit/book/index.html). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use PHProcess

!

[A process whose gain changes by orders of magnitude: the pH of a stirred tank](https://complexsystemsintelligence.github.io/hingekit/auto_examples/10_ph_process.html)

A process whose gain changes by orders of magnitude: the pH of a stirred tank
