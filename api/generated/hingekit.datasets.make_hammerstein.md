> Hammerstein system: a static nonlinearity followed by linear dynamics. v(k) = u(k)**2 feeds the first-order system y(k+1) = 0.9 y(k) + 0.1 v(k).

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_hammerstein.html

# hingekit.datasets.make_hammerstein

hingekit.datasets.make_hammerstein(*n_samples=500*, ***, *hold=5*, *amplitude=2.0*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/datasets.html#make_hammerstein)

Hammerstein system: a static nonlinearity followed by linear dynamics.

`v(k)=u(k)**2` feeds the first-order system `y(k+1)=0.9y(k)+0.1v(k)`. The input is a random signal, uniform on `[-amplitude,amplitude]`, held for `hold` samples.

Returns:

Bunch with the series `u` and `y` of shape (n_samples,).

In the book

Described in Appendix C of the [book](https://complexsystemsintelligence.github.io/hingekit/book/index.html). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use make_hammerstein

!

[Dynamic models with a structure: Hammerstein, Wiener, and fitting to the free run](https://complexsystemsintelligence.github.io/hingekit/auto_examples/13_structured_dynamics.html)

Dynamic models with a structure: Hammerstein, Wiener, and fitting to the free run
