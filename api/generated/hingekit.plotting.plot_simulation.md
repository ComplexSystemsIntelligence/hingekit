> Measured output and the output of one or more models over time. For example the results of free_run for several models. Input signal, drawn in a second panel.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_simulation.html

# hingekit.plotting.plot_simulation

hingekit.plotting.plot_simulation(*measured*, *simulations*, *u=None*, ***, *window=None*, *colors=None*, *y_label='output'*, *u_label='input'*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/plotting.html#plot_simulation)

Measured output and the output of one or more models over time.

Parameters:

**measured**array-like of shape (n_samples,)

**simulations**mapping from a label to an array of shape (n_samples,)

For example the results of `free_run` for several models.

**u**array-like of shape (n_samples,), optional

Input signal, drawn in a second panel.

**window**slice, optional

Part of the record to draw.

**colors**sequence of str, optional

One colour per simulation; the palette `COLORS` in order by default.

**y_label, u_label**str

Axis labels.

Returns:

The matplotlib figure.

In the book

Explained in [Chapter 10, Dynamic systems, local linear models and predictive control](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html). Worked examples with parameter studies: [A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html#sphx-glr-auto-examples-book-ch10-dynamics-control-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use plot_simulation

!

[Identifying a nonlinear dynamic model: one-step prediction and free run](https://complexsystemsintelligence.github.io/hingekit/auto_examples/04_dynamic_model.html)

Identifying a nonlinear dynamic model: one-step prediction and free run

!

[A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html)

A process model from the record to the controller
