> Setpoint, controlled output and input of one or more closed-loop runs. For example the results of run_closed_loop for several controllers. One colour per run; the palette COLORS in order by default.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_closed_loop.html

# hingekit.plotting.plot_closed_loop

hingekit.plotting.plot_closed_loop(*setpoint*, *runs*, ***, *colors=None*, *y_label='output'*, *u_label='input'*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/plotting.html#plot_closed_loop)

Setpoint, controlled output and input of one or more closed-loop runs.

Parameters:

**setpoint**array-like of shape (n_steps,)

**runs**mapping from a label to `(output,input)`

For example the results of `run_closed_loop` for several controllers.

**colors**sequence of str, optional

One colour per run; the palette `COLORS` in order by default.

**y_label, u_label**str

Axis labels.

Returns:

The matplotlib figure.

In the book

Explained in [Chapter 10, Dynamic systems, local linear models and predictive control](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html). Worked examples with parameter studies: [A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html#sphx-glr-auto-examples-book-ch10-dynamics-control-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use plot_closed_loop

!

[Model predictive control on the local linear models of a hinge tree](https://complexsystemsintelligence.github.io/hingekit/auto_examples/05_predictive_control.html)

Model predictive control on the local linear models of a hinge tree

!

[A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html)

A process model from the record to the controller
