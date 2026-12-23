> Optional plotting helpers; they need matplotlib (pip install hingekit[plot]). All helpers draw with the same small palette. style() applies the matching axes and grid settings to anything else that is drawn inside it:

Source: https://complexsystemsintelligence.github.io/hingekit/api/plotting.html

# Plotting

Optional plotting helpers; they need matplotlib (`pipinstallhingekit[plot]`).

All helpers draw with the same small palette. `style()` applies the matching axes and grid settings to anything else that is drawn inside it:

```python
from hingekit import plotting

with plotting.style():
    ax = plotting.plot_regions_2d(tree, [-1, -1], [1, 1])
    ax.figure.savefig("regions.png", dpi=150)

```

The figures of the book and the examples.

## Functions

| [`plot_additive_units_1d`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_additive_units_1d.html#hingekit.plotting.plot_additive_units_1d)(model, X[, y]) | An additive hinge model with one input, and the parts it is the sum of. |
|---|---|
| [`plot_closed_loop`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_closed_loop.html#hingekit.plotting.plot_closed_loop)(setpoint, runs, *[, ...]) | Setpoint, controlled output and input of one or more closed-loop runs. |
| [`plot_decision_regions_2d`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_decision_regions_2d.html#hingekit.plotting.plot_decision_regions_2d)(model, X, y, *[, ...]) | Predicted classes of a classifier with two inputs, with the data on top. |
| [`plot_drift`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_drift.html#hingekit.plotting.plot_drift)(report[, ax]) | Share of the samples per region: reference data against new data. |
| [`plot_error_reduction`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_error_reduction.html#hingekit.plotting.plot_error_reduction)(result[, ax]) | Bar chart of error reduction ratios on a logarithmic axis, most important first. |
| [`plot_gate_map`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_gate_map.html#hingekit.plotting.plot_gate_map)(coords[, labels, ax, share]) | Scatter plot of the map returned by `FuzzyHingeModel.gate_map`. |
| [`plot_hinge_tree_1d`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_hinge_tree_1d.html#hingekit.plotting.plot_hinge_tree_1d)(tree, X, y[, ax]) | Data, model output and hinge positions of a tree with a single input. |
| [`plot_intervals`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_intervals.html#hingekit.plotting.plot_intervals)(x, prediction, lower, upper) | A prediction with its interval along one coordinate, optionally with data. |
| [`plot_memberships`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_memberships.html#hingekit.plotting.plot_memberships)(model, X, *[, gates, ...]) | The univariate fuzzy sets of the gates of a hinge model, one panel per input. |
| [`plot_pruning_path`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_pruning_path.html#hingekit.plotting.plot_pruning_path)(path[, ax, chosen]) | Validation error along the pruning sequence of a tree. |
| [`plot_regions_2d`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_regions_2d.html#hingekit.plotting.plot_regions_2d)(model, lower, upper, *[, X, ...]) | Map of the regions in which a model with two inputs is linear. |
| [`plot_simulation`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_simulation.html#hingekit.plotting.plot_simulation)(measured, simulations[, u, ...]) | Measured output and the output of one or more models over time. |
| [`plot_static_curve`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_static_curve.html#hingekit.plotting.plot_static_curve)(grid, curves[, ax, ...]) | Steady-state curves of several models over one input grid; the first is the reference. |
| [`plot_tree_1d`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_tree_1d.html#hingekit.plotting.plot_tree_1d)(tree, X, y, *[, y_true, ...]) | A tree with one input, drawn as a tree: one small panel per node. |
| [`style`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html#hingekit.plotting.style)() | Context manager with the chart settings used in the documentation. |
