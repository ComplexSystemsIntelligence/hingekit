> Builders for linear constraints on the local models of a hinge. Prior knowledge about a process is often a statement about its local linear models: an input can only raise the output, a gain lies in a known range, the dynamics…

Source: https://complexsystemsintelligence.github.io/hingekit/api/constraints.html

# Constraints

Builders for linear constraints on the local models of a hinge.

Prior knowledge about a process is often a statement about its local linear models: an input can only raise the output, a gain lies in a known range, the dynamics are the same in every operating region. Each of these is a linear condition on the parameters of a plane, so it can be imposed exactly while the hinge is identified.

A hinge has two planes. With `n` features the stacked parameter vector is

```python
theta = [a_1, ..., a_n, c,  a'_1, ..., a'_n, c']

```

The functions below return `(A,b)` pairs in this layout, ready for the `constraints` argument (`A@theta<=b`) or the `equality_constraints` argument (`A@theta==b`) of `hingekit.fit_hinge()` and `hingekit.HingingHyperplaneTree`. A tree applies them at every node, so every local model of the fitted tree satisfies them.

Prior knowledge as linear conditions on the local models.

## Functions

| [`coefficient_bounds`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.coefficient_bounds.html#hingekit.constraints.coefficient_bounds)(n_features, feature, *[, ...]) | Keep the coefficient of one feature within `[lower,upper]`in both planes. |
|---|---|
| [`combine`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.combine.html#hingekit.constraints.combine)(*constraints) | Stack several `(A,b)` pairs of the same kind into one. |
| [`gain_bounds`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.gain_bounds.html#hingekit.constraints.gain_bounds)(n_y, n_u, *[, lower, upper, margin]) | Bound the steady-state gain of every local model of a NARX model. |
| [`monotone`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.monotone.html#hingekit.constraints.monotone)(n_features, feature, *[, increasing]) | Make the model non-decreasing (or non-increasing) in one feature. |
| [`shared_coefficients`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.shared_coefficients.html#hingekit.constraints.shared_coefficients)(n_features, features) | Give both planes the same coefficients for the listed features. |
