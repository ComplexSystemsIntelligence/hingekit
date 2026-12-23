> Generalised hinge models: maxima of several planes and their sums. A hinge is the maximum (or minimum) of two planes. Sums of such hinges cannot represent every continuous piecewise-linear function of more than one input.

Source: https://complexsystemsintelligence.github.io/hingekit/api/general.html

# Generalised hinges

Generalised hinge models: maxima of several planes and their sums.

A hinge is the maximum (or minimum) of *two* planes. Sums of such hinges cannot represent every continuous piecewise-linear function of more than one input. Wang and Sun (2005) showed that allowing up to `n+1` planes inside each maximum removes the limit: the generalised hinging hyperplane (GHH) model

$$
f(x) = \sum_{m=1}^{M} s_m \max_{j = 1..r_m} x_e^T \theta_{m,j},
\qquad s_m \in \{+1, -1\},
$$

represents all of them. Two special cases have names of their own:

- one unit with `s=+1` is *max-affine* (convex) regression,

- one convex and one concave unit is a *difference of convex* (DC) model, which already represents every continuous piecewise-linear function.

All three estimators here share one fitting engine: alternating least squares on the partition that the maxima induce (the hinge-finding algorithm for several planes) to get close, then Levenberg-Marquardt on all parameters.

Max-affine, difference-of-convex and generalised hinging hyperplane models.

## Classes

| [`DCHingeRegressor`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.DCHingeRegressor.html#hingekit.general.DCHingeRegressor)([n_convex, n_concave, ...]) | Difference of two convex piecewise-linear functions. |
|---|---|
| [`GeneralizedHingeRegressor`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.GeneralizedHingeRegressor.html#hingekit.general.GeneralizedHingeRegressor)([n_units, order, ...]) | Sum of generalised hinges: every unit is the max or min of several planes. |
| [`MaxAffineRegressor`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.MaxAffineRegressor.html#hingekit.general.MaxAffineRegressor)([n_pieces, convex, ...]) | Convex (or concave) piecewise-linear regression: the maximum of `n_pieces` planes. |
