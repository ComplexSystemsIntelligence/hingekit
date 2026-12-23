> Adaptive hinging hyperplanes: hinges on single inputs, combined by min. Xu, Huang and Wang (2009) took the forward-backward search of multivariate adaptive regression splines (MARS, Friedman 1991) and replaced the product of…

Source: https://complexsystemsintelligence.github.io/hingekit/api/adaptive.html

# Adaptive hinges

Adaptive hinging hyperplanes: hinges on single inputs, combined by `min`.

Xu, Huang and Wang (2009) took the forward-backward search of multivariate adaptive regression splines (MARS, Friedman 1991) and replaced the product of one-dimensional hinges by their minimum. A basis function is then

$$
B(x) = \min\{\max(0, d_1 (x_{v_1} - k_1)), \dots, \max(0, d_q (x_{v_q} - k_q))\},
$$

which, unlike a product, is still piecewise linear. The model is a weighted sum of such functions. Three properties make it a tool of its own:

- the search *selects inputs*: an input no basis function uses has no effect;

- the model splits into an ANOVA decomposition: terms of one input, of two inputs, and so on, each of which can be drawn and read separately;

- every knot lies on a coordinate axis, so a region reads “x1 above 0.3 and x2 below 1.2”, not as an oblique inequality.

Adaptive hinging hyperplanes with input selection and an ANOVA decomposition.

## Classes

| [`AdaptiveHingeRegressor`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html#hingekit.adaptive.AdaptiveHingeRegressor)([max_terms, ...]) | Adaptive hinging hyperplanes (AHH): forward selection and backward deletion. |
|---|---|
| [`BasisFunction`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.BasisFunction.html#hingekit.adaptive.BasisFunction)([features, knots, directions]) | `min` of one-dimensional hinges `max(0,direction*(x[feature]-knot))`. |
