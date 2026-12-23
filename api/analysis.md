> Exact analysis of piecewise-linear models. A hinge model is linear inside each of a finite number of polyhedral regions.

Source: https://complexsystemsintelligence.github.io/hingekit/api/analysis.html

# Analysis of regions

Exact analysis of piecewise-linear models.

A hinge model is linear inside each of a finite number of polyhedral regions. Listing the regions turns questions about the model into questions about a list: where it is largest, whether it ever decreases in an input, how steep it can be. For most model classes such questions are answered by sampling; here they are answered exactly, with a linear programme per region where one is needed.

The functions accept the trees and the sums of hinges of this package (and any other object with `hinges_` and `signs_`), and the generalised hinge models.

Linear regions, exact extrema, monotonicity, Lipschitz constant, continuity.

## Classes

| [`Region`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.Region.html#hingekit.analysis.Region)(A, b, coef, intercept, label[, n_samples]) | A polyhedron `A@x<=b`on which the model is `coef@x+intercept`. |
|---|---|

## Functions

| [`continuity_gaps`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.continuity_gaps.html#hingekit.analysis.continuity_gaps)(model, X, *[, eps]) | Size of the jumps of a hinge tree across its splits. |
|---|---|
| [`extrema`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.extrema.html#hingekit.analysis.extrema)(model, bounds[, X, max_hinges]) | Smallest and largest value of the model on a box, and where they are taken. |
| [`linear_regions`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.linear_regions.html#hingekit.analysis.linear_regions)(model[, X, bounds, max_hinges]) | The polyhedral regions of a hinge model and the linear model in each. |
| [`lipschitz_constant`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.lipschitz_constant.html#hingekit.analysis.lipschitz_constant)(regions[, ord]) | Largest gradient norm over the regions. |
| [`region_ids`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.region_ids.html#hingekit.analysis.region_ids)(model, X) | A label of the linear region every sample falls into, as an array of `str`. |
| [`region_table`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.region_table.html#hingekit.analysis.region_table)(regions[, feature_names]) | One record per region: label, number of samples, and the local model. |
| [`verify_monotone`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.verify_monotone.html#hingekit.analysis.verify_monotone)(model, feature, *[, ...]) | Check whether a model is monotone in one input. |
