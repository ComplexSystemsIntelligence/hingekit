> Hinging hyperplane models identified by constrained fuzzy c-regression. A hinging hyperplane (Breiman, 1993) is the continuous piecewise-linear function formed by taking the maximum or the minimum of two hyperplanes.

Source: https://complexsystemsintelligence.github.io/hingekit/api/hinge.html

# Hinges and hinge trees

Hinging hyperplane models identified by constrained fuzzy c-regression.

A hinging hyperplane (Breiman, 1993) is the continuous piecewise-linear function formed by taking the maximum or the minimum of two hyperplanes. Kenesei and Abonyi (2013) showed that fuzzy c-regression with two clusters identifies exactly such a pair of local linear models, provided the two planes are constrained to cross inside the data, and that applying the idea recursively yields a binary regression tree with oblique, hinge-shaped splits.

Identification by fuzzy clustering with a crossing constraint; the tree estimator.

## Classes

| [`HingeFit`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeFit.html#hingekit.hinge.HingeFit)(hinge, membership, sse, condition, ...) | Result of [`fit_hinge()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.fit_hinge.html#hingekit.hinge.fit_hinge). |
|---|---|
| [`HingeFunction`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeFunction.html#hingekit.hinge.HingeFunction)(theta[, kind]) | A pair of hyperplanes joined along their intersection. |
| [`HingeNode`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeNode.html#hingekit.hinge.HingeNode)(node_id, depth, n_samples, hinge, ...) | One node of a [`HingingHyperplaneTree`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree). |
| [`HingingHyperplaneTree`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)([max_depth, growth, ...]) | Binary regression tree whose nodes are hinging hyperplanes. |

## Functions

| [`fit_hinge`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.fit_hinge.html#hingekit.hinge.fit_hinge)(X, y, *[, m, max_iter, tol, ...]) | Identify one hinging hyperplane by constrained fuzzy c-regression. |
|---|---|
