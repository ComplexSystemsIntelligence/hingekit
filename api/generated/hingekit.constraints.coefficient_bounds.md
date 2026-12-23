> Keep the coefficient of one feature within [lower, upper] in both planes. Number of features of the model. Column index of the feature. Bounds on the coefficient; at least one is required.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.coefficient_bounds.html

# hingekit.constraints.coefficient_bounds

hingekit.constraints.coefficient_bounds(*n_features*, *feature*, ***, *lower=None*, *upper=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/constraints.html#coefficient_bounds)

Keep the coefficient of one feature within `[lower,upper]` in both planes.

Parameters:

**n_features**int

Number of features of the model.

**feature**int

Column index of the feature.

**lower, upper**float, optional

Bounds on the coefficient; at least one is required.

Returns:

(A, b) for the `constraints` argument.

In the book

Explained in [Chapter 6, Telling the model what is known](https://complexsystemsintelligence.github.io/hingekit/book/06-telling-the-model-what-is.html); also used in [Chapter 10](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html). Worked examples with parameter studies: [Prior knowledge as constraints, from a matrix to a safer model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html#sphx-glr-auto-examples-book-ch06-constraints-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use coefficient_bounds

!

[A process whose gain changes by orders of magnitude: the pH of a stirred tank](https://complexsystemsintelligence.github.io/hingekit/auto_examples/10_ph_process.html)

A process whose gain changes by orders of magnitude: the pH of a stirred tank

!

[Prior knowledge as constraints, from a matrix to a safer model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html)

Prior knowledge as constraints, from a matrix to a safer model
