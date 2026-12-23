> A pair of hyperplanes joined along their intersection. Parameters of the two planes; the intercept is the last entry of a row. Whether the hinge is the upper (convex) or the lower (concave) envelope of the two planes.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeFunction.html

# hingekit.hinge.HingeFunction

classhingekit.hinge.HingeFunction(*theta*, *kind='max'*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/hinge.html#HingeFunction)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A pair of hyperplanes joined along their intersection.

Attributes:

**theta**ndarray of shape (2, n_features + 1)

Parameters of the two planes; the intercept is the last entry of a row.

**kind**{“max”, “min”}

Whether the hinge is the upper (convex) or the lower (concave) envelope of the two planes.

active_parameters(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/hinge.html#HingeFunction.active_parameters)

Parameters of the plane that is active at each sample, `(n_samples,n+1)`.

first_plane_active(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/hinge.html#HingeFunction.first_plane_active)

Boolean mask of the samples on the side where plane 1 is the active one.

propertyis_linear

True when both planes coincide, i.e. the model is a single plane.

planes(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/hinge.html#HingeFunction.planes)

Value of both planes, shape `(n_samples,2)`.

In the book

Explained in [Chapter 2, Finding one hinge](https://complexsystemsintelligence.github.io/hingekit/book/02-finding-one-hinge.html). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use HingeFunction

!

[Finding one hinge, step by step](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch02_one_hinge.html)

Finding one hinge, step by step
