> min of one-dimensional hinges max(0, direction * (x[feature] - knot)). The empty basis function is the constant 1. Value of every one-dimensional hinge, shape (n_samples, degree).

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.BasisFunction.html

# hingekit.adaptive.BasisFunction

classhingekit.adaptive.BasisFunction(*features=()*, *knots=()*, *directions=()*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/adaptive.html#BasisFunction)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

`min` of one-dimensional hinges `max(0,direction*(x[feature]-knot))`.

The empty basis function is the constant 1.

factors(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/adaptive.html#BasisFunction.factors)

Value of every one-dimensional hinge, shape `(n_samples,degree)`.

In the book

Described in Appendix A of the [book](https://complexsystemsintelligence.github.io/hingekit/book/index.html). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).
