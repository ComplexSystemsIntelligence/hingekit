> Fuzzy partition of the samples between the two local models. Sum of squared errors of the hinge on the data. Agreement between the crisp split made by the hinge and the fuzzy partition;

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeFit.html

# hingekit.hinge.HingeFit

classhingekit.hinge.HingeFit(*hinge*, *membership*, *sse*, *condition*, *n_iter*, *converged*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/hinge.html#HingeFit)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Result of [`fit_hinge()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.fit_hinge.html#hingekit.hinge.fit_hinge).

Attributes:

**hinge**HingeFunction

**membership**ndarray of shape (n_samples, 2)

Fuzzy partition of the samples between the two local models.

**sse**float

Sum of squared errors of the hinge on the data.

**condition**float

Agreement between the crisp split made by the hinge and the fuzzy partition; 1 means the hinge does not override the memberships.

**n_iter**int

**converged**bool

In the book

Explained in [Chapter 2, Finding one hinge](https://complexsystemsintelligence.github.io/hingekit/book/02-finding-one-hinge.html). Worked examples with parameter studies: [Finding one hinge, step by step](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch02_one_hinge.html#sphx-glr-auto-examples-book-ch02-one-hinge-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use HingeFit

!

[Hinging hyperplane tree: from one hinge to a piecewise-linear surface](https://complexsystemsintelligence.github.io/hingekit/auto_examples/01_quickstart.html)

Hinging hyperplane tree: from one hinge to a piecewise-linear surface

!

[Finding one hinge, step by step](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch02_one_hinge.html)

Finding one hinge, step by step
