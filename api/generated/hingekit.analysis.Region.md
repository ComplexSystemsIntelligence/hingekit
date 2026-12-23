> A polyhedron A @ x <= b on which the model is coef @ x + intercept. label names the region: (leaf, side) in a tree, the activation pattern in a sum of hinges. n_samples counts the samples of the data that was passed, or is -1.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.Region.html

# hingekit.analysis.Region

classhingekit.analysis.Region(*A*, *b*, *coef*, *intercept*, *label*, *n_samples=-1*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/analysis.html#Region)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A polyhedron `A@x<=b` on which the model is `coef@x+intercept`.

`label` names the region: `(leaf,side)` in a tree, the activation pattern in a sum of hinges. `n_samples` counts the samples of the data that was passed, or is -1.

In the book

Explained in [Chapter 8, Reading and questioning a fitted model](https://complexsystemsintelligence.github.io/hingekit/book/08-reading-and-questioning-a-fitted.html). Worked examples with parameter studies: [Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html#sphx-glr-auto-examples-book-ch08-reading-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use Region

!

[Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html)

Questioning a fitted model: regions, exact answers and the hinges that matter
