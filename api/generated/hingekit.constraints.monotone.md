> Make the model non-decreasing (or non-increasing) in one feature. Explained in Chapter 6, Telling the model what is known; also used in Chapter 8, Chapter 10.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.monotone.html

# hingekit.constraints.monotone

hingekit.constraints.monotone(*n_features*, *feature*, ***, *increasing=True*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/constraints.html#monotone)

Make the model non-decreasing (or non-increasing) in one feature.

Returns:

(A, b) for the `constraints` argument.

In the book

Explained in [Chapter 6, Telling the model what is known](https://complexsystemsintelligence.github.io/hingekit/book/06-telling-the-model-what-is.html); also used in [Chapter 8](https://complexsystemsintelligence.github.io/hingekit/book/08-reading-and-questioning-a-fitted.html), [Chapter 10](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html). Worked examples with parameter studies: [Prior knowledge as constraints, from a matrix to a safer model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html#sphx-glr-auto-examples-book-ch06-constraints-py), [Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html#sphx-glr-auto-examples-book-ch08-reading-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use monotone

!

[Prior knowledge as constraints on the local linear models](https://complexsystemsintelligence.github.io/hingekit/auto_examples/03_constraints.html)

Prior knowledge as constraints on the local linear models

!

[A process whose gain changes by orders of magnitude: the pH of a stirred tank](https://complexsystemsintelligence.github.io/hingekit/auto_examples/10_ph_process.html)

A process whose gain changes by orders of magnitude: the pH of a stirred tank

!

[Prior knowledge as constraints, from a matrix to a safer model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html)

Prior knowledge as constraints, from a matrix to a safer model
