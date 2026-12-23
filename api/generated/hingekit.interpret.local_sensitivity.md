> Summary of the local coefficients of a model over the samples X. For every input: the mean, the smallest and the largest local coefficient and the share of samples at which it is positive.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.local_sensitivity.html

# hingekit.interpret.local_sensitivity

hingekit.interpret.local_sensitivity(*model*, *X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/interpret.html#local_sensitivity)

Summary of the local coefficients of a model over the samples `X`.

For every input: the mean, the smallest and the largest local coefficient and the share of samples at which it is positive. An input whose coefficient changes sign has an effect that depends on the region.

In the book

Explained in [Chapter 8, Reading and questioning a fitted model](https://complexsystemsintelligence.github.io/hingekit/book/08-reading-and-questioning-a-fitted.html). Worked examples with parameter studies: [Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html#sphx-glr-auto-examples-book-ch08-reading-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use local_sensitivity

!

[Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html)

Questioning a fitted model: regions, exact answers and the hinges that matter
