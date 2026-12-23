> A label of the linear region every sample falls into, as an array of str. Samples with the same label share one local linear model.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.region_ids.html

# hingekit.analysis.region_ids

hingekit.analysis.region_ids(*model*, *X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/analysis.html#region_ids)

A label of the linear region every sample falls into, as an array of `str`.

Samples with the same label share one local linear model. A tree labels by leaf and side of the leaf’s hinge, a sum of hinges and a generalised hinge model by the activation pattern; for any other model with `local_models` the rounded coefficients serve as the label.

In the book

Explained in [Chapter 8, Reading and questioning a fitted model](https://complexsystemsintelligence.github.io/hingekit/book/08-reading-and-questioning-a-fitted.html); also used in [Chapter 11](https://complexsystemsintelligence.github.io/hingekit/book/11-how-far-to-trust-a.html). Worked examples with parameter studies: [Intervals and error monitoring on a process model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch11_trust.html#sphx-glr-auto-examples-book-ch11-trust-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use region_ids

!

[Intervals and error monitoring on a process model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch11_trust.html)

Intervals and error monitoring on a process model
