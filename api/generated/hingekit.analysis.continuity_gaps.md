> Size of the jumps of a hinge tree across its splits. A tree is continuous inside a leaf and may step from one leaf to the next.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.continuity_gaps.html

# hingekit.analysis.continuity_gaps

hingekit.analysis.continuity_gaps(*model*, *X*, ***, *eps=1e-07*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/analysis.html#continuity_gaps)

Size of the jumps of a hinge tree across its splits.

A tree is continuous inside a leaf and may step from one leaf to the next. For every split, the samples that reach it are moved onto the splitting hyperplane and the prediction is evaluated just on either side.

Returns one record per internal node with the largest and the mean absolute jump; an empty list for a tree without splits.

In the book

Explained in [Chapter 8, Reading and questioning a fitted model](https://complexsystemsintelligence.github.io/hingekit/book/08-reading-and-questioning-a-fitted.html). Worked examples with parameter studies: [Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html#sphx-glr-auto-examples-book-ch08-reading-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use continuity_gaps

!

[Reading a hinge model: regions, exact checks, ranking, merging, and fuzzy rules](https://complexsystemsintelligence.github.io/hingekit/auto_examples/08_reading_the_model.html)

Reading a hinge model: regions, exact checks, ranking, merging, and fuzzy rules

!

[Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html)

Questioning a fitted model: regions, exact answers and the hinges that matter
