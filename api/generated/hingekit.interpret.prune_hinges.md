> Keep the most important hinges and re-estimate the amplitudes. Number of hinges to keep. Keep the hinges whose error reduction ratio is at least this value. One of the two has to be given.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.prune_hinges.html

# hingekit.interpret.prune_hinges

hingekit.interpret.prune_hinges(*model*, *X*, *y*, ***, *n_keep=None*, *min_ratio=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/interpret.html#prune_hinges)

Keep the most important hinges and re-estimate the amplitudes.

Parameters:

**model**fitted AdditiveHingeRegressor

**X, y**data the ranking and the re-estimation use

**n_keep**int, optional

Number of hinges to keep.

**min_ratio**float, optional

Keep the hinges whose error reduction ratio is at least this value. One of the two has to be given.

Returns:

A copy of the model with fewer hinges; the positions of the kept hinges

are unchanged, their amplitudes and the linear part are re-estimated.

In the book

Explained in [Chapter 8, Reading and questioning a fitted model](https://complexsystemsintelligence.github.io/hingekit/book/08-reading-and-questioning-a-fitted.html). Worked examples with parameter studies: [Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html#sphx-glr-auto-examples-book-ch08-reading-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use prune_hinges

!

[Reading a hinge model: regions, exact checks, ranking, merging, and fuzzy rules](https://complexsystemsintelligence.github.io/hingekit/auto_examples/08_reading_the_model.html)

Reading a hinge model: regions, exact checks, ranking, merging, and fuzzy rules

!

[Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html)

Questioning a fitted model: regions, exact answers and the hinges that matter
