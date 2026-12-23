> Rank the hinges of a sum of hinges by their error reduction ratio. The linear part of the model is taken out first: the outputs of the units and the target are both projected onto what a plane cannot explain.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.rank_hinges.html

# hingekit.interpret.rank_hinges

hingekit.interpret.rank_hinges(*model*, *X*, *y*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/interpret.html#rank_hinges)

Rank the hinges of a sum of hinges by their error reduction ratio.

The linear part of the model is taken out first: the outputs of the units and the target are both projected onto what a plane cannot explain. The ratio of a hinge is then its share of the *nonlinear* variance of the target, given the hinges ranked before it.

Returns:

OLSResult

`order` lists the hinges, most important first; `err` their ratios.

In the book

Explained in [Chapter 8, Reading and questioning a fitted model](https://complexsystemsintelligence.github.io/hingekit/book/08-reading-and-questioning-a-fitted.html). Worked examples with parameter studies: [Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html#sphx-glr-auto-examples-book-ch08-reading-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use rank_hinges

!

[Reading a hinge model: regions, exact checks, ranking, merging, and fuzzy rules](https://complexsystemsintelligence.github.io/hingekit/auto_examples/08_reading_the_model.html)

Reading a hinge model: regions, exact checks, ranking, merging, and fuzzy rules

!

[Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html)

Questioning a fitted model: regions, exact answers and the hinges that matter
