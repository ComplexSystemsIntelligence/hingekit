> Smallest and largest value of the model on a box, and where they are taken. One linear programme is solved per region.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.extrema.html

# hingekit.analysis.extrema

hingekit.analysis.extrema(*model*, *bounds*, *X=None*, ***, *max_hinges=14*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/analysis.html#extrema)

Smallest and largest value of the model on a box, and where they are taken.

One linear programme is solved per region. The result is exact when the list of regions is complete: always for a tree, and for a sum of hinges with at most `max_hinges` hinges. Otherwise the regions that `X` visits are searched and `exact` is False.

A tree may jump at a split. The extremum is then that of the closed pieces: a value the tree takes on one side of the boundary and comes arbitrarily close to on the other.

In the book

Explained in [Chapter 8, Reading and questioning a fitted model](https://complexsystemsintelligence.github.io/hingekit/book/08-reading-and-questioning-a-fitted.html); also used in [Chapter 12](https://complexsystemsintelligence.github.io/hingekit/book/12-from-a-fitted-model-to.html), [Chapter 13](https://complexsystemsintelligence.github.io/hingekit/book/13-benchmarks-and-honest-limits.html). Worked examples with parameter studies: [Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html#sphx-glr-auto-examples-book-ch08-reading-py), [A model in use: file, card, export, optimisation, monitoring and updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html#sphx-glr-auto-examples-book-ch12-use-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use extrema

!

[Reading a hinge model: regions, exact checks, ranking, merging, and fuzzy rules](https://complexsystemsintelligence.github.io/hingekit/auto_examples/08_reading_the_model.html)

Reading a hinge model: regions, exact checks, ranking, merging, and fuzzy rules

!

[A model in use: file, ONNX, optimisation, drift monitoring and recursive updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/09_deployment.html)

A model in use: file, ONNX, optimisation, drift monitoring and recursive updating

!

[Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html)

Questioning a fitted model: regions, exact answers and the hinges that matter

!

[A model in use: file, card, export, optimisation, monitoring and updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html)

A model in use: file, card, export, optimisation, monitoring and updating
