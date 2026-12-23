> The polyhedral regions of a hinge model and the linear model in each. A tree lists the two sides of every leaf. A sum of hinges or a generalised hinge model lists activation patterns.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.linear_regions.html

# hingekit.analysis.linear_regions

hingekit.analysis.linear_regions(*model*, *X=None*, ***, *bounds=None*, *max_hinges=14*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/analysis.html#linear_regions)

The polyhedral regions of a hinge model and the linear model in each.

Parameters:

**model**fitted hinge model

A tree lists the two sides of every leaf. A sum of hinges or a generalised hinge model lists activation patterns.

**X**array-like, optional

Data. With it every region reports how many samples it holds, and for sums of hinges the regions that the data visit are listed.

**bounds**array-like of shape (n_features, 2), optional

A box of interest. For a sum of hinges with at most `max_hinges` hinges, *all* regions that meet the box are then enumerated, whether the data visit them or not; regions outside the box are dropped for every model.

**max_hinges**int, default=14

Limit for the exact enumeration.

Returns:

list of Region

In the book

Explained in [Chapter 8, Reading and questioning a fitted model](https://complexsystemsintelligence.github.io/hingekit/book/08-reading-and-questioning-a-fitted.html); also used in [Chapter 4](https://complexsystemsintelligence.github.io/hingekit/book/04-sums-maxima-and-shared-hinges.html), [Chapter 6](https://complexsystemsintelligence.github.io/hingekit/book/06-telling-the-model-what-is.html). Worked examples with parameter studies: [A sum of hinges from the first fit to the choice of its size](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch04_sums.html#sphx-glr-auto-examples-book-ch04-sums-py), [Prior knowledge as constraints, from a matrix to a safer model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html#sphx-glr-auto-examples-book-ch06-constraints-py), [Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html#sphx-glr-auto-examples-book-ch08-reading-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use linear_regions

!

[Reading a hinge model: regions, exact checks, ranking, merging, and fuzzy rules](https://complexsystemsintelligence.github.io/hingekit/auto_examples/08_reading_the_model.html)

Reading a hinge model: regions, exact checks, ranking, merging, and fuzzy rules

!

[Three more members of the family: EHH networks, PARC, and shared hinges](https://complexsystemsintelligence.github.io/hingekit/auto_examples/14_ehh_parc_multioutput.html)

Three more members of the family: EHH networks, PARC, and shared hinges

!

[A sum of hinges from the first fit to the choice of its size](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch04_sums.html)

A sum of hinges from the first fit to the choice of its size

!

[Prior knowledge as constraints, from a matrix to a safer model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html)

Prior knowledge as constraints, from a matrix to a safer model

!

[Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html)

Questioning a fitted model: regions, exact answers and the hinges that matter
