> Check whether a model is monotone in one input. Two checks are made. Local: the coefficient of the input has the right sign in every region; this is exact for the regions listed (see linear_regions()).

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.verify_monotone.html

# hingekit.analysis.verify_monotone

hingekit.analysis.verify_monotone(*model*, *feature*, ***, *increasing=True*, *bounds=None*, *X=None*, *n_lines=200*, *random_state=0*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/analysis.html#verify_monotone)

Check whether a model is monotone in one input.

Two checks are made. *Local*: the coefficient of the input has the right sign in every region; this is exact for the regions listed (see [`linear_regions()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.linear_regions.html#hingekit.analysis.linear_regions)). *Global*: along `n_lines` random lines parallel to the axis of the input, inside `bounds` (or the range of `X`), the prediction never moves the wrong way. For a continuous model the local check implies the global one; a tree can pass the local check and still step down at a split.

Returns:

dict with `local` (bool), `worst_coefficient` (float), `global`

(bool) and `largest_violation` (the largest wrong-way move seen).

In the book

Explained in [Chapter 8, Reading and questioning a fitted model](https://complexsystemsintelligence.github.io/hingekit/book/08-reading-and-questioning-a-fitted.html); also used in [Chapter 6](https://complexsystemsintelligence.github.io/hingekit/book/06-telling-the-model-what-is.html). Worked examples with parameter studies: [Prior knowledge as constraints, from a matrix to a safer model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html#sphx-glr-auto-examples-book-ch06-constraints-py), [Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html#sphx-glr-auto-examples-book-ch08-reading-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use verify_monotone

!

[Reading a hinge model: regions, exact checks, ranking, merging, and fuzzy rules](https://complexsystemsintelligence.github.io/hingekit/auto_examples/08_reading_the_model.html)

Reading a hinge model: regions, exact checks, ranking, merging, and fuzzy rules

!

[Prior knowledge as constraints, from a matrix to a safer model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html)

Prior knowledge as constraints, from a matrix to a safer model

!

[Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html)

Questioning a fitted model: regions, exact answers and the hinges that matter
