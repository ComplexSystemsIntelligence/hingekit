> Join hinges that make nearly the same split. The most similar pair (see hinge_similarity()) is replaced by one hinge along the mean of their two hyperplanes, the amplitudes are re-estimated, and the search repeats until no pair…

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.merge_hinges.html

# hingekit.interpret.merge_hinges

hingekit.interpret.merge_hinges(*model*, *X*, *y*, ***, *threshold=0.9*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/interpret.html#merge_hinges)

Join hinges that make nearly the same split.

The most similar pair (see [`hinge_similarity()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.hinge_similarity.html#hingekit.interpret.hinge_similarity)) is replaced by one hinge along the mean of their two hyperplanes, the amplitudes are re-estimated, and the search repeats until no pair is more similar than `threshold`. This is the merging of similar fuzzy sets, carried over from rule bases to hinges.

Returns:

**model**a copy with the merged hinges

**log**list of `(i,j,similarity)` for every merge, with the indices the

hinges had at the time

In the book

Explained in [Chapter 8, Reading and questioning a fitted model](https://complexsystemsintelligence.github.io/hingekit/book/08-reading-and-questioning-a-fitted.html). Worked examples with parameter studies: [Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html#sphx-glr-auto-examples-book-ch08-reading-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use merge_hinges

!

[Reading a hinge model: regions, exact checks, ranking, merging, and fuzzy rules](https://complexsystemsintelligence.github.io/hingekit/auto_examples/08_reading_the_model.html)

Reading a hinge model: regions, exact checks, ranking, merging, and fuzzy rules

!

[Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html)

Questioning a fitted model: regions, exact answers and the hinges that matter
