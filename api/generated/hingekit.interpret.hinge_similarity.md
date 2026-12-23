> How alike the hinges of a model split the data, shape (n_hinges, n_hinges). A hinge divides the samples into the side on which it is active and the side on which it is not.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.hinge_similarity.html

# hingekit.interpret.hinge_similarity

hingekit.interpret.hinge_similarity(*model*, *X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/interpret.html#hinge_similarity)

How alike the hinges of a model split the data, shape `(n_hinges,n_hinges)`.

A hinge divides the samples into the side on which it is active and the side on which it is not. Two hinges are compared by the Jaccard index of their active sets, or of one active set and the other’s inactive set, whichever is larger: two hinges along the same line are the same split, whichever way they face. 1 means the same split, values near 0 unrelated ones.

In the book

Explained in [Chapter 8, Reading and questioning a fitted model](https://complexsystemsintelligence.github.io/hingekit/book/08-reading-and-questioning-a-fitted.html). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).
