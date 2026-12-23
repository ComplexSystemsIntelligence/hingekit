> Number of free parameters of a fitted hinge model. A plane in d inputs counts d + 1. A tree counts the planes of its leaves and one boundary per inner node; a sum of K hinges counts K + 1 planes;

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.n_parameters.html

# hingekit.selection.n_parameters

hingekit.selection.n_parameters(*model*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/selection.html#n_parameters)

Number of free parameters of a fitted hinge model.

A plane in `d` inputs counts `d+1`. A tree counts the planes of its leaves and one boundary per inner node; a sum of `K` hinges counts `K+1` planes; a generalised hinge model counts its pieces; an adaptive or EHH model counts its coefficients and the knots they use.

In the book

Explained in [Chapter 3, Hinge trees](https://complexsystemsintelligence.github.io/hingekit/book/03-hinge-trees.html). Worked examples with parameter studies: [Growing, reading and pruning a hinge tree](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch03_trees.html#sphx-glr-auto-examples-book-ch03-trees-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).
