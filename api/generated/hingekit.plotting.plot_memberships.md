> The univariate fuzzy sets of the gates of a hinge model, one panel per input. Every gate has its own colour in all panels (gates beyond the sixth are grey).

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_memberships.html

# hingekit.plotting.plot_memberships

hingekit.plotting.plot_memberships(*model*, *X*, ***, *gates=None*, *feature_names=None*, *min_relevance=0.05*, *n_grid=400*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/plotting.html#plot_memberships)

The univariate fuzzy sets of the gates of a hinge model, one panel per input.

Every gate has its own colour in all panels (gates beyond the sixth are grey). A set is drawn only for the inputs that matter to its gate (`relevance` at least `min_relevance`), over the range of the input in `X`.

Returns the matplotlib figure.

In the book

Explained in [Chapter 9, The model as a fuzzy rule base](https://complexsystemsintelligence.github.io/hingekit/book/09-the-model-as-a-fuzzy.html). Worked examples with parameter studies: [From a hinge tree to a rule base and a tree without jumps](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch09_fuzzy.html#sphx-glr-auto-examples-book-ch09-fuzzy-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use plot_memberships

!

[From a hinge tree to a rule base and a tree without jumps](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch09_fuzzy.html)

From a hinge tree to a rule base and a tree without jumps
