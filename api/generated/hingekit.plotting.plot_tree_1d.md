> A tree with one input, drawn as a tree: one small panel per node. Every panel shows the samples that reach the node and the hinge fitted to them. The two sides of the hinge are tinted.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_tree_1d.html

# hingekit.plotting.plot_tree_1d

hingekit.plotting.plot_tree_1d(*tree*, *X*, *y*, ***, *y_true=None*, *feature_name='x'*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/plotting.html#plot_tree_1d)

A tree with one input, drawn as a tree: one small panel per node.

Every panel shows the samples that reach the node and the hinge fitted to them. The two sides of the hinge are tinted. In an internal node the left side is passed on to the child drawn below on the left and the right side to the child on the right; in a leaf the two sides are the two local models. Panels of leaves have a heavier frame. The layout follows Figure 2.4 of Kenesei’s thesis (2014).

Parameters:

**tree**fitted HingingHyperplaneTree with one input

**X**array-like of shape (n_samples, 1)

**y**array-like of shape (n_samples,)

**y_true**array-like of shape (n_samples,), optional

Noise-free values, drawn as a dashed line.

**feature_name**str, default “x”

Label of the horizontal axes.

Returns:

The matplotlib figure.

In the book

Described in Appendix A of the [book](https://complexsystemsintelligence.github.io/hingekit/book/index.html). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use plot_tree_1d

!

[Hinging hyperplane tree: from one hinge to a piecewise-linear surface](https://complexsystemsintelligence.github.io/hingekit/auto_examples/01_quickstart.html)

Hinging hyperplane tree: from one hinge to a piecewise-linear surface
