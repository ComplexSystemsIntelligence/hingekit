> Map of the regions in which a model with two inputs is linear. A HingingHyperplaneTree or an AdditiveHingeRegressor with two inputs. Corners of the rectangle to draw.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_regions_2d.html

# hingekit.plotting.plot_regions_2d

hingekit.plotting.plot_regions_2d(*model*, *lower*, *upper*, ***, *X=None*, *feature_names=None*, *annotate=True*, *n_grid=301*, *ax=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/plotting.html#plot_regions_2d)

Map of the regions in which a model with two inputs is linear.

Parameters:

**model**fitted estimator with a `local_models` method

A `HingingHyperplaneTree` or an `AdditiveHingeRegressor` with two inputs.

**lower, upper**array-like of shape (2,)

Corners of the rectangle to draw.

**X**array-like of shape (n_samples, 2), optional

Data to show as dots.

**feature_names**sequence of two str, optional

Axis labels and names in the equations; `x1` and `x2` by default.

**annotate**bool, default True

Write the local model into each region when there are at most eight regions.

**n_grid**int, default 301

Points per axis at which the model is evaluated.

**ax**matplotlib axes, optional

Returns:

The matplotlib axes.

In the book

Explained in [Chapter 3, Hinge trees](https://complexsystemsintelligence.github.io/hingekit/book/03-hinge-trees.html); also used in [Chapter 4](https://complexsystemsintelligence.github.io/hingekit/book/04-sums-maxima-and-shared-hinges.html). Worked examples with parameter studies: [Growing, reading and pruning a hinge tree](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch03_trees.html#sphx-glr-auto-examples-book-ch03-trees-py), [A sum of hinges from the first fit to the choice of its size](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch04_sums.html#sphx-glr-auto-examples-book-ch04-sums-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use plot_regions_2d

!

[Hinging hyperplane tree: from one hinge to a piecewise-linear surface](https://complexsystemsintelligence.github.io/hingekit/auto_examples/01_quickstart.html)

Hinging hyperplane tree: from one hinge to a piecewise-linear surface

!

[Growing, reading and pruning a hinge tree](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch03_trees.html)

Growing, reading and pruning a hinge tree

!

[A sum of hinges from the first fit to the choice of its size](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch04_sums.html)

A sum of hinges from the first fit to the choice of its size
