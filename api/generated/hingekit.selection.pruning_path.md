> The cost-complexity pruning sequence of a fitted hinge tree. Collapsing an inner node replaces the subtree below it with the hinge that was fitted at the node.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.pruning_path.html

# hingekit.selection.pruning_path

hingekit.selection.pruning_path(*tree*, *X=None*, *y=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/selection.html#pruning_path)

The cost-complexity pruning sequence of a fitted hinge tree.

Collapsing an inner node replaces the subtree below it with the hinge that was fitted at the node. At every step the node whose collapse costs the least training error per removed leaf is collapsed (weakest-link pruning).

Parameters:

**tree**fitted HingingHyperplaneTree

**X, y**array-like, optional

Validation data; with it every row reports the validation RMSE.

Returns:

list of dict

One row per subtree, from the full tree to the single hinge, with the keys `alpha` (penalty per leaf at which the subtree becomes optimal), `n_leaves`, `train_sse` and, with data, `rmse`.

In the book

Explained in [Chapter 3, Hinge trees](https://complexsystemsintelligence.github.io/hingekit/book/03-hinge-trees.html). Worked examples with parameter studies: [Growing, reading and pruning a hinge tree](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch03_trees.html#sphx-glr-auto-examples-book-ch03-trees-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use pruning_path

!

[How large should the model be: pruning a tree and choosing the number of hinges](https://complexsystemsintelligence.github.io/hingekit/auto_examples/11_model_size.html)

How large should the model be: pruning a tree and choosing the number of hinges

!

[Growing, reading and pruning a hinge tree](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch03_trees.html)

Growing, reading and pruning a hinge tree
