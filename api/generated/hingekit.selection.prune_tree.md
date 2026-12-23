> Cut a hinge tree back to a member of its pruning sequence. Exactly one way of choosing has to be given: a penalty alpha per leaf (the largest subtree whose alpha does not exceed it is returned), a number of leaves (the largest…

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.prune_tree.html

# hingekit.selection.prune_tree

hingekit.selection.prune_tree(*tree*, ***, *alpha=None*, *n_leaves=None*, *X_val=None*, *y_val=None*, *one_se=False*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/selection.html#prune_tree)

Cut a hinge tree back to a member of its pruning sequence.

Exactly one way of choosing has to be given: a penalty `alpha` per leaf (the largest subtree whose `alpha` does not exceed it is returned), a number of leaves (the largest subtree with at most that many), or validation data (the subtree with the smallest validation error; with `one_se=True` the smallest subtree within one standard error of it).

Returns:

HingingHyperplaneTree

A pruned copy; the original tree is not changed.

In the book

Explained in [Chapter 3, Hinge trees](https://complexsystemsintelligence.github.io/hingekit/book/03-hinge-trees.html). Worked examples with parameter studies: [Growing, reading and pruning a hinge tree](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch03_trees.html#sphx-glr-auto-examples-book-ch03-trees-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use prune_tree

!

[How large should the model be: pruning a tree and choosing the number of hinges](https://complexsystemsintelligence.github.io/hingekit/auto_examples/11_model_size.html)

How large should the model be: pruning a tree and choosing the number of hinges

!

[Growing, reading and pruning a hinge tree](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch03_trees.html)

Growing, reading and pruning a hinge tree
