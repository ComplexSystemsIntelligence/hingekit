> Validation error along the pruning sequence of a tree. path is the result of hingekit.selection.pruning_path() computed with validation data;

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_pruning_path.html

# hingekit.plotting.plot_pruning_path

hingekit.plotting.plot_pruning_path(*path*, *ax=None*, *chosen=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/plotting.html#plot_pruning_path)

Validation error along the pruning sequence of a tree.

`path` is the result of [`hingekit.selection.pruning_path()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.pruning_path.html#hingekit.selection.pruning_path) computed with validation data; `chosen` marks a number of leaves, for example the one [`hingekit.selection.prune_tree()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.prune_tree.html#hingekit.selection.prune_tree) selected.

In the book

Described in Appendix A of the [book](https://complexsystemsintelligence.github.io/hingekit/book/index.html). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use plot_pruning_path

!

[How large should the model be: pruning a tree and choosing the number of hinges](https://complexsystemsintelligence.github.io/hingekit/auto_examples/11_model_size.html)

How large should the model be: pruning a tree and choosing the number of hinges
