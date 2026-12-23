> How large should the model be? Pruning, information criteria and cross-validation. A hinge tree is grown greedily and is usually larger than the data support.

Source: https://complexsystemsintelligence.github.io/hingekit/api/selection.html

# Model size

How large should the model be? Pruning, information criteria and cross-validation.

A hinge tree is grown greedily and is usually larger than the data support. [`pruning_path()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.pruning_path.html#hingekit.selection.pruning_path) computes the nested sequence of subtrees of cost-complexity pruning (Breiman et al., 1984) with the hinge of every inner node as the model of the collapsed node, and [`prune_tree()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.prune_tree.html#hingekit.selection.prune_tree) cuts the tree back to a member of that sequence, chosen by a penalty, a number of leaves or validation data. [`information_criteria()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.information_criteria.html#hingekit.selection.information_criteria) scores any fitted model by AIC, BIC and GCV, and [`select_size()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.select_size.html#hingekit.selection.select_size) compares model sizes by cross-validation with the one-standard-error rule.

Pruning of trees, information criteria, cross-validated choice of the size.

## Functions

| [`information_criteria`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.information_criteria.html#hingekit.selection.information_criteria)(model, X, y) | AIC, BIC and GCV of a fitted model on the data it was fitted to. |
|---|---|
| [`n_parameters`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.n_parameters.html#hingekit.selection.n_parameters)(model) | Number of free parameters of a fitted hinge model. |
| [`prune_tree`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.prune_tree.html#hingekit.selection.prune_tree)(tree, *[, alpha, n_leaves, ...]) | Cut a hinge tree back to a member of its pruning sequence. |
| [`pruning_path`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.pruning_path.html#hingekit.selection.pruning_path)(tree[, X, y]) | The cost-complexity pruning sequence of a fitted hinge tree. |
| [`select_size`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.select_size.html#hingekit.selection.select_size)(make_estimator, X, y, sizes, *) | Compare model sizes by cross-validation. |
