"""
How large should the model be: pruning a tree and choosing the number of hinges
===============================================================================

Run:  python examples/11_model_size.py [--plot]

.. admonition:: In the book

   `Chapter 3 of the book <../book/03-hinge-trees.html>`__, *Hinge trees*, explains the method. Its worked example, :ref:`sphx_glr_auto_examples_book_ch03_trees.py`, goes through the functions and their parameters step by step.
"""

from __future__ import annotations

import sys

import hingekit as hk
from hingekit.datasets import make_sine_product

X, y = make_sine_product(1500, noise=0.3, random_state=0)
X_test, y_test = make_sine_product(3000, random_state=1)
train, valid = slice(0, 1000), slice(1000, 1500)

# A tree grown deep on purpose, and the sequence of subtrees of cost-complexity pruning.
tree = hk.HingingHyperplaneTree(max_depth=5, random_state=0).fit(X[train], y[train])
path = hk.pruning_path(tree, X[valid], y[valid])
print("Pruning sequence (validation RMSE):")
print("  leaves  alpha     RMSE")
for row in path:
    print(f"  {row['n_leaves']:6d}  {row['alpha']:7.2f}  {row['rmse']:.3f}")

best = hk.prune_tree(tree, X_val=X[valid], y_val=y[valid])
small = hk.prune_tree(tree, X_val=X[valid], y_val=y[valid], one_se=True)
print("\nTest RMSE against the noise-free surface:")
for name, model in (("full tree", tree), ("best subtree", best), ("one-SE subtree", small)):
    print(f"  {name:15s} {model.n_leaves_:3d} leaves  {hk.rmse(y_test, model.predict(X_test)):.3f}")

# Information criteria of the three trees on the training data.
print("\nInformation criteria on the training data:")
print("  model            parameters      BIC      GCV")
for name, model in (("full tree", tree), ("best subtree", best), ("one-SE subtree", small)):
    ic = hk.information_criteria(model, X[train], y[train])
    print(f"  {name:15s}  {ic['n_parameters']:9.0f}  {ic['bic']:8.1f}  {ic['gcv']:.4f}")

# The number of hinges of a sum, by cross-validation.
sizes = [2, 4, 6, 8, 10]
result = hk.select_size(
    lambda k: hk.AdditiveHingeRegressor(k, n_restarts=2, init="tree", random_state=0),
    X[train], y[train], sizes, cv=4,
)
print("\nSum of hinges, 4-fold cross-validation:")
for k, mean, std in zip(sizes, result["mean"], result["std"], strict=True):
    print(f"  {k:2d} hinges  {mean:.3f} +- {std:.3f}")
print(f"  smallest error: {result['best']} hinges; one-SE rule: {result['best_one_se']} hinges")

if "--plot" in sys.argv:
    from hingekit import plotting

    with plotting.style():
        ax = plotting.plot_pruning_path(path, chosen=small.n_leaves_)
        ax.figure.savefig("pruning_path.png", dpi=150)
