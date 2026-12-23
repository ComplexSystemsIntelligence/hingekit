"""
Growing, reading and pruning a hinge tree
=========================================

A hinge tree is fitted to a noisy surface with four hills and valleys. The
example goes through the choices of `Chapter 3 of the book <../../book/03-hinge-trees.html>`__ in the order in which they come
up in practice: how deep, which growth mode, which method for the hinges, how
to read the result, and how to cut it back.

.. admonition:: In the book

   This page is the worked example of `Chapter 3 of the book <../../book/03-hinge-trees.html>`__, *Hinge trees*, which gives the theory, the algorithms and the parameters behind it. The same code and output close the chapter in the `web edition <../../book/03-hinge-trees.html#worked-example>`__ and in the `PDF <../../hingekit-book.pdf>`__. Every function used below links to its page in the API reference.
"""

# %%
# The data
# --------
# The surface is :math:`y = 3\sin(x_1)\sin(x_2)` on :math:`[-3, 3]^2` with noise
# of standard deviation 0.3. One thousand samples are used for fitting, 500 for
# validation, and the test error is measured against the noise-free surface.
import time

import numpy as np

import hingekit as hk
from hingekit.datasets import make_sine_product

X, y = make_sine_product(1500, noise=0.3, random_state=0)
X_test, y_test = make_sine_product(3000, random_state=1)
X_fit, y_fit, X_val, y_val = X[:1000], y[:1000], X[1000:], y[1000:]

# %%
# How deep
# --------
# The depth is the main size parameter. The table grows balanced trees of depth
# zero (a single hinge) to five. The training error falls with every level. The
# validation error falls quickly up to depth four and hardly at all after it:
# the fifth level adds seven leaves and gains almost nothing on new data. From
# depth four on, the number of leaves stays below :math:`2^{depth}`, because a
# node is not split when its data show no bend or when its children would be
# too small.
print("depth  leaves  train RMSE  validation RMSE  test RMSE")
trees = {}
for depth in range(6):
    tree = hk.HingingHyperplaneTree(
        max_depth=depth, random_state=0
    ).fit(X_fit, y_fit)
    trees[depth] = tree
    print(
        f"{depth:5d}  {tree.n_leaves_:6d}  {hk.rmse(y_fit, tree.predict(X_fit)):10.3f}"
        f"  {hk.rmse(y_val, tree.predict(X_val)):15.3f}  {hk.rmse(y_test, tree.predict(X_test)):9.3f}"
    )

# %%
# Growth mode, leaf size and the method for the hinges
# ----------------------------------------------------
# The table compares five settings with about eight leaves. Greedy growth spends
# the leaves where the error is largest, goes one level deeper on one side, and
# is clearly more accurate than the balanced tree with the same number of
# leaves; the two criteria for choosing the next leaf agree here. A large
# ``min_samples_leaf`` refuses two of the splits and costs accuracy on this
# surface, which needs small regions; its place is with noisy data and few
# samples. ``method="newton"`` replaces the clustering at every node by the
# damped Newton search. It is eight times faster and, on this surface, also
# more accurate, which makes it the first choice when no constraints are
# needed.
print(
    "setting                               leaves depth  test RMSE  time, s"
)
for label, params in (
    ("balanced, depth 3", {"max_depth": 3}),
    (
        "greedy, 8 leaves, largest SSE",
        {"max_depth": 6, "growth": "greedy", "max_leaves": 8},
    ),
    (
        "greedy, 8 leaves, largest RMSE",
        {
            "max_depth": 6,
            "growth": "greedy",
            "max_leaves": 8,
            "split_criterion": "rmse",
        },
    ),
    (
        "balanced, depth 3, leaves >= 60",
        {"max_depth": 3, "min_samples_leaf": 60},
    ),
    ("balanced, depth 3, Newton", {"max_depth": 3, "method": "newton"}),
):
    start = time.perf_counter()
    tree = hk.HingingHyperplaneTree(random_state=0, **params).fit(
        X_fit, y_fit
    )
    seconds = time.perf_counter() - start
    print(
        f"{label:36s}  {tree.n_leaves_:5d} {tree.depth_:5d}  "
        f"{hk.rmse(y_test, tree.predict(X_test)):9.3f}  {seconds:7.2f}"
    )

# %%
# Reading the tree
# ----------------
# A fitted tree is inspected in three ways. ``node_table`` gives one row per
# node; ``describe`` prints the nodes with their planes and routing rules; and
# for a given point ``apply`` names the leaf and ``local_models`` returns the
# plane that produces the prediction. The check at the end confirms that the
# prediction is that plane evaluated at the point. The prediction is still far
# from the true value: four leaves are too few for this surface, as the first
# table showed.
tree = trees[2]
print("node depth leaf samples  RMSE kind")
for row in tree.node_table():
    print(
        f"{row['node']:4d} {row['depth']:5d} {row['leaf']!s:5} {row['n_samples']:6d} "
        f"{row['rmse']:5.3f} {row['kind']}"
    )
print()
print("\n".join(tree.describe(["x1", "x2"]).splitlines()[:9]))
point = np.array([[1.5, 1.5]])
coef, intercept = tree.local_models(point)
print(
    f"\nat (1.5, 1.5): leaf {tree.apply(point)[0]}, local model "
    f"y = {coef[0, 0]:+.2f} x1 {coef[0, 1]:+.2f} x2 {intercept[0]:+.2f}"
)
print(
    f"plane at the point {coef[0] @ point[0] + intercept[0]:.3f}, "
    f"prediction {tree.predict(point)[0]:.3f}, true value {3 * np.sin(1.5) ** 2:.3f}"
)

# %%
# The regions of the depth-two tree show how the oblique splits follow the
# diagonal structure of the surface.
#
# Regions of the tree of depth two, with the leaf of each region. The
# dots are the training samples.
import matplotlib.pyplot as plt

from hingekit import plotting

with plotting.style():
    fig, ax = plt.subplots(figsize=(4.6, 4.0), layout="constrained")
    plotting.plot_regions_2d(tree, [-3, -3], [3, 3], X=X_fit, ax=ax)

# %%
# Pruning
# -------
# The tree of depth five is deliberately too large. ``pruning_path`` lists the
# nested subtrees of cost-complexity pruning with their validation error, and
# ``prune_tree`` picks one. The validation error is flat from 22 leaves down to
# about ten, so more than half of the tree can be removed at no cost. The
# one-standard-error rule returns the tree with ten leaves; its test error is
# close to that of the best subtree with less than half the parameters, and
# the information criterion, which needs no validation data, prefers it.
deep = trees[5]
path = hk.pruning_path(deep, X_val, y_val)
print("leaves:", [row["n_leaves"] for row in path])
print("validation RMSE:", [round(row["rmse"], 3) for row in path])
best = hk.prune_tree(deep, X_val=X_val, y_val=y_val)
small = hk.prune_tree(deep, X_val=X_val, y_val=y_val, one_se=True)
print("\ntree             leaves  test RMSE  parameters      BIC")
for label, model in (
    ("as grown", deep),
    ("best subtree", best),
    ("one-SE subtree", small),
):
    ic = hk.information_criteria(model, X_fit, y_fit)
    print(
        f"{label:15s}  {model.n_leaves_:6d}  {hk.rmse(y_test, model.predict(X_test)):9.3f}"
        f"  {ic['n_parameters']:10.0f}  {ic['bic']:7.0f}"
    )
