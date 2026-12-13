"""
Hinging hyperplane tree: from one hinge to a piecewise-linear surface
=====================================================================

Run:  python examples/01_quickstart.py [--plot]

.. admonition:: In the book

   `Chapter 3 of the book <../book/03-hinge-trees.html>`__, *Hinge trees*, explains the method. Its worked example, :ref:`sphx_glr_auto_examples_book_ch03_trees.py`, goes through the functions and their parameters step by step.
"""

from __future__ import annotations

import sys

import numpy as np

from hingekit import HingingHyperplaneTree, fit_hinge, rmse
from hingekit.datasets import make_hinge

# --- 1. One hinge -----------------------------------------------------------------------
# y = max(0.8 x, -1.2 x + 1) + noise; the two lines cross at x = 0.5.
X, y = make_hinge(300, noise=0.1, random_state=0)
fit = fit_hinge(X, y, random_state=0)
slope_gap = fit.hinge.theta[0, 0] - fit.hinge.theta[1, 0]
print("One hinge identified by constrained fuzzy c-regression")
print(f"  type        : {fit.hinge.kind}")
print(f"  planes      : {np.round(fit.hinge.theta, 3).tolist()}  (slope, intercept)")
print(
    f"  hinge at x  : {(fit.hinge.theta[1, 1] - fit.hinge.theta[0, 1]) / slope_gap:.3f}  (true 0.5)"
)
print(f"  RMSE        : {fit.rmse:.3f}  (noise level 0.1)")
print(f"  condition   : {fit.condition:.3f}  (1 = crisp split agrees with the fuzzy partition)")


# --- 2. A surface with two creases ------------------------------------------------------
def surface(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(n, 2))
    y = np.maximum(X[:, 0] + X[:, 1], 0.5 - X[:, 0] + 0.5 * X[:, 1])
    return X, y + np.maximum(0.0, X[:, 1] - 0.5 * X[:, 0] - 0.5)


X2, y2 = surface(600, 0)
X2_test, y2_test = surface(2000, 1)
print("\nTree depth versus accuracy on a surface with four affine pieces")
print("  depth  leaves  local models  test RMSE")
depths = []
for depth in range(4):
    tree = HingingHyperplaneTree(max_depth=depth, random_state=0).fit(X2, y2)
    n_models = sum(1 if leaf.hinge.is_linear else 2 for leaf in tree.leaves_)
    depths.append((depth, n_models, rmse(y2_test, tree.predict(X2_test))))
    print(f"  {depth:5d}  {tree.n_leaves_:6d}  {n_models:12d}  {depths[-1][2]:.4f}")

tree = HingingHyperplaneTree(max_depth=1, random_state=0).fit(X2, y2)
print("\nThe depth-1 tree, as text:")
print(tree.describe(["x1", "x2"]))

# The model is piecewise linear, so the affine model active at any point is available
# directly - this is what a model-based controller linearises around.
coef, intercept = tree.local_models(X2_test[:1])
print(
    f"\nLocal model at x = {np.round(X2_test[0], 2).tolist()}:"
    f" y = {coef[0, 0]:+.3f}*x1 {coef[0, 1]:+.3f}*x2 {intercept[0]:+.3f}"
)

# A tree with one input can be drawn node by node (--plot): a wave, three leaves.
rng = np.random.default_rng(0)
x = rng.uniform(0.0, 1.0, size=(300, 1))
wave = 0.5 - 0.5 * np.sin(2.0 * np.pi * x[:, 0])
noisy = wave + 0.03 * rng.standard_normal(300)
greedy = HingingHyperplaneTree(growth="greedy", max_leaves=3, random_state=0).fit(x, noisy)
print("\nA greedy tree with 3 leaves on 300 noisy samples of one period of a sine wave")
print("  node  kind      samples  RMSE on its samples")
for row in greedy.node_table():
    kind = "leaf" if row["leaf"] else "internal"
    print(f"  {row['node']:4d}  {kind:8s}  {row['n_samples']:7d}  {row['rmse']:.3f}")

if "--plot" in sys.argv:
    import matplotlib.pyplot as plt

    from hingekit import plotting

    with plotting.style():
        one_hinge = HingingHyperplaneTree(max_depth=0, random_state=0).fit(X, y)
        plotting.plot_hinge_tree_1d(one_hinge, X, y).figure.savefig("hinge_quickstart.png", dpi=150)

        fig, (left, right) = plt.subplots(
            1, 2, figsize=(9.2, 4.3), layout="constrained", gridspec_kw={"width_ratios": [1.25, 1]}
        )
        plotting.plot_regions_2d(tree, [-1, -1], [1, 1], X=X2, ax=left)
        ends = np.array([-1.0, 1.0])  # the two lines along which the true surface bends
        dashes = {"color": "black", "linewidth": 0.9, "linestyle": (0, (2, 3))}
        left.plot(ends, 1.0 - 4.0 * ends, label="kinks of the true surface", **dashes)
        left.plot(ends, 0.5 * ends + 0.5, **dashes)
        left.set_xlim(-1, 1)
        left.set_ylim(-1, 1)
        left.set_title("The four local models of the depth-1 tree")
        left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12))
        bars = right.bar(
            [f"{d}\n{n} models" for d, n, _ in depths],
            [error for _, _, error in depths],
            color=plotting.COLORS[0],
            width=0.62,
        )
        right.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
        right.set_xlabel("tree depth and number of local linear models")
        right.set_ylabel("test RMSE")
        right.set_title("Error on 2000 new points")
        right.grid(axis="y")
        right.set_axisbelow(True)
        fig.savefig("tree_regions.png", dpi=150)

        plotting.plot_tree_1d(greedy, x, noisy, y_true=wave).savefig("tree_panels.png", dpi=150)
    print("\nSaved hinge_quickstart.png, tree_regions.png and tree_panels.png")
