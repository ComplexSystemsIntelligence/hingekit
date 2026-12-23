"""
From a hinge tree to a rule base and a tree without jumps
=========================================================

The fuzzy view of `Chapter 9 of the book <../../book/09-the-model-as-a-fuzzy.html>`__ applied to a tree: the rules and their degrees of
fulfilment, the one-input sets behind an oblique gate, the effect of the
sharpness, and the comparison of gates in a sum of hinges.

.. admonition:: In the book

   This page is the worked example of `Chapter 9 of the book <../../book/09-the-model-as-a-fuzzy.html>`__, *The model as a fuzzy rule base*, which gives the theory, the algorithms and the parameters behind it. The same code and output close the chapter in the `web edition <../../book/09-the-model-as-a-fuzzy.html#worked-example>`__ and in the `PDF <../../hingekit-book.pdf>`__. Every function used below links to its page in the API reference.
"""

# %%
# The rule base of a tree
# -----------------------
# A tree of depth one on :math:`y = \sin(x_1)\,x_2` has three gates (the root
# and its two leaf hinges) and four rules, one per plane. ``rules`` prints them.
# ``rule_memberships`` gives the degree to which each rule applies at a point;
# the degrees sum to one. Where a point lies well inside a region, one rule
# has all the weight; near a hinge, as at the first of the three points, two
# rules share it and the prediction is a blend of their planes.
import numpy as np

import hingekit as hk

rng = np.random.default_rng(0)
f = lambda Z: np.sin(Z[:, 0]) * Z[:, 1]
X = rng.uniform(-2, 2, (800, 2))
y = f(X) + 0.05 * rng.normal(size=800)
X_test = rng.uniform(-2, 2, (4000, 2))

tree = hk.HingingHyperplaneTree(1, random_state=0).fit(X, y)
view = hk.FuzzyHingeModel.from_tree(tree, X, sharpness=20.0)
for line in view.rules(["x1", "x2"]):
    print(line[:150])
points = np.array([[1.5, 1.5], [0.0, 1.0], [-1.5, 1.5]])
np.set_printoptions(precision=2, suppress=True)
print(
    "\nrule memberships at three points (rows), rules R1..R4 (columns):"
)
print(view.rule_memberships(points))
print("predictions:", view.predict(points), "  true:", f(points))

# %%
# One-input sets behind an oblique gate
# -------------------------------------
# The gate of the root is a sigmoid of a weighted sum of both inputs. The
# interactive-or operator factorises it exactly into one sigmoid per input.
# ``univariate_sets`` returns these sets: for each input a centre, a slope, a
# label and a relevance. The check at the end multiplies the two one-input
# memberships with the operator and recovers the membership of the gate, to
# rounding error: the factorisation is an identity, not an approximation.
#
# The one-input sets of the three gates of the tree. Each row is a
# gate, each panel an input.
from hingekit import plotting
from hingekit.fuzzy import interactive_or

for item in view.univariate_sets(0):
    print(
        {
            k: (round(v, 3) if isinstance(v, float) else v)
            for k, v in item.items()
        }
    )
sets = view.set_memberships(0, points)
gate = view.gate_memberships(points)[:, 0]
print("one-input memberships:\n", sets)
print(
    "their interactive-or:",
    interactive_or(sets[:, 0], sets[:, 1]),
    "  gate:",
    gate,
)
with plotting.style():
    plotting.plot_memberships(view, X, feature_names=["x1", "x2"])

# %%
# The sharpness
# -------------
# The sharpness sets how wide the transition between two rules is. An infinite
# sharpness reproduces the crisp tree. A small one blends the rules over a wide
# band and blurs the model. ``fit_sharpness`` finds the value that minimises
# the error, and ``refit_consequents`` then re-estimates the planes for the
# blended model. The table follows a tree of depth three through these steps;
# the last column is the largest change of the prediction between neighbouring
# points of a fine grid along a line, which measures the jumps.
#
# A cut through the depth-three tree along :math:`x_2 = 0.3`: crisp
# splits, and soft splits with the fitted sharpness and refitted planes.
import matplotlib.pyplot as plt

deep = hk.HingingHyperplaneTree(3, random_state=0).fit(X, y)
line = np.column_stack([np.linspace(-2, 2, 4001), np.full(4001, 0.3)])
print(
    "model                               sharpness  test RMSE  largest step"
)
rows = [
    ("crisp tree", np.inf),
    ("soft, sharpness 3", 3.0),
    ("soft, sharpness 10", 10.0),
]
for label, kappa in rows:
    soft = hk.FuzzyHingeModel.from_tree(deep, X, sharpness=kappa)
    print(
        f"{label:34s}  {kappa:9.0f}  {hk.rmse(f(X_test), soft.predict(X_test)):9.4f}"
        f"  {np.abs(np.diff(soft.predict(line))).max():12.4f}"
    )
soft = hk.FuzzyHingeModel.from_tree(deep, X).fit_sharpness(X, y)
print(
    f"{'soft, fitted sharpness':34s}  {soft.sharpness:9.0f}  "
    f"{hk.rmse(f(X_test), soft.predict(X_test)):9.4f}"
    f"  {np.abs(np.diff(soft.predict(line))).max():12.4f}"
)
soft.refit_consequents(X, y)
print(
    f"{'soft, fitted, planes refitted':34s}  {soft.sharpness:9.0f}  "
    f"{hk.rmse(f(X_test), soft.predict(X_test)):9.4f}"
    f"  {np.abs(np.diff(soft.predict(line))).max():12.4f}"
)
with plotting.style():
    fig, ax = plt.subplots(figsize=(5.4, 2.9), layout="constrained")
    ax.plot(
        line[:, 0],
        f(line),
        color=plotting.INK,
        linewidth=0.9,
        linestyle=(0, (4, 2)),
        label="true",
    )
    ax.plot(
        line[:, 0],
        deep.predict(line),
        color=plotting.COLORS[1],
        linewidth=1.2,
        label="crisp splits",
    )
    ax.plot(
        line[:, 0],
        soft.predict(line),
        color=plotting.COLORS[0],
        label="soft splits",
    )
    ax.set_xlabel("x1")
    ax.set_ylabel("y")
    ax.legend()

# %%
# Comparing the gates of a sum of hinges
# --------------------------------------
# For a sum of hinges every hinge is a gate. ``gate_similarity`` compares the
# gates as fuzzy sets over the data, and ``gate_map`` places them on a plane so
# that similar gates lie close. Pairs with a similarity near one do nearly the
# same work and are candidates for merging.
#
# Map of the eight gates of a sum of hinges by classical
# multidimensional scaling of their dissimilarities.
net = hk.AdditiveHingeRegressor(8, random_state=0).fit(X, y)
gates = hk.FuzzyHingeModel.from_additive(net, X, sharpness=5.0)
S = gates.gate_similarity(X)
pairs = [(i, j, S[i, j]) for i in range(8) for j in range(i + 1, 8)]
print("most similar pairs of gates:")
for i, j, s in sorted(pairs, key=lambda t: -t[2])[:3]:
    print(f"  gates {i} and {j}: similarity {s:.2f}")
coords, share = gates.gate_map(X)
print(
    f"the two coordinates of the map carry {100 * share:.0f} per cent of the structure"
)
with plotting.style():
    fig, ax = plt.subplots(figsize=(4.4, 3.4), layout="constrained")
    plotting.plot_gate_map(coords, ax=ax, share=share)
