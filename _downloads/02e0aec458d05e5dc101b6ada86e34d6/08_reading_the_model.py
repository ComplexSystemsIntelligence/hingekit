"""
Reading a hinge model: regions, exact checks, ranking, merging, and fuzzy rules
===============================================================================

.. admonition:: In the book

   `Chapter 8 of the book <../book/08-reading-and-questioning-a-fitted.html>`__, *Reading and questioning a fitted model*, explains the method. Its worked example, :ref:`sphx_glr_auto_examples_book_ch08_reading.py`, goes through the functions and their parameters step by step.
"""

import numpy as np

from hingekit import (
    AdditiveHingeRegressor,
    FuzzyHingeModel,
    HingingHyperplaneTree,
    extrema,
    linear_regions,
    merge_hinges,
    prune_hinges,
    rank_hinges,
    rmse,
    verify_monotone,
)
from hingekit.analysis import continuity_gaps, lipschitz_constant

rng = np.random.default_rng(0)
f = lambda X: np.sin(X[:, 0]) * X[:, 1]
X = rng.uniform(-2, 2, (800, 2))
y = f(X) + 0.05 * rng.normal(size=800)
Xt = rng.uniform(-2, 2, (4000, 2))
box = [[-2, 2], [-2, 2]]

model = AdditiveHingeRegressor(8, random_state=0).fit(X, y)
tree = HingingHyperplaneTree(3, random_state=0).fit(X, y)

print("1. Regions")
regions = linear_regions(model, X, bounds=box)
print(
    f"   the sum of 8 hinges has {len(regions)} linear regions in the box; "
    f"the data visit {sum(r.n_samples > 0 for r in regions)}"
)
print(f"   the tree of depth 3 has {len(linear_regions(tree))} linear pieces")

print("\n2. Exact answers")
ex = extrema(model, box)
print(f"   largest value in the box : {ex['max']:.3f} at x = {np.round(ex['argmax'], 2).tolist()}")
print(f"   smallest value in the box: {ex['min']:.3f} at x = {np.round(ex['argmin'], 2).tolist()}")
print(f"   steepest slope           : {lipschitz_constant(regions):.2f} per unit of input")
mono = verify_monotone(model, 1, bounds=[[0.3, 2], [-2, 2]])
print(
    f"   rising in x2 wherever x1 > 0.3: {mono['local']} "
    f"(smallest local coefficient {mono['worst_coefficient']:+.3f})"
)
gaps = continuity_gaps(tree, X)
print(
    f"   the tree jumps by up to {max(g['max_gap'] for g in gaps):.2f} at its splits; "
    "the sum of hinges has no jumps"
)

print("\n3. Which hinges matter")
ranking = rank_hinges(model, X, y)
for k, ratio in zip(ranking.order, ranking.err, strict=True):
    print(f"   hinge {k + 1}: {100 * ratio:5.1f} % of the nonlinear variance")
print("   test RMSE by number of hinges kept:", end="")
for n_keep in (8, 6, 4, 2):
    small = prune_hinges(model, X, y, n_keep=n_keep)
    print(f"  {n_keep}: {rmse(f(Xt), small.predict(Xt)):.3f}", end="")
merged, log = merge_hinges(model, X, y, threshold=0.8)
print(
    f"\n   merging hinges that make the same split: {len(log)} merged, "
    f"test RMSE {rmse(f(Xt), merged.predict(Xt)):.3f}"
)

print("\n4. The tree as fuzzy rules")
view = FuzzyHingeModel.from_tree(tree, X, sharpness=np.inf)
print(f"   crisp rules reproduce the tree: {np.allclose(view.predict(X), tree.predict(X))}")
print(f"   test RMSE, crisp tree               : {rmse(f(Xt), tree.predict(Xt)):.4f}")
view = FuzzyHingeModel.from_tree(tree, X).fit_sharpness(X, y)
print(
    f"   test RMSE, soft splits (sharpness {view.sharpness:4.1f}): {rmse(f(Xt), view.predict(Xt)):.4f}"
)
view.refit_consequents(X, y)
print(f"   test RMSE, consequents re-estimated : {rmse(f(Xt), view.predict(Xt)):.4f}")
line = np.column_stack([np.linspace(-2, 2, 4001), np.full(4001, 0.3)])
print(
    f"   largest step along a line: tree {np.abs(np.diff(tree.predict(line))).max():.3f}, "
    f"soft tree {np.abs(np.diff(view.predict(line))).max():.3f}"
)
print("   the first gate, as fuzzy sets of single inputs:")
for s in view.univariate_sets(0):
    print(
        f"     x{s['feature'] + 1} is {s['label']:4s} around {s['center']:+.2f} "
        f"(relevance {s['relevance']:.2f})"
    )
print("   two of the rules:")
for rule in view.rules(["x1", "x2"], digits=2)[:2]:
    print("    ", rule)
