r"""
Questioning a fitted model: regions, exact answers and the hinges that matter
=============================================================================

A sum of eight hinges is fitted to :math:`y = \sin(x_1)\,x_2` and then examined
with the tools of `Chapter 8 of the book <../../book/08-reading-and-questioning-a-fitted.html>`__: its regions are listed, its extrema and its
monotonicity are settled exactly, its sensitivities are summarised, and its
hinges are ranked, pruned and merged.

.. admonition:: In the book

   This page is the worked example of `Chapter 8 of the book <../../book/08-reading-and-questioning-a-fitted.html>`__, *Reading and questioning a fitted model*, which gives the theory, the algorithms and the parameters behind it. The same code and output close the chapter in the `web edition <../../book/08-reading-and-questioning-a-fitted.html#worked-example>`__ and in the `PDF <../../hingekit-book.pdf>`__. Every function used below links to its page in the API reference.
"""

# %%
# The list of regions
# -------------------
# ``linear_regions`` returns one ``Region`` per linear piece that meets the
# box: the inequalities ``A x <= b`` of its polyhedron, the plane ``coef``,
# ``intercept`` that holds in it, a label (the pattern of active hinges) and the
# number of samples inside. The listing shows the four regions with the most
# samples, and counts the regions that no sample has visited: their planes are
# pure extrapolation from the neighbours.
import numpy as np

import hingekit as hk

rng = np.random.default_rng(0)
f = lambda Z: np.sin(Z[:, 0]) * Z[:, 1]
X = rng.uniform(-2, 2, (800, 2))
y = f(X) + 0.05 * rng.normal(size=800)
box = [[-2, 2], [-2, 2]]
model = hk.AdditiveHingeRegressor(8, random_state=0).fit(X, y)

regions = hk.linear_regions(model, X, bounds=box)
print(
    len(regions),
    "regions in the box;",
    sum(r.n_samples == 0 for r in regions),
    "without samples",
)
print("samples   plane (x1, x2, 1)            active hinges")
for r in sorted(regions, key=lambda r: -r.n_samples)[:4]:
    print(
        f"{r.n_samples:7d}   {r.coef[0]:+.2f} {r.coef[1]:+.2f} {r.intercept:+.2f}          {r.label}"
    )
first = max(regions, key=lambda r: r.n_samples)
inside = X[first.contains(X)]
print(
    f"the largest region: A has shape {first.A.shape}; contains() finds {len(inside)} samples in it"
)

# %%
# Exact extrema against sampling
# ------------------------------
# The usual way to find the largest value of a model is to evaluate it at many
# random points. On a piecewise-linear model the answer can be computed: one
# linear programme per region. The listing compares the two. Sampling
# approaches the exact value from below and never certifies it; the exact
# method returns the value, the point, and with it a guarantee. The Lipschitz
# constant, the steepest slope of the model anywhere in the box, is read from
# the same list; it is a little above that of the true function, because a
# few small regions near the corners have steep planes.
exact = hk.extrema(model, box)
print(
    f"exact maximum {exact['max']:.4f} at {np.round(exact['argmax'], 3)}"
    f"   exact minimum {exact['min']:.4f} at {np.round(exact['argmin'], 3)}"
)
for n in (100, 10_000, 1_000_000):
    sample = rng.uniform(-2, 2, (n, 2))
    print(
        f"largest of {n:9,d} random evaluations: {model.predict(sample).max():.4f}"
    )
print(
    f"Lipschitz constant on the box: {hk.lipschitz_constant(regions):.3f}"
    "   (true function: 2.000, at x1 = 0 and x2 = 2)"
)

# %%
# A proof of monotonicity, and a counterexample
# ---------------------------------------------
# The true function increases in :math:`x_2` where :math:`\sin(x_1) > 0`.
# ``verify_monotone`` checks the sign of the coefficient in every region of a
# box. On the right half of the square the model is proven monotone. On the
# whole square it is not, and the report gives the most negative coefficient,
# which is the size of the violation.
for label, bounds in (
    ("x1 in [0.5, 2]", [[0.5, 2], [-2, 2]]),
    ("whole square", box),
):
    report = hk.verify_monotone(model, feature=1, bounds=bounds)
    print(
        f"{label:15s} increasing in x2: {report['local']!s:5}  smallest coefficient "
        f"{report['worst_coefficient']:+.3f}"
    )

# %%
# Sensitivities
# -------------
# The local coefficient of an input is the sensitivity of the output at that
# point. ``local_sensitivity`` summarises its distribution over the data. Both
# inputs have a mean sensitivity near zero and a wide range with both signs:
# their effect reverses across the square, which a single importance number
# would hide. ``feature_importance`` gives that number for completeness.
sens = hk.local_sensitivity(model, X)
print("input   mean     min     max    share positive")
for j, name in enumerate(("x1", "x2")):
    print(
        f"{name:5s}  {sens['mean'][j]:+.2f}   {sens['min'][j]:+.2f}   {sens['max'][j]:+.2f}"
        f"   {sens['share_positive'][j]:.2f}"
    )
print("importance:", np.round(hk.feature_importance(model, X), 2))

# %%
# Ranking, pruning and merging the hinges
# ---------------------------------------
# ``rank_hinges`` orders the hinges by the share of the output variance each
# explains once the earlier ones are in the model. ``prune_hinges`` keeps the
# leading ones and refits the weights. The two leading hinges explain more
# than nine tenths of the variance, and the model built from them alone has
# the right shape. The table shows that accuracy is another matter: every
# reduction costs, and going from eight hinges to six doubles the test error.
# The ranking tells which hinges carry the shape of the model; the table tells
# what a smaller model costs. ``merge_hinges`` removes near-duplicates by
# similarity instead of by contribution.
#
# Error reduction ratios of the eight hinges in the order of their
# selection.
import matplotlib.pyplot as plt

from hingekit import plotting

X_test = rng.uniform(-2, 2, (4000, 2))
ranking = hk.rank_hinges(model, X, y)
print(
    "order of the hinges:",
    ranking.order,
    "  error reduction ratios:",
    np.round(ranking.err, 3),
)
print("\nhinges kept  test RMSE")
for keep in (8, 6, 4, 3, 2):
    small = hk.prune_hinges(model, X, y, n_keep=keep)
    print(
        f"{keep:11d}  {hk.rmse(f(X_test), small.predict(X_test)):.3f}"
    )
merged, pairs = hk.merge_hinges(model, X, y, threshold=0.8)
joined = ", ".join(
    f"{i} and {j} (similarity {s:.2f})" for i, j, s in pairs
)
print(f"\nmerging at similarity 0.8 joins the hinges {joined}:")
print(
    f"{merged.hinges_.shape[0]} hinges left, test RMSE "
    f"{hk.rmse(f(X_test), merged.predict(X_test)):.3f}"
)
with plotting.style():
    fig, ax = plt.subplots(figsize=(4.6, 2.7), layout="constrained")
    plotting.plot_error_reduction(ranking, ax=ax)

# %%
# The jumps of a tree
# -------------------
# A tree is not continuous across the boundaries of its inner nodes.
# ``continuity_gaps`` measures the jump at each such boundary on the samples
# that lie closest to it. The largest jumps of a depth-three tree on these data
# are several times its average error. A model that is accurate on average can
# thus change abruptly between two neighbouring operating points, which is the
# motivation for the soft tree of `Chapter 9 of the book <../../book/09-the-model-as-a-fuzzy.html>`__.
tree = hk.HingingHyperplaneTree(3, random_state=0).fit(X, y)
print(
    f"tree: {len(hk.linear_regions(tree))} linear regions, test RMSE "
    f"{hk.rmse(f(X_test), tree.predict(X_test)):.3f}"
)
for gap in hk.continuity_gaps(tree, X)[:4]:
    print(
        {
            k: (round(v, 3) if isinstance(v, float) else v)
            for k, v in gap.items()
        }
    )
