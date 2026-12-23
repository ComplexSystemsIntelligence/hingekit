"""
Beyond the two-plane hinge: convex, difference-of-convex and adaptive models
============================================================================

Three questions, one data set each: a relation that is known to be convex, a surface
that is neither convex nor concave, and a problem with inputs that do not matter.

.. admonition:: In the book

   `Chapter 5 of the book <../book/05-models-that-find-their-own.html>`__, *Models that find their own structure*, explains the method. Its worked example, :ref:`sphx_glr_auto_examples_book_ch05_structure.py`, goes through the functions and their parameters step by step.
"""

import numpy as np
from sklearn.datasets import make_friedman1

from hingekit import (
    AdaptiveHingeRegressor,
    AdditiveHingeRegressor,
    DCHingeRegressor,
    HingeBoostingRegressor,
    HingingHyperplaneTree,
    MaxAffineRegressor,
    rmse,
)
from hingekit.datasets import make_sine_product

rng = np.random.default_rng(0)

print("1. A convex cost curve: energy use against load and ambient temperature")
X = rng.uniform(0, 1, (400, 2))
truth = lambda X: np.max(
    np.c_[0.2 + 0 * X[:, 0], X[:, 0] - 0.1, 2.5 * X[:, 0] + 0.6 * X[:, 1] - 1.2], axis=1
)
y = truth(X) + 0.03 * rng.normal(size=400)
Xt = rng.uniform(0, 1, (2000, 2))
convex = MaxAffineRegressor(3, random_state=0).fit(X, y)
free = AdditiveHingeRegressor(3, random_state=0).fit(X, y)
print(
    f"   max-affine, 3 planes      test RMSE {rmse(truth(Xt), convex.predict(Xt)):.4f}  (convex everywhere)"
)
print(
    f"   sum of 3 hinges           test RMSE {rmse(truth(Xt), free.predict(Xt)):.4f}  (no shape guaranteed)"
)
for plane in convex.planes_[np.argsort(convex.planes_[:, 0])]:
    print(f"   plane: {plane[0]:+.2f}*load {plane[1]:+.2f}*temp {plane[2]:+.2f}")

print("\n2. A surface that is neither convex nor concave: y = 3 sin(x1) sin(x2)")
X, y = make_sine_product(2000, noise=0.1, random_state=0)
Xt, yt = make_sine_product(2000, random_state=1)
for name, model in [
    ("max-affine, 8 planes", MaxAffineRegressor(8, random_state=0)),
    ("difference of convex, 8 + 8", DCHingeRegressor(8, 8, random_state=0)),
    ("sum of 16 hinges", AdditiveHingeRegressor(16, n_restarts=2, init="tree", random_state=0)),
    ("hinge tree, depth 4", HingingHyperplaneTree(4, random_state=0)),
    (
        "60 boosted hinges",
        HingeBoostingRegressor(60, max_depth=0, learning_rate=0.3, random_state=0),
    ),
]:
    print(f"   {name:28s} test RMSE {rmse(yt, model.fit(X, y).predict(Xt)):.3f}")

print("\n3. Ten inputs, five of them irrelevant (Friedman's function)")
X, y = make_friedman1(1500, noise=1.0, random_state=0)
Xt, yt = make_friedman1(3000, noise=0.0, random_state=1)
adaptive = AdaptiveHingeRegressor().fit(X, y)
print(
    f"   adaptive hinge model: {len(adaptive.basis_)} basis functions, "
    f"inputs used: {[int(j) + 1 for j in adaptive.selected_features_]}"
)
print(f"   RMSE to the noise-free function: {rmse(yt, adaptive.predict(Xt)):.3f}")
print("   the model by groups of inputs (standard deviation of each part):")
for row in adaptive.anova_table(X)[:6]:
    names = " and ".join(f"x{j + 1}" for j in row["features"])
    print(f"     {names:10s} {row['n_terms']} terms   {row['std']:.2f}")
