"""
Three more members of the family: EHH networks, PARC, and shared hinges
=======================================================================

Run:  python examples/14_ehh_parc_multioutput.py

.. admonition:: In the book

   `Chapter 5 of the book <../book/05-models-that-find-their-own.html>`__, *Models that find their own structure*, explains the method. Its worked example, :ref:`sphx_glr_auto_examples_book_ch05_structure.py`, goes through the functions and their parameters step by step.
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_friedman1

import hingekit as hk
from hingekit.datasets import make_sine_product

# 1. Ten inputs, five of them noise: models that choose their inputs.
X, y = make_friedman1(1500, noise=1.0, random_state=0)
X_test, y_test = make_friedman1(3000, noise=0.0, random_state=1)
print("Friedman's function, test RMSE against the noise-free function:")
for name, model in (
    ("adaptive hinges, stepwise", hk.AdaptiveHingeRegressor(31)),
    ("adaptive hinges, Lasso", hk.AdaptiveHingeRegressor(31, pruning="lasso")),
    ("EHH network", hk.EHHRegressor(random_state=0)),
):
    model.fit(X, y)
    used = ", ".join(f"x{j + 1}" for j in model.selected_features_)
    print(f"  {name:26s} {hk.rmse(y_test, model.predict(X_test)):.3f}   inputs: {used}")
ehh = model
print("EHH network, nodes by the inputs they use:")
for row in ehh.anova_table():
    print(f"  {row['inputs']:8s} {row['n_nodes']:2d} nodes")

# 2. PARC: a partition by a piecewise-linear separator, one plane per region.
X2, y2 = make_sine_product(2000, noise=0.1, random_state=0)
X2_test, y2_test = make_sine_product(3000, random_state=1)
print("\nSine product, PARC with a growing number of regions:")
for k in (4, 8, 12):
    parc = hk.PARCRegressor(k, random_state=0).fit(X2, y2)
    print(f"  {k:2d} regions  test RMSE {hk.rmse(y2_test, parc.predict(X2_test)):.3f}")
regions = hk.linear_regions(parc, X2, bounds=[[-3, 3], [-3, 3]])
print(f"  samples per region: {sorted((r.n_samples for r in regions), reverse=True)}")

# 3. Two outputs that bend at the same places share their hinges.
rng = np.random.default_rng(0)
X3 = rng.uniform(-2, 2, (800, 2))
bend = np.abs(X3[:, 0] + 0.5 * X3[:, 1])
Y3 = np.column_stack([bend + X3[:, 1], 2.0 - 1.5 * bend]) + 0.05 * rng.normal(size=(800, 2))
shared = hk.MultiOutputHingeRegressor(1, random_state=0).fit(X3, Y3)
w = shared.hinges_[0] / shared.hinges_[0, 0]
print("\nTwo outputs, one shared hinge:")
print(f"  hinge found at x1 + {w[1]:.2f} x2 + {w[2]:.2f} = 0   (true: x1 + 0.50 x2 = 0)")
error = np.sqrt(np.mean((shared.predict(X3) - Y3) ** 2, axis=0))
print(f"  RMSE of the two outputs: {error[0]:.3f}, {error[1]:.3f} (noise 0.05)")
