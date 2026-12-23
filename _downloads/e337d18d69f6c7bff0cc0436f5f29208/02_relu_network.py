"""
The additive hinge model is a ReLU network, and a hinge tree can start it
=========================================================================

Run:  python examples/02_relu_network.py [--plot]

.. admonition:: In the book

   `Chapter 4 of the book <../book/04-sums-maxima-and-shared-hinges.html>`__, *Sums, maxima and shared hinges*, explains the method. Its worked example, :ref:`sphx_glr_auto_examples_book_ch04_sums.py`, goes through the functions and their parameters step by step.
"""

from __future__ import annotations

import sys
import time

import numpy as np
from sklearn.datasets import make_friedman1
from sklearn.model_selection import train_test_split

from hingekit import AdditiveHingeRegressor, HingingHyperplaneTree, rmse

X, y = make_friedman1(3000, noise=1.0, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

# --- 1. The model, written out as a network ---------------------------------------------
model = AdditiveHingeRegressor(n_hinges=6, random_state=0).fit(X_train, y_train)


def relu_network(X: np.ndarray) -> np.ndarray:
    """One hidden layer of rectified linear units with a linear skip connection."""
    weights, biases = model.hinges_[:, :-1], model.hinges_[:, -1]
    hidden = np.maximum(0.0, model.signs_ * (X @ weights.T + biases))  # ReLU
    skip = X @ model.linear_[:-1] + model.linear_[-1]
    return skip + hidden @ model.signs_  # output weights are +1 or -1


print("Additive hinge model with 6 hinges on Friedman's function (10 inputs, noise 1.0)")
difference = np.abs(relu_network(X_test) - model.predict(X_test)).max()
# The difference is rounding error; its exact size depends on the machine.
print(f"  the ReLU network gives the same values : {'yes' if difference < 1e-10 else 'NO'}")
print(f"  test RMSE                              : {rmse(y_test, model.predict(X_test)):.3f}")

# --- 2. Every prediction comes with its linear model ------------------------------------
coef, intercept = model.local_models(X_test[:1])
pattern = model.active(X_test[:1])[0].astype(int)
print(
    f"\nAt the first test point the units {pattern.tolist()} are active; there the model is linear:"
)
print("  gradient:", np.round(coef[0], 2).tolist())
n_regions = len({tuple(row) for row in model.active(X_train).astype(int)})
print(f"  the training data visit {n_regions} of the {2**model.n_hinges} possible linear regions")

# --- 3. Starting the network from a tree ------------------------------------------------
print("\nHow the units are placed before the fit (test RMSE, seconds)")
for label, kwargs in {
    "one random start": {"n_restarts": 1},
    "five random starts": {"n_restarts": 5},
    "one start from a hinge tree": {"n_restarts": 1, "init": "tree"},
}.items():
    tic = time.perf_counter()
    net = AdditiveHingeRegressor(n_hinges=6, random_state=1, **kwargs).fit(X_train, y_train)
    print(
        f"  {label:28s} {rmse(y_test, net.predict(X_test)):.3f}  {time.perf_counter() - tic:5.1f} s"
    )

tree = HingingHyperplaneTree(max_depth=3, random_state=0).fit(X_train, y_train)
tree_error = rmse(y_test, tree.predict(X_test))
print(f"\nFor comparison, a hinge tree of depth 3 ({tree.n_leaves_} leaves): {tree_error:.3f}")

if "--plot" in sys.argv:
    import matplotlib.pyplot as plt

    from hingekit import plotting

    # A picture needs a single input: the same kind of model on a saturating curve.
    rng = np.random.default_rng(0)
    x = rng.uniform(0.0, 4.0, size=(200, 1))
    curve = 1.0 - np.exp(-1.5 * x[:, 0]) + 0.05 * rng.standard_normal(200)
    # Started from a hinge tree, the three kinks land where the curve bends.  Random
    # starts can leave one of them at the edge of the data, where the unit is just a line.
    small = AdditiveHingeRegressor(n_hinges=3, init="tree", random_state=0).fit(x, curve)
    with plotting.style():
        plotting.plot_additive_units_1d(small, x, curve).savefig("relu_units.png", dpi=150)
    print("\nSaved relu_units.png")
