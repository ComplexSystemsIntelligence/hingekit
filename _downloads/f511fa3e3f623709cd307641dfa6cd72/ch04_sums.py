"""
A sum of hinges from the first fit to the choice of its size
============================================================

The models of `Chapter 4 of the book <../../book/04-sums-maxima-and-shared-hinges.html>`__ are applied to one surface and to one convex relation:
a sum of hinges with its formula, its starting points and its regions; the
number of hinges; a convex model; and two outputs that share their hinges.

.. admonition:: In the book

   This page is the worked example of `Chapter 4 of the book <../../book/04-sums-maxima-and-shared-hinges.html>`__, *Sums, maxima and shared hinges*, which gives the theory, the algorithms and the parameters behind it. The same code and output close the chapter in the `web edition <../../book/04-sums-maxima-and-shared-hinges.html#worked-example>`__ and in the `PDF <../../hingekit-book.pdf>`__. Every function used below links to its page in the API reference.
"""

# %%
# A sum of four hinges and its formula
# ------------------------------------
# The data are 1000 samples of :math:`y = \sin(x_1)\,x_2` with a little noise.
# ``AdditiveHingeRegressor`` returns the model as three arrays: the plane
# ``linear_``, the hinge directions ``hinges_`` (one row per hinge, intercept
# last) and their signs. ``describe_additive`` prints them as a formula. A
# ``max`` term bends the surface upwards along its hinge, a ``min`` term
# downwards.
import numpy as np

import hingekit as hk

rng = np.random.default_rng(0)
f = lambda Z: np.sin(Z[:, 0]) * Z[:, 1]
X = rng.uniform(-2, 2, (1000, 2))
y = f(X) + 0.05 * rng.normal(size=1000)
X_test = rng.uniform(-2, 2, (4000, 2))

net = hk.AdditiveHingeRegressor(n_hinges=4, random_state=0).fit(X, y)
print(hk.interpret.describe_additive(net, ["x1", "x2"]))
print(
    "signs:",
    net.signs_,
    "  test RMSE:",
    round(hk.rmse(f(X_test), net.predict(X_test)), 3),
)
print("hinges active at (1, 1):", net.active(np.array([[1.0, 1.0]]))[0])

# %%
# The starting point
# ------------------
# The fit is a nonlinear least-squares problem with local minima, so the start
# decides the result. The table fits six hinges from ten seeds with each of the
# two starts and with one or three restarts. The tree start reaches the best
# error from every seed. A single random start is twice as bad in the worst of
# the ten runs; three random restarts repair most of the damage, at three times
# the cost. The tree start is therefore the default.
print(
    "init     restarts   best    mean    worst  (test RMSE over 10 seeds)"
)
for init in ("tree", "random"):
    for restarts in (1, 3):
        errors = [
            hk.rmse(
                f(X_test),
                hk.AdditiveHingeRegressor(
                    6, init=init, n_restarts=restarts, random_state=seed
                )
                .fit(X, y)
                .predict(X_test),
            )
            for seed in range(10)
        ]
        print(
            f"{init:7s}  {restarts:8d}  {min(errors):.3f}   {np.mean(errors):.3f}   {max(errors):.3f}"
        )

# %%
# Hinges and regions
# ------------------
# Each hinge is a line across the square, and :math:`K` lines in general
# position cut the plane into :math:`1 + K + K(K-1)/2` cells. The count of
# ``linear_regions`` stays below this bound, because not all pairs of hinges
# cross inside the square. The error falls as the regions multiply; the figure
# shows the regions of the model with eight hinges.
#
# The regions of a sum of eight hinges. Every line is a hinge; inside
# each cell the model is one plane.
import matplotlib.pyplot as plt

from hingekit import plotting

box = [[-2, 2], [-2, 2]]
print("hinges  bound  regions in the square  test RMSE")
models = {}
for k in (2, 4, 6, 8):
    models[k] = hk.AdditiveHingeRegressor(
        k, n_restarts=2, random_state=0
    ).fit(X, y)
    regions = hk.linear_regions(models[k], bounds=box)
    print(
        f"{k:6d}  {1 + k + k * (k - 1) // 2:5d}  {len(regions):21d}  "
        f"{hk.rmse(f(X_test), models[k].predict(X_test)):9.3f}"
    )
with plotting.style():
    fig, ax = plt.subplots(figsize=(4.4, 3.9), layout="constrained")
    plotting.plot_regions_2d(
        models[8], [-2, -2], [2, 2], X=X, annotate=False, ax=ax
    )

# %%
# How many hinges
# ---------------
# ``select_size`` answers the question by cross-validation. The mean error
# falls up to eight hinges, and the fall from six to eight is larger than the
# spread over the folds, so both the smallest error and the one-standard-error
# rule choose eight; the rule would accept a smaller model only if the gain of
# the larger one were within that spread. ``information_criteria`` gives a
# second opinion from the training data alone, and agrees. Since the largest
# size tried is the one chosen, the next step in practice is to try larger
# ones.
sizes = [2, 4, 6, 8]
cv = hk.select_size(
    lambda k: hk.AdditiveHingeRegressor(
        k, n_restarts=2, random_state=0
    ),
    X,
    y,
    sizes,
    cv=4,
)
print("hinges  CV RMSE (std)      BIC")
for k, mean, std in zip(sizes, cv["mean"], cv["std"], strict=True):
    bic = hk.information_criteria(models[k], X, y)["bic"]
    print(f"{k:6d}  {mean:.3f} ({std:.3f})  {bic:8.0f}")
print(
    "smallest error:",
    cv["best"],
    "hinges;  one-SE rule:",
    cv["best_one_se"],
    "hinges",
)

# %%
# A convex relation
# -----------------
# When the relation is known to be convex, the max-affine model builds the
# knowledge in: whatever the noise, its fit is convex. The data are a noisy
# parabola. The table shows the error against the true curve for a growing
# number of planes, and for comparison a sum of hinges with the same number of
# linear pieces, which is free to bend either way. From three planes on, the
# convex model is the more accurate of the two at every size. The sorted slopes
# of its planes increase from left to right, which is what convexity means for
# a piecewise-linear curve.
Xc = rng.uniform(-2, 2, (150, 1))
yc = 0.5 * Xc[:, 0] ** 2 + 0.15 * rng.normal(size=150)
grid = np.linspace(-2, 2, 400)[:, None]
print(
    "planes  max-affine  sum of hinges   (RMSE against the true parabola)"
)
for pieces in (2, 3, 4, 6):
    convex = hk.MaxAffineRegressor(n_pieces=pieces, random_state=0).fit(
        Xc, yc
    )
    free = hk.AdditiveHingeRegressor(
        pieces - 1, n_restarts=2, random_state=0
    ).fit(Xc, yc)
    print(
        f"{pieces:6d}  {hk.rmse(0.5 * grid[:, 0] ** 2, convex.predict(grid)):10.3f}"
        f"  {hk.rmse(0.5 * grid[:, 0] ** 2, free.predict(grid)):13.3f}"
    )
slopes = np.sort(convex.planes_[:, 0])
print("slopes of the six planes, sorted:", np.round(slopes, 2))

# %%
# Two outputs with one set of hinges
# ----------------------------------
# Both outputs bend along the line :math:`x_1 + 0.5x_2 = 0`. A separate model
# per output places the hinge twice. With clean data, as here, the two
# positions differ in the third decimal only, so the shared model gains no
# accuracy. What it gains is structure: one hinge, used by both outputs, and
# therefore one partition of the input space, in which the local models of the
# two outputs can be read side by side.
bend = np.abs(X[:, 0] + 0.5 * X[:, 1])
Y = np.column_stack(
    [bend + X[:, 1], 2.0 - 1.5 * bend]
) + 0.05 * rng.normal(size=(1000, 2))
shared = hk.MultiOutputHingeRegressor(n_hinges=1, random_state=0).fit(
    X, Y
)
w = shared.hinges_[0] / shared.hinges_[0, 0]
print(f"shared hinge:    x1 {w[1]:+.3f} x2 {w[2]:+.3f} = 0")
for o in range(2):
    single = hk.AdditiveHingeRegressor(1, random_state=0).fit(
        X, Y[:, o]
    )
    v = single.hinges_[0] / single.hinges_[0, 0]
    print(f"output {o + 1} alone:  x1 {v[1]:+.3f} x2 {v[2]:+.3f} = 0")
error = np.sqrt(np.mean((shared.predict(X) - Y) ** 2, axis=0))
print(
    f"RMSE of the shared model: {error[0]:.3f}, {error[1]:.3f} (noise 0.05)"
)
coef, intercept = shared.local_models(np.array([[1.0, 1.0]]))
print(
    "local models at (1, 1), one row per output:\n",
    np.round(coef[0], 2),
)
