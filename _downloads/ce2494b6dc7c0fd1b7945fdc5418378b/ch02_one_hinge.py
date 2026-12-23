"""
Finding one hinge, step by step
===============================

One hinge in two inputs is identified from noisy data with every method of
`Chapter 2 of the book <../../book/02-finding-one-hinge.html>`__. The example shows what the functions return, how the fuzzy
memberships look, what the parameters of the clustering change, and how far
the local methods are from the proven optimum.

.. admonition:: In the book

   This page is the worked example of `Chapter 2 of the book <../../book/02-finding-one-hinge.html>`__, *Finding one hinge*, which gives the theory, the algorithms and the parameters behind it. The same code and output close the chapter in the `web edition <../../book/02-finding-one-hinge.html#worked-example>`__ and in the `PDF <../../hingekit-book.pdf>`__. Every function used below links to its page in the API reference.
"""

# %%
# The data
# --------
# The true function is the maximum of two planes, :math:`y = \max(x_1 + 0.5x_2,\,
# -0.8x_1 + x_2 + 0.6)`. The two planes are equal on the line
# :math:`1.8x_1 - 0.5x_2 - 0.6 = 0`, which is the hinge. Noise with a standard
# deviation of 0.1 is added to 400 samples.
import time

import numpy as np

import hingekit as hk

rng = np.random.default_rng(0)
X = rng.uniform(-2, 2, (400, 2))
truth = np.array(
    [[1.0, 0.5, 0.0], [-0.8, 1.0, 0.6]]
)  # rows: planes, intercept last
y = (np.c_[X, np.ones(400)] @ truth.T).max(axis=1) + 0.1 * rng.normal(
    size=400
)
print(X.shape, y.shape)

# %%
# The default method and what it returns
# --------------------------------------
# ``fit_hinge`` runs the constrained fuzzy clustering. It returns a ``HingeFit``:
# the hinge itself with its two planes and its kind, the memberships, the sum of
# squared errors, and diagnostics of the iteration. The planes are recovered to
# two decimals, the kind is found to be a maximum, and the error equals the
# noise level. The difference of the two planes, scaled, is the equation of the
# hinge.
fit = hk.fit_hinge(X, y, random_state=0)
np.set_printoptions(precision=3, suppress=True)
print("kind:", fit.hinge.kind)
print("planes (x1, x2, 1):\n", fit.hinge.theta)
print(
    f"RMSE {fit.rmse:.3f}   iterations {fit.n_iter}   converged {fit.converged}"
    f"   condition {fit.condition:.2f}"
)
d = fit.hinge.theta[0] - fit.hinge.theta[1]
print(
    f"hinge: x1 {d[1] / d[0]:+.2f} x2 {d[2] / d[0]:+.2f} = 0   "
    "(true: x1 -0.28 x2 -0.33 = 0)"
)
print(
    "prediction at (0, 0) and (1, 1):",
    fit.hinge(np.array([[0.0, 0.0], [1.0, 1.0]])),
)

# %%
# The memberships and the fuzziness
# ---------------------------------
# The column ``membership[:, 0]`` is the degree to which a sample belongs to the
# first plane. Far from the hinge it is zero or one; close to the hinge the
# sample is shared. The exponent ``m`` sets the width of the shared band: the
# figure plots the membership against the signed distance of the sample from
# the hinge for three values. With ``m`` near one the split is almost crisp,
# and the method behaves like the hinge-finding algorithm; with a large ``m``
# every sample contributes to both planes and the planes are pulled together.
#
# Membership in the first plane against the distance from the hinge,
# for three values of the fuzziness. Each dot is a sample.
import matplotlib.pyplot as plt

from hingekit import plotting

with plotting.style():
    fig, axes = plt.subplots(
        1, 3, figsize=(7.2, 2.4), sharey=True, layout="constrained"
    )
    for ax, m in zip(axes, (1.3, 2.0, 4.0), strict=True):
        f = hk.fit_hinge(X, y, m=m, refine_steps=0, random_state=0)
        d = f.hinge.theta[0] - f.hinge.theta[1]
        distance = (X @ d[:2] + d[2]) / np.linalg.norm(d[:2])
        ax.scatter(
            distance,
            f.membership[:, 0],
            s=5,
            color=plotting.COLORS[0],
            linewidths=0,
        )
        ax.set_title(f"m = {m}", fontsize=9)
        ax.set_xlabel("signed distance from the hinge")
    axes[0].set_ylabel("membership in plane 1")

# %%
# What the parameters change
# --------------------------
# The data above are easy: every setting finds the hinge. The parameters matter
# when the problem is hard, so the study uses a second data set with five
# inputs, 120 samples and four times the noise. Three parameters are varied:
# the fuzziness ``m``, the initial partition ``init``, and the number of
# polishing steps ``refine_steps``. Each combination is run from 40 seeds with
# a single start (``n_init=1``); a run counts as a success when its error is
# within five per cent of the best error found by an extensive search.
#
# The table has a clear message. Without the polishing steps no run reaches the
# best error: the clustering locates the hinge, but its planes are fitted with
# fuzzy weights and are slightly off for the crisp hinge that is finally used.
# With five polishing steps nearly every run succeeds. The start and the
# fuzziness matter less; the one visible weakness is a random start combined
# with an almost crisp clustering (``m = 1.3``), which is the setting closest
# to the classical hinge-finding algorithm.
Xh = rng.uniform(-2, 2, (120, 5))
planes = np.array(
    [[1.0, 0.5, -0.5, 0.3, 0.0, 0.0], [-0.8, 1.0, 0.4, 0.0, 0.5, 0.6]]
)
yh = (np.c_[Xh, np.ones(120)] @ planes.T).max(
    axis=1
) + 0.4 * rng.normal(size=120)
best = min(
    hk.fit_hinge(Xh, yh, n_init=10, random_state=seed).rmse
    for seed in range(3)
)
print(f"best RMSE found: {best:.3f} (noise 0.4)\n")
print(" m    init     refine   success   mean RMSE")
for m in (1.3, 2.0, 4.0):
    for init in ("gk", "random"):
        for refine in (0, 5):
            errors = np.array(
                [
                    hk.fit_hinge(
                        Xh,
                        yh,
                        m=m,
                        init=init,
                        refine_steps=refine,
                        n_init=1,
                        random_state=seed,
                    ).rmse
                    for seed in range(40)
                ]
            )
            print(
                f"{m:4.1f}  {init:7s}  {refine:6d}   {np.mean(errors < 1.05 * best):7.2f}"
                f"   {errors.mean():9.3f}"
            )

# %%
# The classical methods
# ---------------------
# ``fit_hinge_classical`` runs the hinge-finding algorithm or its damped Newton
# form. On the first, easy data set both reach the same hinge as the clustering
# in less time. The clustering costs more because every iteration solves a
# quadratic programme; that programme is what makes constraints possible
# (`Chapter 6 of the book <../../book/06-telling-the-model-what-is.html>`__).
print("method                 RMSE    time, ms")
for name, call in (
    ("fuzzy clustering", lambda: hk.fit_hinge(X, y, random_state=0)),
    (
        "damped Newton",
        lambda: hk.fit_hinge_classical(
            X, y, method="newton", random_state=0
        ),
    ),
    (
        "hinge finding",
        lambda: hk.fit_hinge_classical(
            X, y, method="hfa", random_state=0
        ),
    ),
):
    start = time.perf_counter()
    for _ in range(5):
        result = call()
    print(
        f"{name:20s}  {result.rmse:.4f}  {1000 * (time.perf_counter() - start) / 5:8.1f}"
    )

# %%
# The proven optimum
# ------------------
# On a subsample of 30 points the mixed-integer programme returns the hinge
# with the smallest possible sum of absolute errors and proves it. The local
# solution minimises squares, not absolute values, and is within ten per cent
# of the optimum on the absolute measure. The global method needs less than a
# second for 30 samples, but its cost grows exponentially with their number,
# so it serves as a reference, not as a replacement.
Xs, ys = X[:30], y[:30]
start = time.perf_counter()
best_fit = hk.fit_hinges_global(Xs, ys, signs=(1.0,), time_limit=60)
seconds = time.perf_counter() - start
local = hk.fit_hinge(Xs, ys, random_state=0)
print(
    f"global: sum of absolute errors {best_fit.sae:.3f}, proven optimal: {best_fit.optimal},"
    f" {seconds:.1f} s"
)
print(
    f"local:  sum of absolute errors {np.abs(ys - local.hinge(Xs)).sum():.3f}"
)
