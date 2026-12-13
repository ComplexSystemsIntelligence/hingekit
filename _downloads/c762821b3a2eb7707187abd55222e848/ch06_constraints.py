"""
Prior knowledge as constraints, from a matrix to a safer model
==============================================================

The example of `Chapter 6 of the book <../../book/06-telling-the-model-what-is.html>`__ in detail: what a constraint looks like as numbers, how
much a correct constraint helps as the data get fewer, how to check a fitted
model against it, and how constraints keep the gains and the dynamics of a
process model physical.

.. admonition:: In the book

   This page is the worked example of `Chapter 6 of the book <../../book/06-telling-the-model-what-is.html>`__, *Telling the model what is known*, which gives the theory, the algorithms and the parameters behind it. The same code and output close the chapter in the `web edition <../../book/06-telling-the-model-what-is.html#worked-example>`__ and in the `PDF <../../hingekit-book.pdf>`__. Every function used below links to its page in the API reference.
"""

# %%
# A constraint is a matrix and a vector
# -------------------------------------
# Every constructor of ``hingekit.constraints`` returns a pair ``(A, b)`` that
# stands for :math:`A\theta \le b` on the stacked parameters of the two planes
# of a hinge, each plane with its coefficients first and its intercept last.
# For one input, "both planes are non-decreasing" has two rows; a bound on a
# coefficient has four, an upper and a lower one per plane. ``combine`` stacks
# sets.
import numpy as np

import hingekit as hk
from hingekit import constraints

A, b = constraints.monotone(1, 0)
print("monotone(1, 0):\n", A, b)
A2, b2 = constraints.coefficient_bounds(1, 0, lower=0.0, upper=2.0)
print("coefficient_bounds(1, 0, 0, 2):\n", A2, b2)
both = constraints.combine(
    constraints.monotone(1, 0),
    constraints.coefficient_bounds(1, 0, upper=2.0),
)
print("combined:", both[0].shape[0], "rows")

# %%
# How much a correct constraint is worth
# --------------------------------------
# The saturating curve :math:`y = 1 - e^{-1.5x}` is sampled with noise of 0.15
# and fitted by a tree of depth two, with and without the monotonicity
# constraint, from 30, 60, 120 and 480 samples. Each case is repeated over 20
# data sets. The constraint helps most when the data are few: with 30 samples
# it removes more than a third of the error, with 480 a tenth. Knowledge
# substitutes for data. The last column counts the data sets on which the
# unconstrained tree has a decreasing piece somewhere; this stays the rule even
# with 480 samples, because the flat end of the curve is fitted to noise.
grid = np.linspace(0, 4, 400)[:, None]
truth = 1.0 - np.exp(-1.5 * grid[:, 0])
print(
    "samples  RMSE free  RMSE constrained  free fits that decrease somewhere"
)
for n in (30, 60, 120, 480):
    free_err, cons_err, violations = [], [], 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        X = rng.uniform(0, 4, (n, 1))
        y = 1.0 - np.exp(-1.5 * X[:, 0]) + 0.15 * rng.standard_normal(n)
        leaf = max(4, n // 10)
        free = hk.HingingHyperplaneTree(
            2, min_samples_leaf=leaf, random_state=0
        ).fit(X, y)
        cons = hk.HingingHyperplaneTree(
            2,
            min_samples_leaf=leaf,
            random_state=0,
            constraints=constraints.monotone(1, 0),
        ).fit(X, y)
        free_err.append(hk.rmse(truth, free.predict(grid)))
        cons_err.append(hk.rmse(truth, cons.predict(grid)))
        violations += free.local_models(grid)[0].min() < -1e-9
    print(
        f"{n:7d}  {np.mean(free_err):9.3f}  {np.mean(cons_err):16.3f}  {violations:8d} of 20"
    )

# %%
# Checking a fitted model
# -----------------------
# ``verify_monotone`` inspects every region of a model inside a box, whatever
# the way the model was built. For a pair of trees fitted to 60 samples it
# confirms the constrained one and reports the most negative slope of the
# other.
rng = np.random.default_rng(0)
X = rng.uniform(0, 4, (60, 1))
y = 1.0 - np.exp(-1.5 * X[:, 0]) + 0.15 * rng.standard_normal(60)
free = hk.HingingHyperplaneTree(
    2, min_samples_leaf=6, random_state=0
).fit(X, y)
cons = hk.HingingHyperplaneTree(
    2,
    min_samples_leaf=6,
    random_state=0,
    constraints=constraints.monotone(1, 0),
).fit(X, y)
box = [[0.0, 4.0]]
for label, model in (("free", free), ("constrained", cons)):
    report = hk.verify_monotone(model, 0, bounds=box)
    print(
        f"{label:12s} monotone: {report['local']!s:5}  smallest slope "
        f"{report['worst_coefficient']:+.3f}"
    )

# %%
# Gains that stay physical
# ------------------------
# A water heater is identified from short, noisy records. Each leaf of the tree
# is a local dynamic model, and its steady-state gain is the sum of the input
# coefficients divided by one minus the sum of the output coefficients. Physics
# puts the gain between 0 and 42 degrees per unit of heating signal.
# ``gain_bounds`` imposes this on every local model. The table lists the local
# gains of both trees for five records: without the constraint some are
# negative or far too large, with it all are inside the bounds. The
# one-step-ahead error is the same in four of the five records and slightly
# higher in one: the wrong gains were bought by almost no gain in fit.
from hingekit.datasets import make_water_heater

bounds = constraints.gain_bounds(2, 2, lower=0.0, upper=42.0)


def local_gains(tree):
    return [
        r.coef[2:].sum() / (1 - r.coef[:2].sum())
        for r in hk.linear_regions(tree)
    ]


print(
    "record  gains without constraint        gains with constraint   RMSE free / constrained"
)
for seed in range(5):
    record = make_water_heater(300, random_state=100 + seed)
    noisy = record.y + 0.1 * np.random.default_rng(
        seed
    ).standard_normal(300)
    Xd, yd = hk.narx_regressors(noisy, record.u, n_y=2, n_u=2, delay=3)
    free = hk.HingingHyperplaneTree(1, random_state=0).fit(Xd, yd)
    cons = hk.HingingHyperplaneTree(
        1, constraints=bounds, random_state=0
    ).fit(Xd, yd)
    print(
        f"{seed:6d}  {np.round(local_gains(free), 0)!s:30s}  {np.round(local_gains(cons), 0)!s:22s}"
        f"  {hk.rmse(yd, free.predict(Xd)):.3f} / {hk.rmse(yd, cons.predict(Xd)):.3f}"
    )

# %%
# Shared dynamics
# ---------------
# The equality constraint ``shared_coefficients`` forces the two planes of a
# hinge to have the same coefficients for the past outputs. The local models
# then share their poles and differ in their gain only, the structure of a
# process with a static input nonlinearity. The listing prints the output
# coefficients :math:`a_1, a_2` of the two planes of one hinge, and the
# free-run error of both models on a test record. The error is unchanged,
# while the number of dynamic parameters that the data have to determine is
# halved.
train, test = (
    make_water_heater(1000, random_state=0),
    make_water_heater(1000, random_state=1),
)
shared = constraints.shared_coefficients(4, [0, 1])
for label, kwargs in (
    ("free", {}),
    ("shared", {"equality_constraints": shared}),
):
    est = hk.HingingHyperplaneTree(0, random_state=0, **kwargs)
    model = hk.NARXModel(
        est, n_y=2, n_u=2, delay=3, sample_time=2.0
    ).fit(train.y, train.u)
    theta = est.tree_.hinge.theta
    print(
        f"{label:6s}  plane 1: a = {np.round(theta[0, :2], 3)}   plane 2: a = "
        f"{np.round(theta[1, :2], 3)}   free-run RMSE "
        f"{model.free_run_rmse(test.y, test.u, clip=(0, 60)):.3f}"
    )
