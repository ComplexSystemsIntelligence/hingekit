"""Support vector regression reduced to a handful of fuzzy rules.

A support vector regressor with a Gaussian kernel is a fuzzy rule base with one rule per
support vector.  Three steps shrink it: the reduced set method, merging of similar
fuzzy sets, and selection of the most important rules.

Run:  python examples/07_svr_rule_base.py [--plot]
"""

from __future__ import annotations

import sys

import numpy as np

from hingekit import InterpretableSVR, narx_regressors
from hingekit.datasets import make_hammerstein

LABELS = {
    "svr": "Support vector model",
    "reduced_set": "Step 1, reduced set",
    "merged": "Step 2, set merging",
    "ols": "Step 3, rule selection",
}

# --- 1. One input -----------------------------------------------------------------------
rng = np.random.default_rng(0)
X = np.linspace(-3.0, 3.0, 61)[:, None]
y = np.sinc(X[:, 0]) + 0.05 * rng.standard_normal(61)

model = InterpretableSVR(
    C=100.0,
    epsilon=0.05,
    sigma=0.5,
    n_reduced=8,  # step 1
    similarity_threshold=None,  # step 2 is left out: see below
    n_rules=5,  # step 3
    random_state=0,
).fit(X, y)
# With one input a fuzzy set is a rule.  The reduced set keeps its rules half a kernel
# width apart, so no two sets are similar enough to merge.  Merging pays with several
# inputs, where two rules can share a set on one input and differ on another.

print("One input, 61 noisy samples of sin(pi x) / (pi x)")
print(f"  {'':24s} {'rules':>5s} {'RMSE':>8s}")
for row in model.report_:
    print(f"  {LABELS[row['stage']]:24s} {row['n_rules']:5d} {row['rmse']:8.4f}")
print(f"\n  The final rules (Gaussian sets of width {model.sigma_:.2f} around the stated centres):")
for rule in model.rules(["x"]):
    print("   ", rule)
print(f"    bias: {model.rule_base_.bias:+.3f}")

# --- 2. A dynamic system ----------------------------------------------------------------
# Hammerstein system: v = u**2 feeds y(k+1) = 0.9 y(k) + 0.1 v(k); model y(k) = f(y(k-1), u(k-1)).
system = make_hammerstein(500, random_state=0)
Xd, yd = narx_regressors(system.y, system.u, n_y=1, n_u=1, delay=1)
Xd = (Xd - Xd.min(axis=0)) / (Xd.max(axis=0) - Xd.min(axis=0))
yd = (yd - yd.min()) / (yd.max() - yd.min())

dynamic = InterpretableSVR(
    C=100.0,
    epsilon=0.02,
    sigma=0.3,
    n_reduced=12,
    similarity_threshold=0.9,
    n_rules=8,
    random_state=0,
).fit(Xd, yd)

print("\nHammerstein system, two inputs scaled to [0, 1]")
print(f"  {'':24s} {'rules':>5s} {'fuzzy sets':>10s} {'RMSE':>8s}")
for row in dynamic.report_:
    print(
        f"  {LABELS[row['stage']]:24s} {row['n_rules']:5d} {row['n_fuzzy_sets']:10d}"
        f" {row['rmse']:8.4f}"
    )

if "--plot" in sys.argv:
    import matplotlib.pyplot as plt

    from hingekit import plotting

    blue, orange = plotting.COLORS[:2]
    fine = np.linspace(-3.0, 3.0, 500)[:, None]
    with plotting.style():
        fig, ax = plt.subplots(figsize=(6.8, 3.8), layout="constrained")
        ax.scatter(
            X[:, 0], y, s=13, color="#9a9a9a", alpha=0.75, linewidths=0, label="61 noisy samples"
        )
        ax.plot(
            fine[:, 0],
            np.sinc(fine[:, 0]),
            color="black",
            linewidth=1.1,
            linestyle="--",
            label="true function",
        )
        ax.plot(
            fine[:, 0],
            model.stages_["svr"].predict(fine),
            color=orange,
            linewidth=1.7,
            label=f"support vector model, {model.report_[0]['n_rules']} rules",
        )
        ax.plot(
            fine[:, 0],
            model.predict(fine),
            color=blue,
            label=f"after the three steps, {model.report_[-1]['n_rules']} rules",
        )
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(axis="y")
        ax.legend(loc="upper right")
        fig.savefig("svr_fit.png", dpi=150)

        plotting.plot_memberships(model.rule_base_, X.min(), X.max(), feature_names=["x"]).savefig(
            "svr_memberships.png", dpi=150
        )
    plt.close("all")
    print("\nSaved svr_fit.png and svr_memberships.png")
