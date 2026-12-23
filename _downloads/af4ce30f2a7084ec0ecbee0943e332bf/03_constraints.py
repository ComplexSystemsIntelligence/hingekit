"""
Prior knowledge as constraints on the local linear models
=========================================================

Run:  python examples/03_constraints.py [--plot]

.. admonition:: In the book

   `Chapter 6 of the book <../book/06-telling-the-model-what-is.html>`__, *Telling the model what is known*, explains the method. Its worked example, :ref:`sphx_glr_auto_examples_book_ch06_constraints.py`, goes through the functions and their parameters step by step.
"""

from __future__ import annotations

import sys

import numpy as np

from hingekit import HingingHyperplaneTree, constraints, free_run, narx_regressors, rmse
from hingekit.datasets import make_water_heater

# --- 1. A monotone relation, few noisy samples ------------------------------------------
rng = np.random.default_rng(0)


def saturation(x: np.ndarray) -> np.ndarray:
    return 1.0 - np.exp(-1.5 * x)


X = rng.uniform(0.0, 4.0, size=(60, 1))
y = saturation(X[:, 0]) + 0.15 * rng.standard_normal(60)
grid = np.linspace(0.0, 4.0, 400)[:, None]

print("A saturating curve that can only rise, 60 noisy samples, tree of depth 2")
header = f"  {'':24s} {'smallest slope':>15s} {'RMSE to the true curve':>24s}"
print(header + f" {'local models':>14s} {'falling':>9s}")
curves = {}
trees = {}
for label, kwargs in {
    "no constraint": {},
    "monotone increasing": {"constraints": constraints.monotone(1, 0)},
}.items():
    tree = HingingHyperplaneTree(max_depth=2, min_samples_leaf=6, random_state=0, **kwargs).fit(
        X, y
    )
    slopes = tree.local_models(grid)[0][:, 0]
    curves[label] = tree.predict(grid)
    trees[label] = tree
    error = rmse(saturation(grid[:, 0]), curves[label])
    planes = np.unique(np.vstack([leaf.hinge.theta for leaf in tree.leaves_]).round(9), axis=0)
    falling = int((planes[:, 0] < -1e-9).sum())
    print(f"  {label:24s} {slopes.min():15.3f} {error:24.4f} {len(planes):14d} {falling:9d}")

# The constraint binds the local models.  At a split the tree steps from one local model
# to another, and that step is free: it can go down.
step = float(np.diff(curves["monotone increasing"]).min())
print(f"  largest fall of the monotone tree between two points of a grid: {max(0.0, -step):.3f}")
n_repeats, stepping_down = 40, 0
for seed in range(1, n_repeats + 1):
    rng_repeat = np.random.default_rng(seed)
    X_repeat = rng_repeat.uniform(0.0, 4.0, size=(60, 1))
    y_repeat = saturation(X_repeat[:, 0]) + 0.15 * rng_repeat.standard_normal(60)
    repeat = HingingHyperplaneTree(
        max_depth=2, min_samples_leaf=6, random_state=0, constraints=constraints.monotone(1, 0)
    ).fit(X_repeat, y_repeat)
    stepping_down += bool(np.diff(repeat.predict(grid)).min() < -1e-9)
print(f"  other samples of the same curve: {stepping_down} of {n_repeats} monotone trees fall")
print("  somewhere, each time at a split between two local models")

# --- 2. Bounds on the steady-state gain of a dynamic model ------------------------------
# Heating can only raise the outlet temperature, and the steepest part of the heater's
# static characteristic has a slope of about 41.5 degrees per unit of heating signal.
# With short, noisy records the identified local gains do not always respect this.
N_Y, N_U, DELAY = 2, 2, 3
LOW, HIGH = 0.0, 42.0
test = make_water_heater(1000, random_state=1)
lag = max(N_Y, DELAY + N_U - 1)


def gains(tree: HingingHyperplaneTree) -> np.ndarray:
    planes = np.vstack([leaf.hinge.theta for leaf in tree.leaves_])
    return planes[:, N_Y : N_Y + N_U].sum(axis=1) / (1.0 - planes[:, :N_Y].sum(axis=1))


settings = {
    "no constraint": {},
    "gain between 0 and 42": {
        "constraints": constraints.gain_bounds(N_Y, N_U, lower=LOW, upper=HIGH)
    },
}
implausible = dict.fromkeys(settings, 0)
record_gains: dict[str, list[np.ndarray]] = {label: [] for label in settings}
errors: dict[str, list[float]] = {label: [] for label in settings}
n_records = 20
for seed in range(n_records):
    record = make_water_heater(300, random_state=100 + seed)
    noisy = record.y + 0.1 * np.random.default_rng(seed).standard_normal(300)
    X_train, y_train = narx_regressors(noisy, record.u, n_y=N_Y, n_u=N_U, delay=DELAY)
    for label, kwargs in settings.items():
        tree = HingingHyperplaneTree(max_depth=1, random_state=0, **kwargs).fit(X_train, y_train)
        local = gains(tree)
        record_gains[label].append(local)
        implausible[label] += bool(local.min() < LOW - 1e-3 or local.max() > HIGH + 1e-3)
        simulated = free_run(
            tree.predict, test.y[:lag], test.u, n_y=N_Y, n_u=N_U, delay=DELAY, clip=(0.0, 60.0)
        )
        errors[label].append(rmse(test.y[lag:], simulated[lag:]))

print(f"\nWater heater, {n_records} records of 300 samples with measurement noise of 0.1 degrees")
print(f"  {'':24s} {'records with an implausible gain':>33s} {'median free-run RMSE':>22s}")
for label in settings:
    print(f"  {label:24s} {implausible[label]:33d} {np.median(errors[label]):22.3f}")
# Where the bounds are not active the two trees are the same model, and their errors
# differ by rounding only: such a record counts as neither better nor worse.
change = np.array(errors["gain between 0 and 42"]) - np.array(errors["no constraint"])
better, worse = int((change < -1e-6).sum()), int((change > 1e-6).sum())
same = n_records - better - worse
print(
    f"  free-run error with the bounds: lower on {better} records, higher on {worse},"
    f" the same on {same}"
)
for label in settings:
    every = np.concatenate(record_gains[label])
    print(f"  local gains, {label}: from {every.min():.1f} to {every.max():.1f}")

if "--plot" in sys.argv:
    import matplotlib.pyplot as plt

    from hingekit import plotting

    blue, orange = plotting.COLORS[:2]
    with plotting.style():
        fig, ax = plt.subplots(figsize=(6.8, 3.7), layout="constrained")
        ax.scatter(
            X[:, 0], y, s=13, color="#9a9a9a", alpha=0.7, linewidths=0, label="60 noisy samples"
        )
        ax.plot(
            grid[:, 0],
            saturation(grid[:, 0]),
            color="black",
            linewidth=1.1,
            linestyle="--",
            label="true curve",
        )
        ax.plot(grid[:, 0], curves["no constraint"], color=orange, label="tree without constraint")
        ax.plot(
            grid[:, 0], curves["monotone increasing"], color=blue, label="tree that may only rise"
        )
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(axis="y")
        ax.legend(loc="lower right")
        fig.savefig("constraints_monotone.png", dpi=150)

        # The same two trees in the plane of their parameters: one point per local model.
        fig, ax = plt.subplots(figsize=(6.8, 3.7), layout="constrained")
        points = {
            label: np.unique(
                np.vstack([leaf.hinge.theta for leaf in tree.leaves_]).round(9), axis=0
            )
            for label, tree in trees.items()
        }
        widest = max(np.abs(p[:, 0]).max() for p in points.values()) * 1.15
        ax.axvspan(0.0, widest, color="#eeeeee", zorder=0)
        ax.axvline(0.0, color="#9a9a9a", linewidth=1.0)
        # Larger marks below, smaller on top: where two models coincide both stay visible.
        ax.scatter(
            *points["monotone increasing"].T,
            s=85,
            color=blue,
            edgecolors="white",
            linewidths=0.7,
            zorder=3,
            label="tree that may only rise",
        )
        ax.scatter(
            *points["no constraint"].T,
            s=26,
            color=orange,
            edgecolors="white",
            linewidths=0.7,
            zorder=4,
            label="tree without constraint",
        )
        ax.set_xlim(-widest, widest)
        ax.margins(y=0.12)
        ax.set_xlabel("slope of the local model")
        ax.set_ylabel("intercept of the local model")
        ax.text(
            0.985,
            0.93,
            "allowed: slope not negative",
            transform=ax.transAxes,
            ha="right",
            color="#666666",
        )
        ax.grid(axis="y")
        ax.legend(loc="lower left")
        fig.savefig("constraints_parameter_plane.png", dpi=150)

        fig, ax = plt.subplots(figsize=(8.6, 4.0), layout="constrained")
        ax.axhspan(LOW, HIGH, color="#eeeeee", zorder=0)
        dots = {"s": 26, "edgecolors": "white", "linewidths": 0.7, "zorder": 3}
        for i in range(n_records):
            free, bounded = (
                record_gains["no constraint"][i],
                record_gains["gain between 0 and 42"][i],
            )
            ax.scatter(np.full(len(free), i + 0.83), free, color=orange, **dots)
            ax.scatter(np.full(len(bounded), i + 1.17), bounded, color=blue, **dots)
        ax.scatter([], [], s=26, color=orange, label="local gains, tree without constraint")
        ax.scatter([], [], s=26, color=blue, label="local gains, tree with gain bounds")
        # Linear between -60 and 60 and logarithmic beyond, because some gains are huge.
        ax.set_yscale("symlog", linthresh=60, linscale=1.6)
        extremes = np.concatenate(record_gains["no constraint"])
        ax.set_ylim(min(-80.0, extremes.min() * 1.6), max(80.0, extremes.max() * 1.6))
        ticks = [
            t
            for t in (-1000, -100, 0, 42, 100, 1000, 10000, 100000)
            if ax.get_ylim()[0] <= t <= ax.get_ylim()[1]
        ]
        ax.set_yticks(ticks, [f"{t:,}".replace(",", " ") for t in ticks])
        ax.minorticks_off()
        ax.set_xticks(range(1, n_records + 1))
        ax.set_xlim(0.3, n_records + 2.9)
        ax.text(
            n_records + 0.85,
            21,
            "physically\npossible:\n0 to 42",
            va="center",
            fontsize=8,
            color="#666666",
        )
        ax.set_xlabel("record (300 samples each, measurement noise 0.1 degrees)")
        ax.set_ylabel(
            "steady-state gain of a local model\n(linear between -60 and 60, logarithmic beyond)"
        )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncols=2)
        fig.savefig("constraints_gains.png", dpi=150)
    print("\nSaved constraints_monotone.png, constraints_parameter_plane.png")
    print("and constraints_gains.png")
