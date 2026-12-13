"""Compute every figure of the book, and the numbers its text quotes.

Usage:  python book/build_figures.py

The figures are written to book/figures/*.pdf and the numbers to
book/figures/numbers.json; book/build_numbers.py turns the latter into LaTeX macros,
so that no number in the text is typed by hand.
"""

from __future__ import annotations

import json
import pathlib
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from sklearn.datasets import make_friedman1
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier

import hingekit as hk
from hingekit import constraints, plotting
from hingekit.analysis import continuity_gaps, lipschitz_constant
from hingekit.datasets import (
    make_hinge,
    make_ph_process,
    make_piecewise_classes,
    make_sine_product,
    make_water_heater,
)
from hingekit.mlops import optimize_output, to_milp
from hingekit.processes import PHProcess, WaterHeater

OUT = pathlib.Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
NUM: dict[str, float | int | str] = {}
C = plotting.COLORS


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def chapter_one_hinge() -> None:
    X, y = make_hinge(300, noise=0.1, random_state=0)
    fits = {
        "fcrm": hk.fit_hinge(X, y, random_state=0),
        "newton": hk.fit_hinge_classical(X, y, method="newton", random_state=0),
        "hfa": hk.fit_hinge_classical(X, y, method="hfa", random_state=0),
    }
    for key, fit in fits.items():
        d = fit.hinge.theta[0] - fit.hinge.theta[1]
        NUM[f"hinge_{key}_kink"] = round(float(-d[1] / d[0]), 3)
        NUM[f"hinge_{key}_rmse"] = round(fit.rmse, 4)
    tree = hk.HingingHyperplaneTree(0, random_state=0).fit(X, y)
    fig, ax = plt.subplots(figsize=(5.2, 3.0), layout="constrained")
    plotting.plot_hinge_tree_1d(tree, X, y, ax=ax)
    save(fig, "hinge_fit")

    # How often does each method find the hinge?  Repeated on noisy samples, one start.
    rng = np.random.default_rng(0)
    hits = {"fcrm": 0, "newton": 0, "hfa": 0}
    seconds = dict.fromkeys(hits, 0.0)
    runs = 100
    for seed in range(runs):
        Xr = rng.uniform(-2, 3, (120, 1))
        yr = np.maximum(0.8 * Xr[:, 0], -1.2 * Xr[:, 0] + 1) + 0.3 * rng.normal(size=120)
        for key in hits:
            start = time.perf_counter()
            if key == "fcrm":
                fit = hk.fit_hinge(Xr, yr, n_init=1, random_state=seed)
            else:
                fit = hk.fit_hinge_classical(Xr, yr, method=key, n_init=1, random_state=seed)
            seconds[key] += time.perf_counter() - start
            d = fit.hinge.theta[0] - fit.hinge.theta[1]
            hits[key] += int(abs(d[0]) > 1e-9 and abs(-d[1] / d[0] - 0.5) < 0.25)
    for key in hits:
        NUM[f"hits_{key}"] = hits[key]
        NUM[f"ms_{key}"] = round(1000 * seconds[key] / runs, 1)

    Xs, ys = X[:40], y[:40]
    best = hk.fit_hinges_global(Xs, ys, time_limit=60)
    local = hk.fit_hinge(Xs, ys, random_state=0)
    NUM["global_sae"] = round(best.sae, 3)
    NUM["local_sae"] = round(float(np.sum(np.abs(ys - local.hinge(Xs)))), 3)


def chapter_models() -> None:
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 2 * np.pi, (300, 1))
    truth = np.sin(X[:, 0])
    y = truth + 0.05 * rng.normal(size=300)
    tree = hk.HingingHyperplaneTree(
        max_depth=6, growth="greedy", max_leaves=3, random_state=0
    ).fit(X, y)
    with plotting.style():
        save(plotting.plot_tree_1d(tree, X, y), "tree_panels")
        net = hk.AdditiveHingeRegressor(3, n_restarts=1, init="tree", random_state=0).fit(X, y)
        save(plotting.plot_additive_units_1d(net, X, y), "relu_units")

    X2 = rng.uniform(-1, 1, (600, 2))
    y2 = np.maximum(X2[:, 0] + X2[:, 1], 0.5 - X2[:, 0] + 0.5 * X2[:, 1])
    y2 = y2 + np.maximum(0.0, X2[:, 1] - 0.5 * X2[:, 0] - 0.5)
    tree2 = hk.HingingHyperplaneTree(1, random_state=0).fit(X2, y2)
    with plotting.style():
        fig, ax = plt.subplots(figsize=(5.0, 4.2), layout="constrained")
        plotting.plot_regions_2d(tree2, [-1, -1], [1, 1], X=X2, ax=ax)
        save(fig, "tree_regions")

    # convex and difference-of-convex in one input
    x = np.linspace(-2, 2, 400)[:, None]
    Xc = rng.uniform(-2, 2, (250, 1))
    y_convex = 0.5 * Xc[:, 0] ** 2 + 0.08 * rng.normal(size=250)
    y_wave = np.sin(2.2 * Xc[:, 0]) + 0.3 * Xc[:, 0] + 0.08 * rng.normal(size=250)
    convex = hk.MaxAffineRegressor(4, random_state=0).fit(Xc, y_convex)
    dc = hk.DCHingeRegressor(3, 3, random_state=0).fit(Xc, y_wave)
    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), layout="constrained")
        axes[0].scatter(Xc, y_convex, s=6, color=plotting.REFERENCE, linewidths=0)
        for plane in convex.planes_:
            axes[0].plot(x, x[:, 0] * plane[0] + plane[1], color=C[0], linewidth=0.7, alpha=0.5)
        axes[0].plot(x, convex.predict(x), color=C[0], label="maximum of 4 planes")
        axes[0].set_ylim(-0.4, 2.3)
        axes[0].set_title("Convex data: max-affine model", fontsize=9)
        axes[1].scatter(Xc, y_wave, s=6, color=plotting.REFERENCE, linewidths=0)
        Xe = np.hstack([x, np.ones((400, 1))])
        up, down = (Xe @ dc.convex_.T).max(axis=1), (Xe @ dc.concave_.T).min(axis=1)
        axes[1].plot(x, up - up.mean(), color=C[2], linewidth=1.0, label="convex part (shifted)")
        axes[1].plot(x, down - down.mean(), color=C[1], linewidth=1.0, label="concave part (shifted)")
        axes[1].plot(x, dc.predict(x), color=C[0], label="their sum")
        axes[1].set_title("Wavy data: difference of convex", fontsize=9)
        for ax in axes:
            ax.set_xlabel("x")
            ax.legend(fontsize=7, loc="upper left")
        save(fig, "convex_dc")
    NUM["dc_r2"] = round(float(dc.score(Xc, y_wave)), 3)

    # adaptive hinges on Friedman's function
    Xf, yf = make_friedman1(1500, noise=1.0, random_state=0)
    Xt, yt = make_friedman1(3000, noise=0.0, random_state=1)
    ahh = hk.AdaptiveHingeRegressor().fit(Xf, yf)
    NUM["ahh_terms"] = len(ahh.basis_)
    NUM["ahh_inputs"] = ", ".join(str(int(j) + 1) for j in ahh.selected_features_)
    NUM["ahh_rmse"] = round(hk.rmse(yt, ahh.predict(Xt)), 3)
    truths = [
        None,
        None,
        lambda v: 20 * (v - 0.5) ** 2,
        lambda v: 10 * v,
        lambda v: 5 * v,
    ]
    with plotting.style():
        fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.3), layout="constrained", sharey=False)
        grid = np.linspace(0, 1, 200)
        for ax, j in zip(axes[:3], (2, 3, 4), strict=True):
            probe = np.full((200, 10), 0.5)
            probe[:, j] = grid
            part = ahh.component(probe, (j,))
            ax.plot(grid, part - part.mean(), color=C[0], label="model")
            true = truths[j](grid)
            ax.plot(grid, true - true.mean(), color=plotting.INK, linewidth=0.9,
                    linestyle=(0, (4, 2)), label="true")
            ax.set_xlabel(f"x{j + 1}")
            ax.set_title(f"term of x{j + 1}", fontsize=8)
        axes[0].legend(fontsize=7)
        axes[3].bar(np.arange(1, 11), ahh.feature_importances_, color=C[0], width=0.6)
        axes[3].set_xticks(np.arange(1, 11))
        axes[3].set_xlabel("input")
        axes[3].set_title("importance", fontsize=8)
        save(fig, "adaptive_terms")

    # the six regression models on three sets, for the comparison table of the chapter
    Xs, ys = make_sine_product(2000, noise=0.1, random_state=0)
    Xst, yst = make_sine_product(3000, random_state=1)
    Xft, yft = make_friedman1(3000, noise=0.0, random_state=1)
    models = {
        "tree": lambda: hk.HingingHyperplaneTree(3, random_state=0),
        "sum": lambda: hk.AdditiveHingeRegressor(8, n_restarts=2, init="tree", random_state=0),
        "dc": lambda: hk.DCHingeRegressor(6, 6, n_restarts=3, random_state=0),
        "ahh": lambda: hk.AdaptiveHingeRegressor(),
        "boost": lambda: hk.HingeBoostingRegressor(100, random_state=0),
        "linear": lambda: LinearRegression(),
    }
    for key, make in models.items():
        NUM[f"cmp_{key}_friedman"] = round(hk.rmse(yft, make().fit(Xf, yf).predict(Xft)), 2)
        NUM[f"cmp_{key}_sine"] = round(hk.rmse(yst, make().fit(Xs, ys).predict(Xst)), 2)


def chapter_constraints() -> None:
    rng = np.random.default_rng(0)
    X = rng.uniform(0.0, 4.0, size=(60, 1))
    y = 1.0 - np.exp(-1.5 * X[:, 0]) + 0.15 * rng.standard_normal(60)
    grid = np.linspace(0, 4, 400)[:, None]
    truth = 1.0 - np.exp(-1.5 * grid[:, 0])
    free = hk.HingingHyperplaneTree(2, min_samples_leaf=6, random_state=0).fit(X, y)
    bound = hk.HingingHyperplaneTree(
        2, min_samples_leaf=6, constraints=constraints.monotone(1, 0), random_state=0
    ).fit(X, y)
    NUM["mono_free_slope"] = round(float(free.local_models(grid)[0].min()), 2)
    NUM["mono_bound_slope"] = round(float(bound.local_models(grid)[0].min()) + 0.0, 2)
    NUM["mono_free_rmse"] = round(hk.rmse(truth, free.predict(grid)), 3)
    NUM["mono_bound_rmse"] = round(hk.rmse(truth, bound.predict(grid)), 3)
    with plotting.style():
        fig, ax = plt.subplots(figsize=(5.4, 3.0), layout="constrained")
        ax.scatter(X, y, s=9, color=plotting.REFERENCE, linewidths=0, label="samples")
        ax.plot(grid, truth, color=plotting.INK, linewidth=0.9, linestyle=(0, (4, 2)), label="true curve")
        ax.plot(grid, free.predict(grid), color=C[1], linewidth=1.3, label="tree without constraint")
        ax.plot(grid, bound.predict(grid), color=C[0], label="tree with monotone local models")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.legend(fontsize=7)
        save(fig, "constraints_monotone")

    # gain bounds on short noisy records of the heater
    outside, gains_free, gains_bound = 0, [], []
    for seed in range(20):
        record = make_water_heater(300, random_state=100 + seed)
        noisy = record.y + 0.1 * np.random.default_rng(seed).standard_normal(300)
        Xd, yd = hk.narx_regressors(noisy, record.u, n_y=2, n_u=2, delay=3)
        for cons, store in ((None, gains_free), (constraints.gain_bounds(2, 2, lower=0.0, upper=42.0), gains_bound)):
            tree = hk.HingingHyperplaneTree(1, constraints=cons, random_state=0).fit(Xd, yd)
            g = []
            for region in hk.linear_regions(tree):
                a, b = region.coef[:2], region.coef[2:]
                g.append(b.sum() / (1 - a.sum()))
            store.append(g)
        outside += int(any(v < -1e-6 or v > 42 + 1e-6 for v in gains_free[-1]))
    NUM["gain_records_outside"] = outside
    NUM["gain_free_min"] = round(float(min(min(g) for g in gains_free)), 0)
    NUM["gain_free_max"] = round(float(max(max(g) for g in gains_free)), 0)
    NUM["gain_bound_max"] = round(float(max(max(g) for g in gains_bound)), 1)
    NUM["gain_bound_min"] = round(float(min(min(g) for g in gains_bound)) + 0.0, 1)


def chapter_classification() -> None:
    X, y = make_piecewise_classes(900, n_classes=3, noise=0.15, random_state=0)
    Xt, yt = make_piecewise_classes(3000, n_classes=3, noise=0.15, random_state=1)
    models = {
        "logistic": LogisticRegression(max_iter=500),
        "cart": DecisionTreeClassifier(max_depth=4, random_state=0),
        "hingetree": hk.HingeTreeClassifier(2, random_state=0),
        "additive": hk.AdditiveHingeClassifier(3, random_state=0),
    }
    for key, model in models.items():
        NUM[f"clf_{key}"] = round(float(model.fit(X, y).score(Xt, yt)), 3)
    NUM["clf_regions"] = len(np.unique(models["additive"].active(X), axis=0))
    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained")
        plotting.plot_decision_regions_2d(models["logistic"], X, y, ax=axes[0])
        axes[0].set_title("Logistic regression", fontsize=9)
        plotting.plot_decision_regions_2d(models["additive"], X, y, ax=axes[1])
        axes[1].set_title("Additive hinge classifier, 3 hinges", fontsize=9)
        axes[0].get_legend().remove()
        save(fig, "classification")


def chapter_reading() -> None:
    rng = np.random.default_rng(0)
    f = lambda Z: np.sin(Z[:, 0]) * Z[:, 1]  # noqa: E731
    X = rng.uniform(-2, 2, (800, 2))
    y = f(X) + 0.05 * rng.normal(size=800)
    Xt = rng.uniform(-2, 2, (4000, 2))
    box = [[-2, 2], [-2, 2]]
    model = hk.AdditiveHingeRegressor(8, random_state=0).fit(X, y)
    tree = hk.HingingHyperplaneTree(3, random_state=0).fit(X, y)
    regions = hk.linear_regions(model, X, bounds=box)
    ex = hk.extrema(model, box)
    NUM["read_regions"] = len(regions)
    NUM["read_visited"] = sum(r.n_samples > 0 for r in regions)
    NUM["read_max"] = round(ex["max"], 2)
    NUM["read_argmax"] = f"({ex['argmax'][0]:.1f}, {ex['argmax'][1]:.1f})"
    NUM["read_lipschitz"] = round(lipschitz_constant(regions), 2)
    NUM["read_tree_pieces"] = len(hk.linear_regions(tree))
    NUM["read_tree_gap"] = round(max(g["max_gap"] for g in continuity_gaps(tree, X)), 2)
    ranking = hk.rank_hinges(model, X, y)
    NUM["rank_top_two"] = round(100 * float(ranking.err[:2].sum()), 0)
    for keep in (8, 6, 4, 2):
        small = hk.prune_hinges(model, X, y, n_keep=keep)
        NUM[f"prune_{keep}"] = round(hk.rmse(f(Xt), small.predict(Xt)), 3)
    crisp_rmse = hk.rmse(f(Xt), tree.predict(Xt))
    view = hk.FuzzyHingeModel.from_tree(tree, X).fit_sharpness(X, y)
    NUM["soft_sharpness"] = round(view.sharpness, 0)
    view.refit_consequents(X, y)
    NUM["soft_rmse"] = round(hk.rmse(f(Xt), view.predict(Xt)), 4)
    NUM["crisp_rmse"] = round(crisp_rmse, 4)
    line = np.column_stack([np.linspace(-2, 2, 4001), np.full(4001, 0.3)])
    NUM["crisp_step"] = round(float(np.abs(np.diff(tree.predict(line))).max()), 2)
    NUM["soft_step"] = round(float(np.abs(np.diff(view.predict(line))).max()), 3)
    with plotting.style():
        fig, ax = plt.subplots(figsize=(4.8, 4.1), layout="constrained")
        plotting.plot_regions_2d(model, [-2, -2], [2, 2], X=X, annotate=False, ax=ax)
        ax.plot(*ex["argmax"], marker="^", color=plotting.INK, markersize=7, clip_on=False)
        ax.plot(*ex["argmin"], marker="v", color=plotting.INK, markersize=7, clip_on=False)
        save(fig, "reading_regions")

        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), layout="constrained")
        plotting.plot_error_reduction(ranking, ax=axes[0])
        coords, share = hk.FuzzyHingeModel.from_additive(model, X, sharpness=5.0).gate_map(X)
        plotting.plot_gate_map(coords, ax=axes[1], share=share)
        save(fig, "reading_ranking")

        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), layout="constrained")
        axes[0].plot(line[:, 0], f(line), color=plotting.INK, linewidth=0.9, linestyle=(0, (4, 2)), label="true")
        axes[0].plot(line[:, 0], tree.predict(line), color=C[1], linewidth=1.2, label="tree, crisp splits")
        axes[0].plot(line[:, 0], view.predict(line), color=C[0], label="tree, soft splits")
        axes[0].set_xlabel("x1  (x2 = 0.3)")
        axes[0].set_ylabel("y")
        axes[0].legend(fontsize=7)
        grid = np.linspace(-2, 2, 300)
        for s, colour in zip(view.univariate_sets(0), (C[0], C[1]), strict=True):
            mu = 1 / (1 + np.exp(-s["slope"] * (grid - s["center"])))
            axes[1].plot(grid, mu, color=colour, label=f"x{s['feature'] + 1} is {s['label']}")
        axes[1].set_xlabel("value of the input")
        axes[1].set_ylabel("membership")
        axes[1].legend(fontsize=7)
        save(fig, "reading_soft_tree")
    NUM["gate_share"] = round(100 * share, 0)


def chapter_dynamics() -> dict:
    train, test = make_water_heater(1000, random_state=0), make_water_heater(1000, random_state=1)
    shared = constraints.shared_coefficients(4, [0, 1])
    estimators = {
        "linear": LinearRegression(),
        "tree": hk.HingingHyperplaneTree(1, random_state=0),
        "shared": hk.HingingHyperplaneTree(1, equality_constraints=shared, random_state=0),
        "sum": hk.AdditiveHingeRegressor(3, random_state=0),
    }
    fitted, runs = {}, {}
    for key, est in estimators.items():
        model = hk.NARXModel(est, n_y=2, n_u=2, delay=3, sample_time=2.0).fit(train.y, train.u)
        fitted[key] = model
        one = hk.rmse(test.y[model.lag :], model.predict(test.y, test.u))
        NUM[f"dyn_{key}_one"] = round(one, 3)
        NUM[f"dyn_{key}_free"] = round(model.free_run_rmse(test.y, test.u, clip=(0, 60)), 2)
        runs[key] = model.simulate(test.y, test.u, clip=(0, 60))
    heater = WaterHeater()
    u_grid = np.linspace(0.02, 0.98, 49)
    true_curve = heater.static_output(u_grid)
    curve = fitted["sum"].static_curve(u_grid, y_start=float(true_curve[0]))
    with plotting.style():
        fig = plotting.plot_simulation(
            test.y,
            {"linear model": runs["linear"], "hinge tree, shared dynamics": runs["shared"],
             "sum of 3 hinges": runs["sum"]},
            test.u,
            window=slice(100, 520),
            y_label="outlet temperature, °C",
            u_label="heating signal",
        )
        save(fig, "dynamics_free_run")
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), layout="constrained")
        axes[0].plot(u_grid, true_curve, color=plotting.INK, linewidth=0.9, linestyle=(0, (4, 2)), label="process")
        axes[0].plot(u_grid, curve["y"], color=C[0], label="sum of 3 hinges")
        axes[0].set_xlabel("heating signal")
        axes[0].set_ylabel("steady-state temperature, °C")
        axes[0].legend(fontsize=7)
        axes[1].plot(u_grid, np.gradient(true_curve, u_grid), color=plotting.INK, linewidth=0.9,
                     linestyle=(0, (4, 2)), label="process")
        axes[1].step(u_grid, curve["gain"], where="mid", color=C[0], label="local models")
        axes[1].set_xlabel("heating signal")
        axes[1].set_ylabel("gain, °C per unit")
        axes[1].legend(fontsize=7)
        save(fig, "dynamics_static")
    local = fitted["sum"].local_arx([25.0, 25.0], [0.5, 0.5])
    NUM["dyn_local_gain"] = round(local["gain"], 1)
    NUM["dyn_local_tau"] = round(float(local["time_constants"][0]), 1)

    # the pH process
    ptrain, ptest = make_ph_process(2000, random_state=0), make_ph_process(1500, random_state=1)
    known = constraints.combine(
        constraints.monotone(2, 1), constraints.coefficient_bounds(2, 0, lower=0.0, upper=0.97)
    )
    process = PHProcess()
    flows = np.linspace(506, 524, 37)
    with plotting.style():
        fig, ax = plt.subplots(figsize=(5.2, 3.0), layout="constrained")
        ax.plot(flows, process.static_output(flows), color=plotting.INK, linewidth=0.9,
                linestyle=(0, (4, 2)), label="process")
        for key, est, colour, label in (
            ("ph_free", hk.HingingHyperplaneTree(2, random_state=0), C[1], "hinge tree"),
            ("ph_known", hk.HingingHyperplaneTree(2, constraints=known, random_state=0), C[0],
             "hinge tree with prior knowledge"),
        ):
            model = hk.NARXModel(est, n_y=1, n_u=1, delay=1, sample_time=0.2).fit(ptrain.y, ptrain.u)
            NUM[f"{key}_free_run"] = round(model.free_run_rmse(ptest.y, ptest.u, clip=(2, 13)), 2)
            static = model.static_curve(flows, y_start=float(process.static_output(flows[0])))
            ax.plot(flows, static["y"], color=colour, label=label)
        ax.set_xlabel("flow rate of NaOH, l/min")
        ax.set_ylabel("steady-state pH")
        ax.legend(fontsize=7)
        save(fig, "dynamics_ph")
    lin = hk.NARXModel(LinearRegression(), n_y=1, n_u=1, delay=1).fit(ptrain.y, ptrain.u)
    NUM["ph_linear_free_run"] = round(lin.free_run_rmse(ptest.y, ptest.u, clip=(2, 13)), 2)
    return {"train": train}


def chapter_control(shared_data: dict) -> None:
    record = shared_data["train"]
    X, y = hk.narx_regressors(record.y, record.u, n_y=2, n_u=2, delay=3)
    models = {
        "linear": LinearRegression(),
        "tree": hk.HingingHyperplaneTree(1, random_state=0),
        "shared": hk.HingingHyperplaneTree(
            1, equality_constraints=constraints.shared_coefficients(4, range(2)), random_state=0
        ),
    }
    setpoint = np.repeat([25.0, 34.0, 25.0, 16.0, 25.0, 34.0], [20, 100, 100, 100, 100, 100])
    heater = WaterHeater()
    u_start = brentq(lambda u: float(heater.static_output(u)) - setpoint[0], 0.0, 1.0)
    loops = {}
    for key, model in models.items():
        model.fit(X, y)
        heater.reset(u_start)
        controller = hk.PredictiveController(
            model, n_y=2, n_u=2, delay=3, horizon=9, control_horizon=2, move_penalty=20.0,
            error_filter=0.95,
        )
        out, u = hk.run_closed_loop(controller, heater, setpoint, u_start=u_start, preview=True)
        loops[key] = (out, u)
        NUM[f"mpc_{key}_sse"] = round(float(np.sum((setpoint - out) ** 2)), 0)
        NUM[f"mpc_{key}_ce"] = round(float(np.sum(np.diff(u) ** 2)), 2)
        NUM[f"mpc_{key}_over"] = round(float(out.max() - 34.0), 2)
        NUM[f"mpc_{key}_under"] = round(float(16.0 - out.min()), 2)
    with plotting.style():
        fig = plotting.plot_closed_loop(
            setpoint,
            {"controller with the linear model": loops["linear"],
             "controller with the hinge tree, shared dynamics": loops["shared"]},
            colors=[C[1], C[0]],
            y_label="outlet temperature, °C",
            u_label="heating signal",
        )
        save(fig, "control_closed_loop")


def chapter_use() -> None:
    X, y = make_friedman1(1200, noise=0.5, random_state=0)
    X = X[:, :5]
    tree = hk.HingingHyperplaneTree(2, random_state=0).fit(X[:800], y[:800])
    net = hk.AdditiveHingeRegressor(6, n_restarts=2, init="tree", random_state=0).fit(X[:800], y[:800])
    box = np.c_[np.zeros(5), np.ones(5)]
    problem = to_milp(net, box)
    best = optimize_output(net, box, maximize=True)
    limited = optimize_output(net, box, maximize=True, constraints=(np.ones((1, 5)), [2.5]))
    NUM["milp_vars"] = problem.n_variables
    NUM["milp_bin"] = problem.n_binaries
    NUM["milp_max"] = round(best["y"], 2)
    NUM["milp_limited"] = round(limited["y"], 2)
    monitor = hk.DriftMonitor(tree).fit(X[:800])
    same = monitor.check(X[800:])
    moved = X[800:].copy()
    moved[:, 0] = 0.5 * moved[:, 0] + 0.6
    shifted = monitor.check(moved)
    NUM["psi_same"] = round(same["psi"], 2)
    NUM["psi_moved"] = round(shifted["psi"], 2)
    NUM["outside_moved"] = round(100 * shifted["out_of_range_share"], 0)
    # recursive tracking of a process whose gain drifts
    stream_X = np.tile(X[:800], (3, 1))
    drift = np.linspace(1.0, 1.4, stream_X.shape[0])
    stream_y = drift * np.tile(y[:800], 3)
    fixed = hk.HingingHyperplaneTree(2, random_state=0).fit(X[:800], y[:800])
    follow = hk.HingingHyperplaneTree(2, random_state=0).fit(X[:800], y[:800])
    updater = hk.RecursiveUpdater(follow, forgetting=0.995, initial_covariance=10.0, X_reference=X[:800])
    err_fixed, err_follow = [], []
    for start in range(0, stream_X.shape[0], 50):
        xb, yb = stream_X[start : start + 50], stream_y[start : start + 50]
        err_fixed.append(hk.rmse(yb, fixed.predict(xb)))
        err_follow.append(hk.rmse(yb, follow.predict(xb)))  # predict first, then learn
        updater.partial_fit(xb, yb)
    NUM["rls_fixed_end"] = round(float(np.mean(err_fixed[-8:])), 2)
    NUM["rls_follow_end"] = round(float(np.mean(err_follow[-8:])), 2)
    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), layout="constrained")
        plotting.plot_drift(shifted, ax=axes[0])
        steps = 50 * np.arange(len(err_fixed))
        axes[1].plot(steps, err_fixed, color=C[1], label="model as fitted")
        axes[1].plot(steps, err_follow, color=C[0], label="model updated recursively")
        axes[1].set_xlabel("sample")
        axes[1].set_ylabel("RMSE of the next 50 predictions")
        axes[1].legend(fontsize=7)
        save(fig, "use_monitoring")


def chapter_size() -> None:
    X, y = make_sine_product(1500, noise=0.3, random_state=0)
    Xt, yt = make_sine_product(3000, random_state=1)
    tr, va = slice(0, 1000), slice(1000, 1500)
    tree = hk.HingingHyperplaneTree(max_depth=5, random_state=0).fit(X[tr], y[tr])
    path = hk.pruning_path(tree, X[va], y[va])
    best = hk.prune_tree(tree, X_val=X[va], y_val=y[va])
    small = hk.prune_tree(tree, X_val=X[va], y_val=y[va], one_se=True)
    for key, model in (("full", tree), ("best", best), ("onese", small)):
        NUM[f"prune_{key}_leaves"] = int(model.n_leaves_)
        NUM[f"prune_{key}_rmse"] = round(hk.rmse(yt, model.predict(Xt)), 3)
        ic = hk.information_criteria(model, X[tr], y[tr])
        NUM[f"prune_{key}_params"] = int(ic["n_parameters"])
        NUM[f"prune_{key}_bic"] = round(ic["bic"], 0)
    sizes = [2, 4, 6, 8, 10]
    cv = hk.select_size(
        lambda k: hk.AdditiveHingeRegressor(k, n_restarts=2, init="tree", random_state=0),
        X[tr], y[tr], sizes, cv=4,
    )
    NUM["size_best"] = int(cv["best"])
    NUM["size_onese"] = int(cv["best_one_se"])
    growth = {}
    for mode, depth in (("balanced", 3), ("greedy", 6)):
        t = hk.HingingHyperplaneTree(
            depth, growth=mode, max_leaves=8, random_state=0
        ).fit(X[tr], y[tr])
        growth[mode] = t
        NUM[f"grow_{mode}_leaves"] = int(t.n_leaves_)
        NUM[f"grow_{mode}_depth"] = int(t.depth_)
        NUM[f"grow_{mode}_rmse"] = round(hk.rmse(yt, t.predict(Xt)), 3)
    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), layout="constrained")
        plotting.plot_pruning_path(path, ax=axes[0], chosen=small.n_leaves_)
        axes[0].set_title("Pruning sequence of a deep tree", fontsize=9)
        axes[1].errorbar(sizes, cv["mean"], yerr=cv["std"] / 2, color=C[0], marker="o",
                         markersize=4, capsize=3)
        axes[1].set_xlabel("number of hinges")
        axes[1].set_ylabel("cross-validated RMSE")
        axes[1].set_title("Size of a sum of hinges", fontsize=9)
        save(fig, "size_selection")


def chapter_structure() -> None:
    X, y = make_friedman1(1500, noise=1.0, random_state=0)
    Xt, yt = make_friedman1(3000, noise=0.0, random_state=1)
    for key, model in (
        ("step", hk.AdaptiveHingeRegressor(31)),
        ("lasso", hk.AdaptiveHingeRegressor(31, pruning="lasso")),
        ("ehh", hk.EHHRegressor(random_state=0)),
    ):
        start = time.perf_counter()
        model.fit(X, y)
        NUM[f"struct_{key}_s"] = round(time.perf_counter() - start, 2)
        NUM[f"struct_{key}_rmse"] = round(hk.rmse(yt, model.predict(Xt)), 3)
    NUM["ehh_nodes"] = len(model.nodes_)
    NUM["ehh_inputs"] = ", ".join(str(int(j) + 1) for j in model.selected_features_)
    table = {row["inputs"]: row["n_nodes"] for row in model.anova_table()}
    NUM["ehh_x1x2"] = int(table.get("x1 * x2", 0))
    NUM["ehh_groups"] = len(table)

    X2, y2 = make_sine_product(2000, noise=0.1, random_state=0)
    X2t, y2t = make_sine_product(3000, random_state=1)
    ehh2 = hk.EHHRegressor(random_state=0).fit(X2, y2)
    NUM["ehh_sine_rmse"] = round(hk.rmse(y2t, ehh2.predict(X2t)), 3)
    for k in (4, 8, 12):
        parc = hk.PARCRegressor(k, random_state=0).fit(X2, y2)
        NUM[f"parc_{k}"] = round(hk.rmse(y2t, parc.predict(X2t)), 3)
    parc8 = hk.PARCRegressor(8, random_state=0).fit(X2, y2)
    label = parc8.apply(X2)
    grid = np.linspace(-3, 3, 220)
    G = np.column_stack([a.ravel() for a in np.meshgrid(grid, grid)])
    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained")
        axes[0].contourf(grid, grid, parc8.apply(G).reshape(220, 220), levels=np.arange(-0.5, 8.5),
                         cmap="Pastel2")
        axes[0].scatter(X2[::4, 0], X2[::4, 1], s=3, color=plotting.INK, linewidths=0, alpha=0.5)
        axes[0].set_title("PARC: 8 regions of a piecewise-linear separator", fontsize=9)
        im = axes[1].contourf(grid, grid, parc8.predict(G).reshape(220, 220), levels=14, cmap="RdBu_r")
        fig.colorbar(im, ax=axes[1], shrink=0.85)
        axes[1].set_title("The fitted surface, one plane per region", fontsize=9)
        for ax in axes:
            ax.set_xlabel("x1")
            ax.set_ylabel("x2")
        save(fig, "structure_parc")
    NUM["parc_regions_used"] = len(np.unique(label))

    rng = np.random.default_rng(0)
    X3 = rng.uniform(-2, 2, (800, 2))
    bend = np.abs(X3[:, 0] + 0.5 * X3[:, 1])
    Y3 = np.column_stack([bend + X3[:, 1], 2.0 - 1.5 * bend]) + 0.05 * rng.normal(size=(800, 2))
    shared = hk.MultiOutputHingeRegressor(1, random_state=0).fit(X3, Y3)
    w = shared.hinges_[0] / shared.hinges_[0, 0]
    NUM["multi_w2"] = round(float(w[1]), 2)
    err = np.sqrt(np.mean((shared.predict(X3) - Y3) ** 2, axis=0))
    NUM["multi_rmse_a"], NUM["multi_rmse_b"] = round(float(err[0]), 3), round(float(err[1]), 3)


def chapter_uncertainty() -> None:
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (4000, 1))
    y = np.abs(X[:, 0]) + np.where(X[:, 0] > 0, 0.4, 0.04) * rng.normal(size=4000)
    fit, cal, test = slice(0, 1500), slice(1500, 3000), slice(3000, 4000)
    tree = hk.HingingHyperplaneTree(max_depth=0, random_state=0).fit(X[fit], y[fit])
    left, right = X[test, 0] < 0, X[test, 0] > 0
    panels = {}
    for key, by_region in (("one", False), ("region", True)):
        ci = hk.ConformalIntervals(tree, alpha=0.1, by_region=by_region).fit(X[cal], y[cal])
        w = ci.widths(np.array([[-0.5], [0.5]]))
        centre, low, high = ci.predict(X[test])
        inside = (y[test] >= low) & (y[test] <= high)
        NUM[f"ci_{key}_w_left"], NUM[f"ci_{key}_w_right"] = round(float(w[0]), 2), round(float(w[1]), 2)
        NUM[f"ci_{key}_cov_left"] = round(100 * float(inside[left].mean()), 0)
        NUM[f"ci_{key}_cov_right"] = round(100 * float(inside[right].mean()), 0)
        NUM[f"ci_{key}_cov"] = round(100 * float(inside.mean()), 0)
        panels[key] = (centre, low, high)
    band = hk.local_confidence_band(tree, X[fit], y[fit], np.array([[-0.5], [0.5]]))
    NUM["band_left"], NUM["band_right"] = round(float(band[0]), 3), round(float(band[1]), 3)
    monitor = hk.PerformanceMonitor(tree).fit(X[cal], y[cal])
    changed = y[test] + 0.3 * (X[test, 0] < 0)
    report = monitor.check(X[test], changed)
    NUM["mon_ratio"] = round(report["ratio"], 2)
    NUM["mon_degraded"] = "no" if not report["degraded"] else "yes"
    NUM["mon_region_ratio"] = round(max(r["ratio"] for r in report["regions"]), 1)
    NUM["mon_flagged"] = len(report["flagged_regions"])
    monitor.update(X[cal][:300], y[cal][:300])
    monitor.update(X[test], changed)
    NUM["mon_alarm"] = int(monitor.alarm_at_ - 300)
    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), layout="constrained", sharey=True)
        for ax, key, title in zip(axes, ("one", "region"),
                                  ("One width for all data", "One width per linear region"), strict=True):
            centre, low, high = panels[key]
            plotting.plot_intervals(X[test, 0], centre, low, high, y[test], ax=ax)
            ax.set_title(title, fontsize=9)
        axes[1].get_legend().remove()
        axes[1].set_ylabel("")
        save(fig, "uncertainty_intervals")


def chapter_structured_dynamics() -> None:
    from hingekit.datasets import make_hammerstein

    train, test = make_hammerstein(800, random_state=0), make_hammerstein(800, random_state=1)
    ham = hk.HammersteinModel(4).fit(train.y, train.u)
    lin = hk.NARXModel(LinearRegression()).fit(train.y, train.u)
    NUM["ham_rmse"] = round(ham.free_run_rmse(test.y, test.u), 3)
    NUM["ham_linear"] = round(lin.free_run_rmse(test.y, test.u), 2)
    NUM["ham_pole"] = round(float(ham.a_[0]), 3)

    def wiener(seed):
        rng = np.random.default_rng(seed)
        u = np.repeat(rng.uniform(-2, 2, 160), 5)
        x = np.zeros(800)
        for k in range(799):
            x[k + 1] = 0.8 * x[k] + 0.2 * u[k]
        return u, np.tanh(1.5 * x) + 0.01 * rng.normal(size=800)

    (u, y), (u2, y2) = wiener(0), wiener(1)
    wie = hk.WienerModel(4).fit(y, u)
    NUM["wie_rmse"] = round(wie.free_run_rmse(y2, u2), 3)
    NUM["wie_linear"] = round(hk.NARXModel(LinearRegression()).fit(y, u).free_run_rmse(y2, u2), 3)
    NUM["wie_pole"] = round(float(wie.a_[0]), 3)

    heat, heat_t = make_water_heater(1000, random_state=0), make_water_heater(1000, random_state=1)
    hh = hk.HammersteinModel(4, n_y=2, n_u=2, delay=3, sample_time=2.0).fit(heat.y, heat.u)
    NUM["heater_ham_rmse"] = round(hh.free_run_rmse(heat_t.y, heat_t.u), 2)
    for key, est in (("tree", hk.HingingHyperplaneTree(1, random_state=0)),
                     ("sum", hk.AdditiveHingeRegressor(2, random_state=0))):
        model = hk.NARXModel(est, n_y=2, n_u=2, delay=3).fit(heat.y, heat.u)
        NUM[f"sim_{key}_before"] = round(model.free_run_rmse(heat_t.y, heat_t.u, clip=(0, 60)), 2)
        hk.fit_simulation(model, heat.y, heat.u)
        NUM[f"sim_{key}_after"] = round(model.free_run_rmse(heat_t.y, heat_t.u, clip=(0, 60)), 2)
    heater = WaterHeater()
    ug = np.linspace(0.02, 0.98, 80)
    fine = np.linspace(-2, 2, 200)
    xg = np.linspace(-1.6, 1.6, 200)
    with plotting.style():
        fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), layout="constrained")
        plotting.plot_static_curve(fine, {"system": fine**2, "Hammerstein model": ham.static_curve(fine)},
                                   ax=axes[0], x_label="u", y_label="steady-state y")
        axes[0].set_title("Quadratic input curve", fontsize=9)
        plotting.plot_static_curve(xg, {"system": np.tanh(1.5 * xg), "Wiener model": wie.static_curve(xg)},
                                   ax=axes[1], x_label="u", y_label="")
        axes[1].set_title("Saturating output curve", fontsize=9)
        plotting.plot_static_curve(ug, {"process": heater.static_output(ug),
                                        "Hammerstein model": hh.static_curve(ug)},
                                   ax=axes[2], x_label="heating signal", y_label="temperature, °C")
        axes[2].set_title("Water heater", fontsize=9)
        for ax in axes:
            ax.legend(fontsize=6.5)
        save(fig, "dynamics_structured")


def chapter_fuzzy_and_files() -> None:
    import json
    import tempfile

    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (800, 2))
    y = np.sin(X[:, 0]) * X[:, 1] + 0.05 * rng.normal(size=800)
    tree = hk.HingingHyperplaneTree(1, random_state=0).fit(X, y)
    view = hk.FuzzyHingeModel.from_tree(tree, X).fit_sharpness(X, y)
    with plotting.style():
        fig = plotting.plot_memberships(view, X, feature_names=["x1", "x2"])
        fig = getattr(fig, "figure", fig)
        save(fig, "fuzzy_memberships")
    with tempfile.TemporaryDirectory() as folder:
        path = hk.save_model(tree, pathlib.Path(folder) / "tree.json")
        NUM["json_kb"] = round(path.stat().st_size / 1024, 1)
        NUM["json_keys"] = ", ".join(json.loads(path.read_text())) 
        try:
            import onnxruntime as ort

            hk.mlops.to_onnx(tree, pathlib.Path(folder) / "tree.onnx")
            session = ort.InferenceSession(str(pathlib.Path(folder) / "tree.onnx"))
            out = session.run(None, {session.get_inputs()[0].name: X.astype(np.float32)})[0].ravel()
            NUM["onnx_diff"] = f"{float(np.abs(out - tree.predict(X)).max()):.1e}"
        except ImportError:
            NUM["onnx_diff"] = "n/a"


if __name__ == "__main__":
    np.seterr(all="ignore")
    chapter_one_hinge()
    chapter_models()
    chapter_constraints()
    chapter_classification()
    chapter_reading()
    data = chapter_dynamics()
    chapter_control(data)
    chapter_use()
    chapter_size()
    chapter_structure()
    chapter_uncertainty()
    chapter_structured_dynamics()
    chapter_fuzzy_and_files()
    (OUT / "numbers.json").write_text(json.dumps(NUM, indent=1), encoding="utf-8")
    print(json.dumps(NUM, indent=1))
