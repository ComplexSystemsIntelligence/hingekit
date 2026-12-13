"""Optional plotting helpers; they need matplotlib (``pip install hingekit[plot]``).

All helpers draw with the same small palette.  ``style()`` applies the matching axes and
grid settings to anything else that is drawn inside it::

    from hingekit import plotting

    with plotting.style():
        ax = plotting.plot_regions_2d(tree, [-1, -1], [1, 1])
        ax.figure.savefig("regions.png", dpi=150)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import expit

from .additive import AdditiveHingeRegressor
from .fuzzy import FuzzyHingeModel
from .hinge import HingingHyperplaneTree
from .ols import OLSResult

__all__ = [
    "COLORS",
    "INK",
    "MUTED",
    "REFERENCE",
    "plot_additive_units_1d",
    "plot_closed_loop",
    "plot_decision_regions_2d",
    "plot_drift",
    "plot_error_reduction",
    "plot_gate_map",
    "plot_hinge_tree_1d",
    "plot_intervals",
    "plot_memberships",
    "plot_pruning_path",
    "plot_regions_2d",
    "plot_simulation",
    "plot_static_curve",
    "plot_tree_1d",
    "style",
]

#: Series colours in the order in which they are assigned.
COLORS: tuple[str, ...] = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
#: Colour of text and of measured or true curves.
INK = "#191919"
#: Colour of axis labels.
MUTED = "#666666"
#: Colour of data points, setpoints and reference models.
REFERENCE = "#9a9a9a"
_TINTS = ("#d6e8fc", "#fde3d5", "#cdf0e8", "#fcefcb", "#fbe3ec", "#cfe8d3", "#eeeeee", "#e2e2e2")
_DOTTED = (0, (2, 2))


def _pyplot() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Plotting needs matplotlib. Install it with: pip install hingekit[plot]"
        ) from exc
    return plt


def _color(index: int) -> str:
    """Colour of series ``index``; series beyond the palette are drawn in grey."""
    return COLORS[index] if index < len(COLORS) else REFERENCE


def _y_grid(ax: Any) -> None:
    ax.grid(axis="y")
    ax.set_axisbelow(True)


def style() -> Any:
    """Context manager with the chart settings used in the documentation.

    Light horizontal grid, no top and right spines, grey axis text, lines two points
    wide.  Fonts are left as they are.

    Returns
    -------
    A ``matplotlib.rc_context`` object, for use in a ``with`` statement.
    """
    _pyplot()
    import matplotlib

    return matplotlib.rc_context(
        {
            "font.size": 9,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": "#bdbdbd",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "grid.color": "#e6e6e6",
            "grid.linewidth": 0.7,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "lines.linewidth": 2.0,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def plot_hinge_tree_1d(
    tree: HingingHyperplaneTree, X: ArrayLike, y: ArrayLike, ax: Any = None
) -> Any:
    """Data, model output and hinge positions of a tree with a single input."""
    plt = _pyplot()
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != 1:
        raise ValueError("plot_hinge_tree_1d needs data with exactly one input.")
    if ax is None:
        _, ax = plt.subplots(figsize=(6.6, 3.5), layout="constrained")
    grid = np.linspace(X.min(), X.max(), 600)[:, None]
    ax.scatter(X[:, 0], np.asarray(y), s=11, color=REFERENCE, alpha=0.6, linewidths=0, label="data")
    ax.plot(grid[:, 0], tree.predict(grid), color=COLORS[0], label="tree")
    for node in tree.nodes_:
        slope_gap = node.hinge.theta[0, 0] - node.hinge.theta[1, 0]
        if node.hinge.is_linear or abs(slope_gap) < 1e-12:
            continue
        position = (node.hinge.theta[1, 1] - node.hinge.theta[0, 1]) / slope_gap
        if grid[0, 0] <= position <= grid[-1, 0]:
            ax.axvline(position, color=INK, linestyle=_DOTTED, linewidth=0.8)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    _y_grid(ax)
    ax.legend()
    return ax


def plot_tree_1d(
    tree: HingingHyperplaneTree,
    X: ArrayLike,
    y: ArrayLike,
    *,
    y_true: ArrayLike | None = None,
    feature_name: str = "x",
) -> Any:
    """A tree with one input, drawn as a tree: one small panel per node.

    Every panel shows the samples that reach the node and the hinge fitted to them.
    The two sides of the hinge are tinted.  In an internal node the left side is
    passed on to the child drawn below on the left and the right side to the child on
    the right; in a leaf the two sides are the two local models.  Panels of leaves
    have a heavier frame.  The layout follows Figure 2.4 of Kenesei's thesis (2014).

    Parameters
    ----------
    tree : fitted HingingHyperplaneTree with one input
    X : array-like of shape (n_samples, 1)
    y : array-like of shape (n_samples,)
    y_true : array-like of shape (n_samples,), optional
        Noise-free values, drawn as a dashed line.
    feature_name : str, default "x"
        Label of the horizontal axes.

    Returns
    -------
    The matplotlib figure.
    """
    plt = _pyplot()
    from matplotlib.lines import Line2D

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or X.shape[1] != 1:
        raise ValueError("plot_tree_1d needs data with exactly one input.")
    truth = None if y_true is None else np.asarray(y_true, dtype=float)

    # Samples of every node, and the children ordered as they lie along the input.
    members: dict[int, np.ndarray] = {}
    children: dict[int, list[Any]] = {}

    def route(node: Any, index: np.ndarray) -> None:
        members[node.node_id] = index
        if node.is_leaf:
            return
        first = node.hinge.first_plane_active(X[index])
        parts = [(node.left, index[first]), (node.right, index[~first])]
        parts.sort(key=lambda part: X[part[1], 0].mean() if len(part[1]) else np.inf)
        children[node.node_id] = [child for child, _ in parts]
        for child, subset in parts:
            route(child, subset)

    route(tree.tree_, np.arange(len(X)))

    # Columns: leaves from left to right; a parent sits above the middle of its children.
    column: dict[int, float] = {}
    counter = iter(range(len(X) + 1))

    def place(node: Any) -> float:
        if node.is_leaf:
            column[node.node_id] = float(next(counter))
        else:
            column[node.node_id] = float(
                np.mean([place(child) for child in children[node.node_id]])
            )
        return column[node.node_id]

    place(tree.tree_)
    n_columns = max(1, tree.n_leaves_)
    n_rows = tree.depth_ + 1
    fig_w = max(6.0, (2.9 if n_columns <= 4 else 2.0) * n_columns)
    # A strip at the bottom is kept free for the legend, whatever the shape of the tree.
    n_entries = 4 if truth is None else 5
    legend_columns = n_entries if fig_w >= 8.0 else 3
    legend_h = 0.28 * -(-n_entries // legend_columns) + 0.2
    fig_h = 2.5 * n_rows + legend_h
    fig = plt.figure(figsize=(fig_w, fig_h))
    base = legend_h / fig_h
    cell_w, cell_h = 1.0 / n_columns, (1.0 - base) / n_rows
    pad_x, pad_top, pad_bottom = 0.20 * cell_w, 0.20 * cell_h, 0.22 * cell_h
    anchors: dict[int, tuple[float, float, float]] = {}
    for node in tree.nodes_:
        index = members[node.node_id]
        left = column[node.node_id] * cell_w + pad_x
        bottom = 1.0 - (node.depth + 1) * cell_h + pad_bottom
        width, height = cell_w - 1.6 * pad_x, cell_h - pad_top - pad_bottom
        ax = fig.add_axes((left, bottom, width, height))
        anchors[node.node_id] = (left + width / 2.0, bottom + height, bottom)
        if len(index) == 0:
            ax.set_axis_off()
            continue
        x = X[index, 0]
        grid = np.linspace(x.min(), x.max(), 200)[:, None]
        first = node.hinge.first_plane_active(grid)
        if first.any() and (~first).any() and not node.hinge.is_linear:
            sides = sorted((first, ~first), key=lambda side: grid[side, 0].mean())
            for side, tint in zip(sides, _TINTS[:2], strict=True):  # left side first
                ax.axvspan(grid[side, 0].min(), grid[side, 0].max(), color=tint, linewidth=0)
        ax.scatter(x, y[index], s=6, color=REFERENCE, alpha=0.6, linewidths=0)
        if truth is not None:
            order = np.argsort(x)
            ax.plot(x[order], truth[index][order], color=INK, linewidth=1.0, linestyle="--")
        ax.plot(grid[:, 0], node.hinge(grid), color=COLORS[0], linewidth=1.8)
        ax.set_title(
            f"node {node.node_id}: {len(index)} samples, RMSE {node.rmse:.3g}",
            fontsize=7.5,
            loc="left",
            pad=3,
        )
        ax.tick_params(labelsize=7)
        ax.margins(x=0)
        if node.is_leaf:
            ax.set_xlabel(feature_name, fontsize=7.5, labelpad=1)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(1.3)
                spine.set_edgecolor(MUTED)
    for parent, kids in children.items():
        x0, _, y0 = anchors[parent]
        for child in kids:
            x1, y1, _ = anchors[child.node_id]
            fig.add_artist(
                Line2D(
                    [x0, x1],
                    [y0 - 0.11 * cell_h, y1 + 0.085 * cell_h],
                    transform=fig.transFigure,
                    color=REFERENCE,
                    linewidth=1.0,
                    linestyle=_DOTTED,
                )
            )
    from matplotlib.patches import Patch

    handles = [
        Line2D([], [], color=COLORS[0], linewidth=1.8, label="hinge of the node"),
        Patch(color=_TINTS[0], label="left side of the hinge"),
        Patch(color=_TINTS[1], label="right side of the hinge"),
        Line2D(
            [],
            [],
            color=REFERENCE,
            marker="o",
            markersize=3,
            linestyle="",
            label="samples of the node",
        ),
    ]
    if truth is not None:
        handles.append(
            Line2D([], [], color=INK, linewidth=1.0, linestyle="--", label="true function")
        )
    fig.legend(handles=handles, loc="lower center", ncols=legend_columns, fontsize=7.5)
    return fig


def plot_regions_2d(
    model: Any,
    lower: ArrayLike,
    upper: ArrayLike,
    *,
    X: ArrayLike | None = None,
    feature_names: Sequence[str] | None = None,
    annotate: bool = True,
    n_grid: int = 301,
    ax: Any = None,
) -> Any:
    """Map of the regions in which a model with two inputs is linear.

    Parameters
    ----------
    model : fitted estimator with a ``local_models`` method
        A ``HingingHyperplaneTree`` or an ``AdditiveHingeRegressor`` with two inputs.
    lower, upper : array-like of shape (2,)
        Corners of the rectangle to draw.
    X : array-like of shape (n_samples, 2), optional
        Data to show as dots.
    feature_names : sequence of two str, optional
        Axis labels and names in the equations; ``x1`` and ``x2`` by default.
    annotate : bool, default True
        Write the local model into each region when there are at most eight regions.
    n_grid : int, default 301
        Points per axis at which the model is evaluated.
    ax : matplotlib axes, optional

    Returns
    -------
    The matplotlib axes.
    """
    plt = _pyplot()
    from matplotlib.colors import ListedColormap

    lower = np.asarray(lower, dtype=float).ravel()
    upper = np.asarray(upper, dtype=float).ravel()
    if lower.shape != (2,) or upper.shape != (2,) or getattr(model, "n_features_in_", 2) != 2:
        raise ValueError("plot_regions_2d needs a model with exactly two inputs.")
    names = list(feature_names) if feature_names is not None else ["x1", "x2"]
    g1, g2 = np.meshgrid(
        np.linspace(lower[0], upper[0], n_grid), np.linspace(lower[1], upper[1], n_grid)
    )
    points = np.c_[g1.ravel(), g2.ravel()]
    coef, intercept = model.local_models(points)
    unique, index = np.unique(np.round(np.c_[coef, intercept], 8), axis=0, return_inverse=True)
    index = np.asarray(index).ravel()
    regions = index.reshape(g1.shape)
    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 4.6), layout="constrained")
    ax.imshow(
        regions,
        origin="lower",
        extent=(lower[0], upper[0], lower[1], upper[1]),
        cmap=ListedColormap([_TINTS[k % len(_TINTS)] for k in range(len(unique))]),
        interpolation="nearest",
        aspect="auto",
    )
    for k in range(len(unique)):
        ax.contour(g1, g2, (regions == k).astype(float), levels=[0.5], colors=INK, linewidths=1.1)
    if X is not None:
        X = np.asarray(X, dtype=float)
        ax.scatter(X[:, 0], X[:, 1], s=4, color=MUTED, alpha=0.35, linewidths=0)
    if annotate and len(unique) <= 8:
        centre = (lower + upper) / 2.0
        reach = 0.28 * (upper - lower)
        for k, row in enumerate(unique):
            cx, cy = points[index == k].mean(axis=0)
            cx = float(np.clip(cx, centre[0] - reach[0], centre[0] + reach[0]))
            ax.text(
                cx,
                cy,
                f"y = {row[0]:+.2f} {names[0]} {row[1]:+.2f} {names[1]} {row[2]:+.2f}",
                ha="center",
                va="center",
                fontsize=7,
                bbox={
                    "boxstyle": "round,pad=0.25",
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.9,
                },
            )
    ax.set_xlim(lower[0], upper[0])
    ax.set_ylim(lower[1], upper[1])
    ax.set_xlabel(names[0])
    ax.set_ylabel(names[1])
    return ax


def plot_additive_units_1d(
    model: AdditiveHingeRegressor, X: ArrayLike, y: ArrayLike | None = None
) -> Any:
    """An additive hinge model with one input, and the parts it is the sum of.

    The upper panel shows the model (and the data, if ``y`` is given), the lower panel
    the linear part and the contribution of every hinge unit.

    Returns
    -------
    The matplotlib figure.
    """
    plt = _pyplot()
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != 1 or model.n_features_in_ != 1:
        raise ValueError("plot_additive_units_1d needs a model with exactly one input.")
    grid = np.linspace(X.min(), X.max(), 500)[:, None]
    weights, biases = model.hinges_[:, 0], model.hinges_[:, 1]
    units = np.maximum(0.0, model.signs_ * (grid * weights + biases)) * model.signs_
    linear = grid[:, 0] * model.linear_[0] + model.linear_[1]
    kinks = -biases / np.where(np.abs(weights) < 1e-12, np.nan, weights)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.8, 5.8), layout="constrained", sharex=True)
    if y is not None:
        top.scatter(
            X[:, 0], np.asarray(y), s=11, color=REFERENCE, alpha=0.6, linewidths=0, label="data"
        )
    top.plot(grid[:, 0], model.predict(grid), color=COLORS[0], label="model")
    top.set_ylabel("y")
    top.set_title("The fitted model")
    top.legend(loc="best")
    bottom.plot(grid[:, 0], linear, color=INK, linewidth=1.4, label="linear part")
    order = np.argsort(np.nan_to_num(kinks, nan=np.inf))
    for rank, k in enumerate(order):
        label = f"unit {rank + 1}"
        if np.isfinite(kinks[k]):
            label += f", kink at {kinks[k]:.2f}"
        bottom.plot(grid[:, 0], units[:, k], color=_color(rank + 1), label=label)
    for kink in kinks:
        if np.isfinite(kink) and grid[0, 0] < kink < grid[-1, 0]:
            top.axvline(kink, color=INK, linestyle=_DOTTED, linewidth=0.6)
            bottom.axvline(kink, color=INK, linestyle=_DOTTED, linewidth=0.6)
    bottom.set_xlabel("x")
    bottom.set_ylabel("contribution to y")
    bottom.set_title("Its parts")
    bottom.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=2)
    _y_grid(top)
    _y_grid(bottom)
    return fig


def plot_simulation(
    measured: ArrayLike,
    simulations: Mapping[str, ArrayLike],
    u: ArrayLike | None = None,
    *,
    window: slice | None = None,
    colors: Sequence[str] | None = None,
    y_label: str = "output",
    u_label: str = "input",
) -> Any:
    """Measured output and the output of one or more models over time.

    Parameters
    ----------
    measured : array-like of shape (n_samples,)
    simulations : mapping from a label to an array of shape (n_samples,)
        For example the results of ``free_run`` for several models.
    u : array-like of shape (n_samples,), optional
        Input signal, drawn in a second panel.
    window : slice, optional
        Part of the record to draw.
    colors : sequence of str, optional
        One colour per simulation; the palette ``COLORS`` in order by default.
    y_label, u_label : str
        Axis labels.

    Returns
    -------
    The matplotlib figure.
    """
    plt = _pyplot()
    measured = np.asarray(measured, dtype=float)
    window = window or slice(None)
    k = np.arange(len(measured))[window]
    if u is None:
        fig, top = plt.subplots(figsize=(9.2, 3.8), layout="constrained")
        bottom = None
    else:
        fig, (top, bottom) = plt.subplots(
            2,
            1,
            figsize=(9.2, 5.0),
            layout="constrained",
            sharex=True,
            gridspec_kw={"height_ratios": [3, 1]},
        )
    top.plot(k, measured[window], color=INK, linewidth=1.3, label="measured")
    palette = list(colors) if colors is not None else [_color(i) for i in range(len(simulations))]
    if len(palette) != len(simulations):
        raise ValueError("colors needs one entry per simulation.")
    for color, (label, values) in zip(palette, simulations.items(), strict=True):
        top.plot(
            k, np.asarray(values, dtype=float)[window], color=color, linewidth=1.7, label=label
        )
    top.set_ylabel(y_label)
    _y_grid(top)
    top.legend(loc="upper center", bbox_to_anchor=(0.5, -0.03 if u is not None else -0.16), ncols=2)
    last = top
    if bottom is not None:
        bottom.step(k, np.asarray(u, dtype=float)[window], where="post", color=MUTED, linewidth=1.2)
        bottom.set_ylabel(u_label)
        _y_grid(bottom)
        last = bottom
    last.set_xlabel("sample")
    return fig


def plot_closed_loop(
    setpoint: ArrayLike,
    runs: Mapping[str, tuple[ArrayLike, ArrayLike]],
    *,
    colors: Sequence[str] | None = None,
    y_label: str = "output",
    u_label: str = "input",
) -> Any:
    """Setpoint, controlled output and input of one or more closed-loop runs.

    Parameters
    ----------
    setpoint : array-like of shape (n_steps,)
    runs : mapping from a label to ``(output, input)``
        For example the results of ``run_closed_loop`` for several controllers.
    colors : sequence of str, optional
        One colour per run; the palette ``COLORS`` in order by default.
    y_label, u_label : str
        Axis labels.

    Returns
    -------
    The matplotlib figure.
    """
    plt = _pyplot()
    setpoint = np.asarray(setpoint, dtype=float)
    steps = np.arange(len(setpoint))
    fig, (top, bottom) = plt.subplots(
        2,
        1,
        figsize=(9.2, 5.2),
        layout="constrained",
        sharex=True,
        gridspec_kw={"height_ratios": [2.4, 1]},
    )
    top.step(steps, setpoint, where="post", color=REFERENCE, linewidth=1.2, label="setpoint")
    palette = list(colors) if colors is not None else [_color(i) for i in range(len(runs))]
    if len(palette) != len(runs):
        raise ValueError("colors needs one entry per run.")
    for color, (label, (output, signal)) in zip(palette, runs.items(), strict=True):
        top.plot(steps, np.asarray(output, dtype=float), color=color, linewidth=1.7, label=label)
        bottom.step(
            steps, np.asarray(signal, dtype=float), where="post", color=color, linewidth=1.4
        )
    top.set_ylabel(y_label)
    top.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncols=3)
    bottom.set_ylabel(u_label)
    bottom.set_xlabel("sample")
    _y_grid(top)
    _y_grid(bottom)
    return fig


def plot_memberships(
    model: FuzzyHingeModel,
    X: ArrayLike,
    *,
    gates: Sequence[int] | None = None,
    feature_names: list[str] | None = None,
    min_relevance: float = 0.05,
    n_grid: int = 400,
) -> Any:
    """The univariate fuzzy sets of the gates of a hinge model, one panel per input.

    Every gate has its own colour in all panels (gates beyond the sixth are grey).  A
    set is drawn only for the inputs that matter to its gate (``relevance`` at least
    ``min_relevance``), over the range of the input in ``X``.

    Returns the matplotlib figure.
    """
    plt = _pyplot()
    X = np.asarray(X, dtype=float)
    n_inputs = model.n_features
    names = feature_names or [f"x{i + 1}" for i in range(n_inputs)]
    chosen = list(range(model.gates.shape[0])) if gates is None else list(gates)
    fig, axes = plt.subplots(
        1, n_inputs, figsize=(max(4.0, 2.6 * n_inputs), 3.2), squeeze=False, layout="constrained"
    )
    for g in chosen:
        for s in model.univariate_sets(g):
            if s["relevance"] < min_relevance:
                continue
            i = s["feature"]
            grid = np.linspace(X[:, i].min(), X[:, i].max(), n_grid)
            axes[0, i].plot(
                grid,
                expit(s["slope"] * (grid - s["center"])),
                color=_color(g),
                linewidth=1.7,
                label=f"gate {g + 1}",
            )
    for i, ax in enumerate(axes[0]):
        ax.set_xlabel(names[i])
        ax.set_ylim(-0.03, 1.03)
        _y_grid(ax)
        if i > 0:
            ax.tick_params(labelleft=False)
    axes[0, 0].set_ylabel("membership")
    handles: dict[str, Any] = {}
    for ax in axes[0]:
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
            handles.setdefault(label, handle)
    if handles:
        fig.legend(
            handles.values(), handles.keys(), loc="outside upper center", ncols=min(6, len(handles))
        )
    return fig


def plot_gate_map(
    coords: ArrayLike,
    labels: list[str] | None = None,
    ax: Any = None,
    *,
    share: float | None = None,
) -> Any:
    """Scatter plot of the map returned by ``FuzzyHingeModel.gate_map``.

    Gates that fall on the same spot are drawn as rings around one another and their
    labels are stacked.  ``share``, the second value of
    ``gate_map``, is written under the map: it says how much of
    the structure two axes keep, and so how far the map can be trusted.
    """
    plt = _pyplot()
    coords = np.asarray(coords, dtype=float)
    if ax is None:
        _, ax = plt.subplots(figsize=(4.6, 4.0), layout="constrained")
    span = float(np.ptp(coords[:, :2], axis=0).max()) or 1.0
    for j, (x, y) in enumerate(coords[:, :2]):
        near = sum(bool(np.hypot(*(coords[i, :2] - coords[j, :2])) < 0.08 * span) for i in range(j))
        ax.scatter(
            x,
            y,
            s=150 if near == 0 else 70,
            color=_color(j),
            edgecolors="white",
            linewidths=1.0,
            zorder=3 + near,
        )
        ax.annotate(
            labels[j] if labels else str(j + 1),
            (x, y),
            textcoords="offset points",
            xytext=(10, 8 - 15 * near),
            va="center",
            fontsize=8,
        )
    ax.set_xlabel(
        "map coordinate 1"
        if share is None
        else f"map coordinate 1\n(the two axes keep {100.0 * share:.0f} % of the structure)"
    )
    ax.set_ylabel("map coordinate 2")
    ax.margins(0.22)
    ax.grid(True)
    ax.set_axisbelow(True)
    return ax


def plot_error_reduction(result: OLSResult, ax: Any = None) -> Any:
    """Bar chart of error reduction ratios on a logarithmic axis, most important first.

    The bars have the colours that ``plot_memberships`` and ``plot_gate_map`` give
    to the same gates.
    """
    plt = _pyplot()
    if ax is None:
        _, ax = plt.subplots(figsize=(5.0, 3.2), layout="constrained")
    positions = np.arange(len(result.order))
    ax.bar(
        positions,
        np.maximum(result.err, 1e-16),
        color=[_color(int(j)) for j in result.order],
        width=0.62,
    )
    ax.set_yscale("log")
    ax.set_xticks(positions, [str(j + 1) for j in result.order])
    ax.set_xlabel("hinge (in order of importance)")
    ax.set_ylabel("error reduction ratio")
    _y_grid(ax)
    return ax


def plot_decision_regions_2d(
    model: Any,
    X: ArrayLike,
    y: ArrayLike,
    *,
    feature_names: Sequence[str] | None = None,
    n_grid: int = 301,
    ax: Any = None,
) -> Any:
    """Predicted classes of a classifier with two inputs, with the data on top.

    For an :class:`~hingekit.AdditiveHingeClassifier` the hyperplanes of the hinges
    are drawn as dashed lines: between them the model is a logistic regression.
    """
    plt = _pyplot()
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if ax is None:
        _, ax = plt.subplots(figsize=(4.8, 4.2), layout="constrained")
    low, high = X.min(axis=0), X.max(axis=0)
    pad = 0.05 * (high - low)
    g1 = np.linspace(low[0] - pad[0], high[0] + pad[0], n_grid)
    g2 = np.linspace(low[1] - pad[1], high[1] + pad[1], n_grid)
    G1, G2 = np.meshgrid(g1, g2)
    grid = np.column_stack([G1.ravel(), G2.ravel()])
    classes = list(model.classes_)
    Z = np.searchsorted(classes, model.predict(grid)).reshape(G1.shape)
    from matplotlib.colors import ListedColormap

    ax.pcolormesh(
        G1,
        G2,
        Z,
        cmap=ListedColormap(_TINTS[: len(classes)]),
        vmin=-0.5,
        vmax=len(classes) - 0.5,
        shading="nearest",
        rasterized=True,
    )
    for k, label in enumerate(classes):
        pts = X[y == label]
        ax.scatter(pts[:, 0], pts[:, 1], s=9, color=_color(k), label=str(label), linewidths=0)
    if hasattr(model, "hinges_"):
        for w in np.asarray(model.hinges_):
            if abs(w[1]) > 1e-12:
                ax.plot(g1, -(w[0] * g1 + w[2]) / w[1], color=INK, linewidth=0.8, linestyle=_DOTTED)
            elif abs(w[0]) > 1e-12:
                ax.axvline(-w[2] / w[0], color=INK, linewidth=0.8, linestyle=_DOTTED)
    ax.set_xlim(g1[0], g1[-1])
    ax.set_ylim(g2[0], g2[-1])
    names = feature_names or ("x1", "x2")
    ax.set_xlabel(names[0])
    ax.set_ylabel(names[1])
    ax.legend(loc="best", frameon=True)
    return ax


def plot_drift(report: Mapping[str, Any], ax: Any = None) -> Any:
    """Share of the samples per region: reference data against new data.

    ``report`` is the result of :meth:`hingekit.mlops.DriftMonitor.check`.  Regions
    are ordered by their share in the reference data; the last bar collects the new
    samples that fall in regions the reference data never visited.
    """
    plt = _pyplot()
    if ax is None:
        _, ax = plt.subplots(figsize=(5.6, 3.2), layout="constrained")
    ref = np.asarray(report["reference_share"], dtype=float)
    new = np.asarray(report["new_share"], dtype=float)
    order = np.argsort(-ref[:-1])
    ref = np.append(ref[:-1][order], ref[-1])
    new = np.append(new[:-1][order], new[-1])
    positions = np.arange(ref.size)
    ax.bar(positions - 0.2, ref, width=0.4, color=REFERENCE, label="reference")
    ax.bar(positions + 0.2, new, width=0.4, color=COLORS[0], label="new data")
    ax.set_xticks(positions, [*(str(i + 1) for i in range(ref.size - 1)), "unseen"])
    ax.set_xlabel("region (by share in the reference data)")
    ax.set_ylabel("share of samples")
    ax.legend(loc="upper right")
    _y_grid(ax)
    return ax


def plot_pruning_path(
    path: Sequence[Mapping[str, Any]], ax: Any = None, chosen: int | None = None
) -> Any:
    """Validation error along the pruning sequence of a tree.

    ``path`` is the result of :func:`hingekit.selection.pruning_path` computed with
    validation data; ``chosen`` marks a number of leaves, for example the one
    :func:`hingekit.selection.prune_tree` selected.
    """
    plt = _pyplot()
    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 3.0), layout="constrained")
    leaves = [row["n_leaves"] for row in path]
    ax.plot(leaves, [row["rmse"] for row in path], marker="o", markersize=4, color=COLORS[0])
    if chosen is not None:
        ax.axvline(chosen, color=COLORS[1], linewidth=1.0, linestyle=(0, (4, 2)))
    ax.set_xlabel("number of leaves")
    ax.set_ylabel("validation RMSE")
    _y_grid(ax)
    return ax


def plot_intervals(
    x: ArrayLike,
    prediction: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
    y: ArrayLike | None = None,
    ax: Any = None,
    x_label: str = "x",
    y_label: str = "y",
) -> Any:
    """A prediction with its interval along one coordinate, optionally with data."""
    plt = _pyplot()
    if ax is None:
        _, ax = plt.subplots(figsize=(5.6, 3.0), layout="constrained")
    order = np.argsort(np.asarray(x, dtype=float))
    xs = np.asarray(x, dtype=float)[order]
    ax.fill_between(
        xs,
        np.asarray(lower)[order],
        np.asarray(upper)[order],
        color=COLORS[0],
        alpha=0.2,
        linewidth=0,
        label="prediction interval",
    )
    if y is not None:
        ax.scatter(xs, np.asarray(y)[order], s=6, color=REFERENCE, linewidths=0, label="data")
    ax.plot(xs, np.asarray(prediction)[order], color=COLORS[0], label="prediction")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.legend(loc="best")
    return ax


def plot_static_curve(
    grid: ArrayLike,
    curves: Mapping[str, ArrayLike],
    ax: Any = None,
    x_label: str = "input",
    y_label: str = "steady-state output",
) -> Any:
    """Steady-state curves of several models over one input grid; the first is the reference."""
    plt = _pyplot()
    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 3.0), layout="constrained")
    for i, (label, values) in enumerate(curves.items()):
        if i == 0:
            ax.plot(grid, values, color=INK, linewidth=0.9, linestyle=(0, (4, 2)), label=label)
        else:
            ax.plot(grid, values, color=COLORS[(i - 1) % len(COLORS)], label=label)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.legend(loc="best")
    return ax
