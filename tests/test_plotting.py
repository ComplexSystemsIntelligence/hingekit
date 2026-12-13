"""The optional plotting helpers: they draw without error and reject what they cannot draw."""

from __future__ import annotations

import numpy as np
import pytest

from hingekit import AdditiveHingeRegressor, FuzzyHingeModel, HingingHyperplaneTree, rank_hinges
from hingekit.datasets import make_hinge

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
plt = pytest.importorskip("matplotlib.pyplot")
plotting = pytest.importorskip("hingekit.plotting")


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _surface(n: int = 300) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(n, 2))
    return X, np.maximum(X[:, 0] + X[:, 1], 0.5 - X[:, 0] + 0.5 * X[:, 1])


def test_style_applies_and_restores_settings():
    before = matplotlib.rcParams["axes.spines.top"]
    with plotting.style():
        assert matplotlib.rcParams["axes.spines.top"] is False
        assert matplotlib.rcParams["lines.linewidth"] == 2.0
    assert matplotlib.rcParams["axes.spines.top"] == before


def test_palette_has_distinct_colours_and_grey_beyond_it():
    assert len(set(plotting.COLORS)) == len(plotting.COLORS) == 6
    assert plotting._color(0) == plotting.COLORS[0]
    assert plotting._color(len(plotting.COLORS)) == plotting.REFERENCE


def test_regions_of_a_tree_and_of_an_additive_model():
    X, y = _surface()
    tree = HingingHyperplaneTree(max_depth=1, random_state=0).fit(X, y)
    ax = plotting.plot_regions_2d(tree, [-1, -1], [1, 1], X=X, feature_names=["a", "b"], n_grid=61)
    assert ax.get_xlabel() == "a" and ax.get_ylabel() == "b"
    assert ax.get_xlim() == (-1.0, 1.0)
    n_regions = len(np.unique(np.round(np.c_[tree.local_models(X)], 8), axis=0))
    assert len(ax.texts) == n_regions  # one equation per region
    assert all(text.get_text().startswith("y = ") for text in ax.texts)

    net = AdditiveHingeRegressor(n_hinges=2, n_restarts=1, random_state=0).fit(X, y)
    _, own_ax = plt.subplots()
    assert (
        plotting.plot_regions_2d(net, [-1, -1], [1, 1], annotate=False, n_grid=41, ax=own_ax)
        is own_ax
    )
    assert len(own_ax.texts) == 0


def _wave(n: int = 300) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.uniform(0.0, 1.0, size=(n, 1))
    clean = 0.5 - 0.5 * np.sin(2.0 * np.pi * x[:, 0])
    return x, clean + 0.03 * rng.standard_normal(n), clean


@pytest.mark.parametrize(
    "settings", [{"growth": "greedy", "max_leaves": 3}, {"max_depth": 2}, {"max_depth": 0}]
)
def test_tree_picture_has_one_panel_per_node_with_children_below(settings):
    x, y, clean = _wave()
    tree = HingingHyperplaneTree(random_state=0, **settings).fit(x, y)
    fig = plotting.plot_tree_1d(tree, x, y, y_true=clean, feature_name="input")
    assert len(fig.axes) == len(tree.nodes_)
    panels = {int(ax.get_title(loc="left").split(":")[0].split()[1]): ax for ax in fig.axes}
    for node in tree.nodes_:
        ax = panels[node.node_id]
        # The picture routes the samples as the tree did.
        assert f"{node.n_samples} samples" in ax.get_title(loc="left")
        assert (ax.get_xlabel() == "input") == node.is_leaf
        if node.is_leaf:
            continue
        box = ax.get_position()
        boxes = sorted(
            (panels[child.node_id].get_position() for child in (node.left, node.right)),
            key=lambda child_box: child_box.x0,
        )
        assert all(child_box.y1 < box.y0 for child_box in boxes)  # children below the parent
        assert boxes[0].x1 <= boxes[1].x0  # side by side
        # The child drawn on the left holds the samples on the left.
        left, right = sorted(
            (node.left, node.right), key=lambda c: panels[c.node_id].get_position().x0
        )
        assert panels[left.node_id].get_xlim()[1] <= panels[right.node_id].get_xlim()[0]
    # The legend has a strip of its own under the lowest panels.
    fig.canvas.draw()
    legend_top = fig.legends[0].get_window_extent().y1 / fig.bbox.height
    assert legend_top <= min(ax.get_position().y0 for ax in fig.axes)


def test_tree_picture_needs_one_input():
    X, y = _surface()
    tree = HingingHyperplaneTree(max_depth=1, random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="exactly one input"):
        plotting.plot_tree_1d(tree, X, y)


def test_regions_need_two_inputs():
    X, y = make_hinge(120, random_state=0)
    tree = HingingHyperplaneTree(max_depth=0, random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="two inputs"):
        plotting.plot_regions_2d(tree, [-1], [1])
    with pytest.raises(ValueError, match="two inputs"):
        plotting.plot_regions_2d(tree, [-1, -1], [1, 1])


def test_units_of_an_additive_model_add_up_to_the_model():
    rng = np.random.default_rng(0)
    X = rng.uniform(0.0, 4.0, size=(150, 1))
    y = 1.0 - np.exp(-1.5 * X[:, 0])
    net = AdditiveHingeRegressor(n_hinges=3, n_restarts=1, random_state=0).fit(X, y)
    fig = plotting.plot_additive_units_1d(net, X, y)
    top, bottom = fig.axes
    model_line = top.lines[0]
    parts = sum(line.get_ydata() for line in bottom.lines[: 1 + net.n_hinges])
    assert np.allclose(parts, model_line.get_ydata())
    assert len(bottom.get_legend().get_texts()) == 1 + net.n_hinges
    assert plotting.plot_additive_units_1d(net, X) is not None  # without data

    X2, y2 = _surface(100)
    wide = AdditiveHingeRegressor(n_hinges=1, n_restarts=1, random_state=0).fit(X2, y2)
    with pytest.raises(ValueError, match="one input"):
        plotting.plot_additive_units_1d(wide, X2)


def test_simulation_and_closed_loop_figures():
    k = np.arange(60)
    measured = np.sin(k / 6.0)
    runs = {"a": measured + 0.1, "b": measured - 0.1}
    fig = plotting.plot_simulation(measured, runs, u=np.sign(measured), window=slice(10, 50))
    top, bottom = fig.axes
    assert len(top.lines) == 3 and len(top.lines[0].get_xdata()) == 40
    assert top.lines[1].get_color() == plotting.COLORS[0]
    assert bottom.get_xlabel() == "sample"
    single = plotting.plot_simulation(measured, {"a": runs["a"]}, colors=["#000000"], y_label="T")
    assert len(single.axes) == 1 and single.axes[0].get_ylabel() == "T"
    assert single.axes[0].lines[1].get_color() == "#000000"

    setpoint = np.repeat([1.0, 2.0], 30)
    loops = {"first": (setpoint * 0.9, setpoint / 2), "second": (setpoint * 1.1, setpoint / 3)}
    fig = plotting.plot_closed_loop(setpoint, loops, u_label="valve")
    top, bottom = fig.axes
    assert len(top.lines) == 3 and len(bottom.lines) == 2
    assert bottom.get_ylabel() == "valve"
    with pytest.raises(ValueError, match="one entry per run"):
        plotting.plot_closed_loop(setpoint, loops, colors=["#000000"])
    with pytest.raises(ValueError, match="one entry per simulation"):
        plotting.plot_simulation(measured, runs, colors=["#000000"])


def test_gate_pictures_share_colours_and_separate_coincident_gates():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(300, 2))
    y = np.abs(X[:, 0]) + np.maximum(0.0, X[:, 1]) + np.maximum(0.0, X[:, 0] + X[:, 1])
    model = AdditiveHingeRegressor(n_hinges=3, n_restarts=3, random_state=0).fit(X, y)
    view = FuzzyHingeModel.from_additive(model, X, sharpness=4.0)
    fig = plotting.plot_memberships(view, X, feature_names=["p", "q"], min_relevance=0.0)
    assert [line.get_color() for line in fig.axes[0].lines] == list(plotting.COLORS[:3])
    assert len(fig.legends) == 1 and len(fig.legends[0].get_texts()) == 3

    coords = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    ax = plotting.plot_gate_map(coords, ["one", "two", "three"])
    assert [text.get_text() for text in ax.texts] == ["one", "two", "three"]
    first, second = ax.texts[0].xyann, ax.texts[1].xyann
    assert first != second  # stacked, not printed on top of each other
    sizes = [collection.get_sizes()[0] for collection in ax.collections]
    assert sizes[1] < sizes[0]  # the second gate on a spot is drawn inside the first

    ranking = rank_hinges(model, X, y)
    ax = plotting.plot_error_reduction(ranking)
    assert 2 <= len(ax.patches) <= 3
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.close("all")
