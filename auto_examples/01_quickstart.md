> Run: python examples/01_quickstart.py [–plot] Chapter 3 of the book, Hinge trees, explains the method. Its worked example, Growing, reading and pruning a hinge tree, goes through the functions and their parameters step by step.

Source: https://complexsystemsintelligence.github.io/hingekit/auto_examples/01_quickstart.html

# Hinging hyperplane tree: from one hinge to a piecewise-linear surface

Run: python examples/01_quickstart.py [–plot]

In the book

[Chapter 3 of the book](https://complexsystemsintelligence.github.io/hingekit/book/03-hinge-trees.html), *Hinge trees*, explains the method. Its worked example, [Growing, reading and pruning a hinge tree](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch03_trees.html#sphx-glr-auto-examples-book-ch03-trees-py), goes through the functions and their parameters step by step.

- ![01 quickstart](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_01_quickstart_001.png)- ![The four local models of the depth-1 tree, Error on 2000 new points](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_01_quickstart_002.png)- ![node 0: 300 samples, RMSE 0.179, node 1: 235 samples, RMSE 0.0798, node 2: 65 samples, RMSE 0.0262, node 3: 172 samples, RMSE 0.0434, node 4: 63 samples, RMSE 0.0275](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_01_quickstart_003.png)```
One hinge identified by constrained fuzzy c-regression
  type        : max
  planes      : [[0.805, -0.026], [-1.223, 0.978]]  (slope, intercept)
  hinge at x  : 0.495  (true 0.5)
  RMSE        : 0.099  (noise level 0.1)
  condition   : 1.000  (1 = crisp split agrees with the fuzzy partition)

Tree depth versus accuracy on a surface with four affine pieces
  depth  leaves  local models  test RMSE
      0       1             2  0.1165
      1       2             4  0.0200
      2       4             7  0.0054
      3       4             7  0.0054

The depth-1 tree, as text:
node 0 [N=600, RMSE=0.103, rho=0.97]: y = max(h1, h2)
  h1 = -1.14*x1 +0.773*x2 +0.585
  h2 = +0.925*x1 +1.02*x2 +0.0606
  if h1 >= h2:
    node 1 [N=360, RMSE=0.0186, rho=0.99]: y = max(h1, h2)
      h1 = -0.999*x1 +0.504*x2 +0.503
      h2 = -1.47*x1 +1.51*x2 +0.0173
  else:
    node 2 [N=240, RMSE=0.0151, rho=0.98]: y = max(h1, h2)
      h1 = +0.52*x1 +1.65*x2 -0.214
      h2 = +0.988*x1 +0.997*x2 +0.00981

Local model at x = [0.02, 0.9]: y = -1.468*x1 +1.507*x2 +0.017

A greedy tree with 3 leaves on 300 noisy samples of one period of a sine wave
  node  kind      samples  RMSE on its samples
     0  internal      300  0.179
     1  internal      235  0.080
     2  leaf           65  0.026
     3  leaf          172  0.043
     4  leaf           63  0.028

Saved hinge_quickstart.png, tree_regions.png and tree_panels.png

``````Python
from __future__ import annotations

import sys

import numpy as np

from hingekit import [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), fit_hinge, [rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)
from hingekit.datasets import [make_hinge](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_hinge.html#hingekit.datasets.make_hinge)

# --- 1. One hinge -----------------------------------------------------------------------
# y = max(0.8 x, -1.2 x + 1) + noise; the two lines cross at x = 0.5.
[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [make_hinge](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_hinge.html#hingekit.datasets.make_hinge)(300, noise=0.1, random_state=0)
[fit](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeFit.html#hingekit.hinge.HingeFit) = fit_hinge([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), random_state=0)
[slope_gap](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64) = [fit.hinge.theta](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0, 0] - [fit.hinge.theta](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[1, 0]
print("One hinge identified by constrained fuzzy c-regression")
print(f"  type        : {[fit.hinge.kind](https://docs.python.org/3/builtins/stdtypes.html#str)}")
print(f"  planes      : {[np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)([fit.hinge.theta](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), 3).tolist()}  (slope, intercept)")
print(
    f"  hinge at x  : {([fit.hinge.theta](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[1, 1] - [fit.hinge.theta](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0, 1]) / [slope_gap](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64):.3f}  (true 0.5)"
)
print(f"  RMSE        : {[fit](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeFit.html#hingekit.hinge.HingeFit).rmse:.3f}  (noise level 0.1)")
print(f"  condition   : {[fit.condition](https://docs.python.org/3/builtins/functions.html#float):.3f}  (1 = crisp split agrees with the fuzzy partition)")

# --- 2. A surface with two creases ------------------------------------------------------
def surface(n: int, seed: int) -> tuple[[np.ndarray](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [np.ndarray](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)]:
    [rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.Generator) = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(seed)
    [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [rng.uniform](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html#numpy.random.Generator.uniform)(-1, 1, size=(n, 2))
    [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.maximum](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0] + [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 1], 0.5 - [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0] + 0.5 * [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 1])
    return [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) + [np.maximum](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)(0.0, [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 1] - 0.5 * [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0] - 0.5)

[X2](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y2](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = surface(600, 0)
[X2_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y2_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = surface(2000, 1)
print("\nTree depth versus accuracy on a surface with four affine pieces")
print("  depth  leaves  local models  test RMSE")
[depths](https://docs.python.org/3/builtins/stdtypes.html#list) = 
for [depth](https://docs.python.org/3/builtins/functions.html#int) in range(4):
    [tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(max_depth=[depth](https://docs.python.org/3/builtins/functions.html#int), random_state=0).fit([X2](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y2](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    [n_models](https://docs.python.org/3/builtins/functions.html#int) = sum(1 if leaf.hinge.is_linear else 2 for leaf in [tree.leaves_](https://docs.python.org/3/builtins/stdtypes.html#list))
    [depths](https://docs.python.org/3/builtins/stdtypes.html#list).append(([depth](https://docs.python.org/3/builtins/functions.html#int), [n_models](https://docs.python.org/3/builtins/functions.html#int), [rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([y2_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [tree.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([X2_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)))))
    print(f"  {[depth](https://docs.python.org/3/builtins/functions.html#int):5d}  {[tree.n_leaves_](https://docs.python.org/3/builtins/functions.html#int):6d}  {[n_models](https://docs.python.org/3/builtins/functions.html#int):12d}  {[depths](https://docs.python.org/3/builtins/stdtypes.html#list)[-1][2]:.4f}")

[tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(max_depth=1, random_state=0).fit([X2](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y2](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print("\nThe depth-1 tree, as text:")
print([tree.describe](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.describe)(["x1", "x2"]))

# The model is piecewise linear, so the affine model active at any point is available
# directly - this is what a model-based controller linearises around.
[coef](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [intercept](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [tree.local_models](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.local_models)([X2_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:1])
print(
    f"\nLocal model at x = {[np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)([X2_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0], 2).tolist()}:"
    f" y = {[coef](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0, 0]:+.3f}*x1 {[coef](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0, 1]:+.3f}*x2 {[intercept](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0]:+.3f}"
)

# A tree with one input can be drawn node by node (--plot): a wave, three leaves.
[rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.Generator) = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(0)
[x](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [rng.uniform](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html#numpy.random.Generator.uniform)(0.0, 1.0, size=(300, 1))
[wave](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = 0.5 - 0.5 * [np.sin](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)(2.0 * [np.pi](https://docs.python.org/3/builtins/functions.html#float) * [x](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0])
[noisy](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [wave](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) + 0.03 * [rng.standard_normal](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.standard_normal.html#numpy.random.Generator.standard_normal)(300)
[greedy](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(growth="greedy", max_leaves=3, random_state=0).fit([x](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [noisy](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print("\nA greedy tree with 3 leaves on 300 noisy samples of one period of a sine wave")
print("  node  kind      samples  RMSE on its samples")
for [row](https://docs.python.org/3/builtins/stdtypes.html#dict) in [greedy.node_table](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.node_table)():
    [kind](https://docs.python.org/3/builtins/stdtypes.html#str) = "leaf" if [row](https://docs.python.org/3/builtins/stdtypes.html#dict)["leaf"] else "internal"
    print(f"  {[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['node']:4d}  {[kind](https://docs.python.org/3/builtins/stdtypes.html#str):8s}  {[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['n_samples']:7d}  {[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['rmse']:.3f}")

if "--plot" in [sys.argv](https://docs.python.org/3/builtins/stdtypes.html#list):
    import matplotlib.pyplot as plt

    from hingekit import plotting

    with [plotting.style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html#hingekit.plotting.style)():
        [one_hinge](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(max_depth=0, random_state=0).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
        [plotting.plot_hinge_tree_1d](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_hinge_tree_1d.html#hingekit.plotting.plot_hinge_tree_1d)([one_hinge](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)).figure.savefig("hinge_quickstart.png", dpi=150)

        [fig](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.html#matplotlib.figure.Figure), ([left](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes), [right](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes)) = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(
            1, 2, figsize=(9.2, 4.3), layout="constrained", gridspec_kw={"width_ratios": [1.25, 1]}
        )
        [plotting.plot_regions_2d](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_regions_2d.html#hingekit.plotting.plot_regions_2d)([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [-1, -1], [1, 1], [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)=[X2](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), ax=[left](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes))
        [ends](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([-1.0, 1.0])  # the two lines along which the true surface bends
        [dashes](https://docs.python.org/3/builtins/stdtypes.html#dict) = {"color": "black", "linewidth": 0.9, "linestyle": (0, (2, 3))}
        [left.plot](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.plot.html#matplotlib.axes.Axes.plot)([ends](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), 1.0 - 4.0 * [ends](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), label="kinks of the true surface", **[dashes](https://docs.python.org/3/builtins/stdtypes.html#dict))
        [left.plot](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.plot.html#matplotlib.axes.Axes.plot)([ends](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), 0.5 * [ends](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) + 0.5, **[dashes](https://docs.python.org/3/builtins/stdtypes.html#dict))
        [left.set_xlim](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_xlim.html#matplotlib.axes.Axes.set_xlim)(-1, 1)
        [left.set_ylim](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_ylim.html#matplotlib.axes.Axes.set_ylim)(-1, 1)
        [left.set_title](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_title.html#matplotlib.axes.Axes.set_title)("The four local models of the depth-1 tree")
        [left.legend](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.legend.html#matplotlib.axes.Axes.legend)(loc="upper center", bbox_to_anchor=(0.5, -0.12))
        [bars](https://matplotlib.org/stable/api/container_api.html#matplotlib.container.BarContainer) = [right.bar](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.bar.html#matplotlib.axes.Axes.bar)(
            [f"{d}\n{n} models" for d, n, _ in [depths](https://docs.python.org/3/builtins/stdtypes.html#list)],
            [error for _, _, error in [depths](https://docs.python.org/3/builtins/stdtypes.html#list)],
            color=[plotting.COLORS](https://docs.python.org/3/builtins/stdtypes.html#tuple)[0],
            width=0.62,
        )
        [right.bar_label](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.bar_label.html#matplotlib.axes.Axes.bar_label)([bars](https://matplotlib.org/stable/api/container_api.html#matplotlib.container.BarContainer), fmt="%.4f", padding=3, fontsize=8)
        [right.set_xlabel](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_xlabel.html#matplotlib.axes.Axes.set_xlabel)("tree depth and number of local linear models")
        [right.set_ylabel](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_ylabel.html#matplotlib.axes.Axes.set_ylabel)("test RMSE")
        [right.set_title](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_title.html#matplotlib.axes.Axes.set_title)("Error on 2000 new points")
        [right.grid](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.grid.html#matplotlib.axes.Axes.grid)(axis="y")
        [right.set_axisbelow](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_axisbelow.html#matplotlib.axes.Axes.set_axisbelow)(True)
        [fig.savefig](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.savefig.html#matplotlib.figure.Figure.savefig)("tree_regions.png", dpi=150)

        [plotting.plot_tree_1d](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_tree_1d.html#hingekit.plotting.plot_tree_1d)([greedy](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [x](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [noisy](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), y_true=[wave](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)).savefig("tree_panels.png", dpi=150)
    print("\nSaved hinge_quickstart.png, tree_regions.png and tree_panels.png")

```**Total running time of the script:** (0 minutes 2.081 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
