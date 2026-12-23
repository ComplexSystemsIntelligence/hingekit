> Run: python examples/11_model_size.py [–plot] Chapter 3 of the book, Hinge trees, explains the method. Its worked example, Growing, reading and pruning a hinge tree, goes through the functions and their parameters step by step.

Source: https://complexsystemsintelligence.github.io/hingekit/auto_examples/11_model_size.html

# How large should the model be: pruning a tree and choosing the number of hinges

Run: python examples/11_model_size.py [–plot]

In the book

[Chapter 3 of the book](https://complexsystemsintelligence.github.io/hingekit/book/03-hinge-trees.html), *Hinge trees*, explains the method. Its worked example, [Growing, reading and pruning a hinge tree](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch03_trees.html#sphx-glr-auto-examples-book-ch03-trees-py), goes through the functions and their parameters step by step.

![11 model size](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_11_model_size_001.png)

```
Pruning sequence (validation RMSE):
  leaves  alpha     RMSE
      22     0.00  0.358
      21     0.04  0.356
      20     0.16  0.356
      19     0.24  0.356
      18     0.35  0.356
      17     0.42  0.355
      16     0.57  0.356
      15     1.03  0.358
      14     1.20  0.356
      12     2.14  0.358
      11     2.66  0.361
      10     3.69  0.362
       9     9.17  0.372
       8    18.33  0.392
       7    47.16  0.471
       6    71.68  0.551
       5    87.59  0.598
       3   165.91  0.857
       2   253.34  0.995
       1   375.73  1.144

Test RMSE against the noise-free surface:
  full tree        22 leaves  0.189
  best subtree     17 leaves  0.182
  one-SE subtree   10 leaves  0.202

Information criteria on the training data:
  model            parameters      BIC      GCV
  full tree              192   -1044.7  0.1431
  best subtree           150   -1322.0  0.1309
  one-SE subtree          87   -1624.5  0.1296

Sum of hinges, 4-fold cross-validation:
   2 hinges  1.069 +- 0.026
   4 hinges  0.815 +- 0.028
   6 hinges  0.461 +- 0.131
   8 hinges  0.421 +- 0.158
  10 hinges  0.331 +- 0.016
  smallest error: 10 hinges; one-SE rule: 10 hinges

```

```Python
from __future__ import annotations

import sys

import hingekit as hk
from hingekit.datasets import [make_sine_product](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_sine_product.html#hingekit.datasets.make_sine_product)

[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [make_sine_product](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_sine_product.html#hingekit.datasets.make_sine_product)(1500, noise=0.3, random_state=0)
[X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [make_sine_product](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_sine_product.html#hingekit.datasets.make_sine_product)(3000, random_state=1)
[train](https://docs.python.org/3/builtins/functions.html#slice), [valid](https://docs.python.org/3/builtins/functions.html#slice) = slice(0, 1000), slice(1000, 1500)

# A tree grown deep on purpose, and the sequence of subtrees of cost-complexity pruning.
[tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [hk.HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(max_depth=5, random_state=0).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[train](https://docs.python.org/3/builtins/functions.html#slice)], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[train](https://docs.python.org/3/builtins/functions.html#slice)])
[path](https://docs.python.org/3/builtins/stdtypes.html#list) = hk.pruning_path([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[valid](https://docs.python.org/3/builtins/functions.html#slice)], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[valid](https://docs.python.org/3/builtins/functions.html#slice)])
print("Pruning sequence (validation RMSE):")
print("  leaves  alpha     RMSE")
for [row](https://docs.python.org/3/builtins/stdtypes.html#dict) in [path](https://docs.python.org/3/builtins/stdtypes.html#list):
    print(f"  {[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['n_leaves']:6d}  {[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['alpha']:7.2f}  {[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['rmse']:.3f}")

[best](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = hk.prune_tree([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), X_val=[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[valid](https://docs.python.org/3/builtins/functions.html#slice)], y_val=[y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[valid](https://docs.python.org/3/builtins/functions.html#slice)])
[small](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = hk.prune_tree([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), X_val=[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[valid](https://docs.python.org/3/builtins/functions.html#slice)], y_val=[y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[valid](https://docs.python.org/3/builtins/functions.html#slice)], one_se=True)
print("\nTest RMSE against the noise-free surface:")
for [name](https://docs.python.org/3/builtins/stdtypes.html#str), [model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) in (("full tree", [tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)), ("best subtree", [best](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)), ("one-SE subtree", [small](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree))):
    print(f"  {[name](https://docs.python.org/3/builtins/stdtypes.html#str):15s} {[model.n_leaves_](https://docs.python.org/3/builtins/functions.html#int):3d} leaves  {[hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([y_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [model.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):.3f}")

# Information criteria of the three trees on the training data.
print("\nInformation criteria on the training data:")
print("  model            parameters      BIC      GCV")
for [name](https://docs.python.org/3/builtins/stdtypes.html#str), [model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) in (("full tree", [tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)), ("best subtree", [best](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)), ("one-SE subtree", [small](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree))):
    [ic](https://docs.python.org/3/builtins/stdtypes.html#dict) = hk.information_criteria([model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[train](https://docs.python.org/3/builtins/functions.html#slice)], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[train](https://docs.python.org/3/builtins/functions.html#slice)])
    print(f"  {[name](https://docs.python.org/3/builtins/stdtypes.html#str):15s}  {[ic](https://docs.python.org/3/builtins/stdtypes.html#dict)['n_parameters']:9.0f}  {[ic](https://docs.python.org/3/builtins/stdtypes.html#dict)['bic']:8.1f}  {[ic](https://docs.python.org/3/builtins/stdtypes.html#dict)['gcv']:.4f}")

# The number of hinges of a sum, by cross-validation.
[sizes](https://docs.python.org/3/builtins/stdtypes.html#list) = [2, 4, 6, 8, 10]
[result](https://docs.python.org/3/builtins/stdtypes.html#dict) = hk.select_size(
    lambda [k](https://docs.python.org/3/builtins/functions.html#int): [hk.AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor)([k](https://docs.python.org/3/builtins/functions.html#int), n_restarts=2, init="tree", random_state=0),
    [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[train](https://docs.python.org/3/builtins/functions.html#slice)], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[train](https://docs.python.org/3/builtins/functions.html#slice)], [sizes](https://docs.python.org/3/builtins/stdtypes.html#list), cv=4,
)
print("\nSum of hinges, 4-fold cross-validation:")
for [k](https://docs.python.org/3/builtins/functions.html#int), [mean](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64), [std](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64) in zip([sizes](https://docs.python.org/3/builtins/stdtypes.html#list), [result](https://docs.python.org/3/builtins/stdtypes.html#dict)["mean"], [result](https://docs.python.org/3/builtins/stdtypes.html#dict)["std"], strict=True):
    print(f"  {[k](https://docs.python.org/3/builtins/functions.html#int):2d} hinges  {[mean](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64):.3f} +- {[std](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64):.3f}")
print(f"  smallest error: {[result](https://docs.python.org/3/builtins/stdtypes.html#dict)['best']} hinges; one-SE rule: {[result](https://docs.python.org/3/builtins/stdtypes.html#dict)['best_one_se']} hinges")

if "--plot" in [sys.argv](https://docs.python.org/3/builtins/stdtypes.html#list):
    from hingekit import plotting

    with [plotting.style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html#hingekit.plotting.style)():
        [ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes) = [plotting.plot_pruning_path](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_pruning_path.html#hingekit.plotting.plot_pruning_path)([path](https://docs.python.org/3/builtins/stdtypes.html#list), chosen=[small.n_leaves_](https://docs.python.org/3/builtins/functions.html#int))
        [ax.figure.savefig](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.figure.html#matplotlib.axes.Axes.figure)("pruning_path.png", dpi=150)

```

**Total running time of the script:** (0 minutes 17.407 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
