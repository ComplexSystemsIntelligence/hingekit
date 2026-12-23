> Run: python examples/02_relu_network.py [–plot] Chapter 4 of the book, Sums, maxima and shared hinges, explains the method.

Source: https://complexsystemsintelligence.github.io/hingekit/auto_examples/02_relu_network.html

# The additive hinge model is a ReLU network, and a hinge tree can start it

Run: python examples/02_relu_network.py [–plot]

In the book

[Chapter 4 of the book](https://complexsystemsintelligence.github.io/hingekit/book/04-sums-maxima-and-shared-hinges.html), *Sums, maxima and shared hinges*, explains the method. Its worked example, [A sum of hinges from the first fit to the choice of its size](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch04_sums.html#sphx-glr-auto-examples-book-ch04-sums-py), goes through the functions and their parameters step by step.

![The fitted model, Its parts](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_02_relu_network_001.png)

```
Additive hinge model with 6 hinges on Friedman's function (10 inputs, noise 1.0)
  the ReLU network gives the same values : yes
  test RMSE                              : 1.135

At the first test point the units [0, 1, 0, 1, 0, 1] are active; there the model is linear:
  gradient: [21.39, 2.85, -14.59, 9.84, 5.37, 0.19, 0.22, -0.13, 0.11, 0.54]
  the training data visit 25 of the 64 possible linear regions

How the units are placed before the fit (test RMSE, seconds)
  one random start             1.267    0.3 s
  five random starts           1.165    4.3 s
  one start from a hinge tree  1.166    1.3 s

For comparison, a hinge tree of depth 3 (8 leaves): 1.228

Saved relu_units.png

```

```Python
from __future__ import annotations

import sys
import time

import numpy as np
from sklearn.datasets import [make_friedman1](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_friedman1.html#sklearn.datasets.make_friedman1)
from sklearn.model_selection import [train_test_split](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html#sklearn.model_selection.train_test_split)

from hingekit import [AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)

[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [make_friedman1](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_friedman1.html#sklearn.datasets.make_friedman1)(3000, noise=1.0, random_state=0)
[X_train](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_train](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [train_test_split](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html#sklearn.model_selection.train_test_split)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), test_size=0.3, random_state=0)

# --- 1. The model, written out as a network ---------------------------------------------
[model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor) = [AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor)(n_hinges=6, random_state=0).fit([X_train](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_train](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))

def relu_network([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray): [np.ndarray](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)) -> [np.ndarray](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray):
    """One hidden layer of rectified linear units with a linear skip connection."""
    weights, biases = [model.hinges_](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, :-1], [model.hinges_](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, -1]
    hidden = [np.maximum](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)(0.0, [model.signs_](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) * ([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) @ weights.T + biases))  # ReLU
    skip = [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) @ [model.linear_](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:-1] + [model.linear_](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[-1]
    return skip + hidden @ [model.signs_](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)  # output weights are +1 or -1

print("Additive hinge model with 6 hinges on Friedman's function (10 inputs, noise 1.0)")
[difference](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64) = [np.abs](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)(relu_network([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)) - [model.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor.predict)([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))).max()
# The difference is rounding error; its exact size depends on the machine.
print(f"  the ReLU network gives the same values : {'yes' if [difference](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64) < 1e-10 else 'NO'}")
print(f"  test RMSE                              : {[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([y_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [model.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor.predict)([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):.3f}")

# --- 2. Every prediction comes with its linear model ------------------------------------
[coef](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [intercept](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [model.local_models](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor.local_models)([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:1])
[pattern](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [model.active](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor.active)([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:1])[0].astype(int)
print(
    f"\nAt the first test point the units {[pattern](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray).tolist()} are active; there the model is linear:"
)
print("  gradient:", [np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)([coef](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0], 2).tolist())
[n_regions](https://docs.python.org/3/builtins/functions.html#int) = len({tuple(row) for row in [model.active](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor.active)([X_train](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)).astype(int)})
print(f"  the training data visit {[n_regions](https://docs.python.org/3/builtins/functions.html#int)} of the {2**[model.n_hinges](https://docs.python.org/3/builtins/functions.html#int)} possible linear regions")

# --- 3. Starting the network from a tree ------------------------------------------------
print("\nHow the units are placed before the fit (test RMSE, seconds)")
for [label](https://docs.python.org/3/builtins/stdtypes.html#str), [kwargs](https://docs.python.org/3/builtins/stdtypes.html#dict) in {
    "one random start": {"n_restarts": 1},
    "five random starts": {"n_restarts": 5},
    "one start from a hinge tree": {"n_restarts": 1, "init": "tree"},
}.items():
    [tic](https://docs.python.org/3/builtins/functions.html#float) = [time.perf_counter](https://docs.python.org/3/library/time.html#time.perf_counter)()
    [net](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor) = [AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor)(n_hinges=6, random_state=1, **[kwargs](https://docs.python.org/3/builtins/stdtypes.html#dict)).fit([X_train](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_train](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    print(
        f"  {[label](https://docs.python.org/3/builtins/stdtypes.html#str):28s} {[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([y_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [net.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor.predict)([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):.3f}  {[time.perf_counter](https://docs.python.org/3/library/time.html#time.perf_counter)() - [tic](https://docs.python.org/3/builtins/functions.html#float):5.1f} s"
    )

[tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(max_depth=3, random_state=0).fit([X_train](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_train](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[tree_error](https://docs.python.org/3/builtins/functions.html#float) = [rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([y_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [tree.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)))
print(f"\nFor comparison, a hinge tree of depth 3 ({[tree.n_leaves_](https://docs.python.org/3/builtins/functions.html#int)} leaves): {[tree_error](https://docs.python.org/3/builtins/functions.html#float):.3f}")

if "--plot" in [sys.argv](https://docs.python.org/3/builtins/stdtypes.html#list):
    import matplotlib.pyplot as plt

    from hingekit import plotting

    # A picture needs a single input: the same kind of model on a saturating curve.
    [rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.Generator) = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(0)
    [x](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [rng.uniform](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html#numpy.random.Generator.uniform)(0.0, 4.0, size=(200, 1))
    [curve](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = 1.0 - [np.exp](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)(-1.5 * [x](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0]) + 0.05 * [rng.standard_normal](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.standard_normal.html#numpy.random.Generator.standard_normal)(200)
    # Started from a hinge tree, the three kinks land where the curve bends.  Random
    # starts can leave one of them at the edge of the data, where the unit is just a line.
    [small](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor) = [AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor)(n_hinges=3, init="tree", random_state=0).fit([x](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [curve](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    with [plotting.style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html#hingekit.plotting.style)():
        [plotting.plot_additive_units_1d](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_additive_units_1d.html#hingekit.plotting.plot_additive_units_1d)([small](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [x](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [curve](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)).savefig("relu_units.png", dpi=150)
    print("\nSaved relu_units.png")

```

**Total running time of the script:** (0 minutes 10.126 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
