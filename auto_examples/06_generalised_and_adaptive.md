> Three questions, one data set each: a relation that is known to be convex, a surface that is neither convex nor concave, and a problem with inputs that do not matter.

Source: https://complexsystemsintelligence.github.io/hingekit/auto_examples/06_generalised_and_adaptive.html

# Beyond the two-plane hinge: convex, difference-of-convex and adaptive models

Three questions, one data set each: a relation that is known to be convex, a surface that is neither convex nor concave, and a problem with inputs that do not matter.

In the book

[Chapter 5 of the book](https://complexsystemsintelligence.github.io/hingekit/book/05-models-that-find-their-own.html), *Models that find their own structure*, explains the method. Its worked example, [Selecting inputs and interactions on Friedman’s function](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch05_structure.html#sphx-glr-auto-examples-book-ch05-structure-py), goes through the functions and their parameters step by step.

```
1. A convex cost curve: energy use against load and ambient temperature
   max-affine, 3 planes      test RMSE 0.0038  (convex everywhere)
   sum of 3 hinges           test RMSE 0.0099  (no shape guaranteed)
   plane: +0.05*load +0.01*temp +0.19
   plane: +1.01*load -0.01*temp -0.10
   plane: +2.50*load +0.60*temp -1.20

2. A surface that is neither convex nor concave: y = 3 sin(x1) sin(x2)
   max-affine, 8 planes         test RMSE 1.118
   difference of convex, 8 + 8  test RMSE 0.366
   sum of 16 hinges             test RMSE 0.088
   hinge tree, depth 4          test RMSE 0.211
   60 boosted hinges            test RMSE 0.613

3. Ten inputs, five of them irrelevant (Friedman's function)
   adaptive hinge model: 17 basis functions, inputs used: [1, 2, 3, 4, 5]
   RMSE to the noise-free function: 0.506
   the model by groups of inputs (standard deviation of each part):
     x2         2 terms   3.15
     x4         2 terms   2.98
     x1         2 terms   2.19
     x1 and x2  6 terms   2.01
     x5         1 terms   1.53
     x3         3 terms   1.47

```

```Python
import numpy as np
from sklearn.datasets import [make_friedman1](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_friedman1.html#sklearn.datasets.make_friedman1)

from hingekit import (
    [AdaptiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html#hingekit.adaptive.AdaptiveHingeRegressor),
    [AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor),
    [DCHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.DCHingeRegressor.html#hingekit.general.DCHingeRegressor),
    [HingeBoostingRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ensemble.HingeBoostingRegressor.html#hingekit.ensemble.HingeBoostingRegressor),
    [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree),
    [MaxAffineRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.MaxAffineRegressor.html#hingekit.general.MaxAffineRegressor),
    [rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse),
)
from hingekit.datasets import [make_sine_product](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_sine_product.html#hingekit.datasets.make_sine_product)

[rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.Generator) = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(0)

print("1. A convex cost curve: energy use against load and ambient temperature")
[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [rng.uniform](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html#numpy.random.Generator.uniform)(0, 1, (400, 2))
truth = lambda [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray): [np.max](https://numpy.org/doc/stable/reference/generated/numpy.max.html#numpy.max)(
    [np.c_](https://numpy.org/doc/stable/reference/generated/numpy.c_.html#numpy.c_)[0.2 + 0 * [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0], [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0] - 0.1, 2.5 * [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0] + 0.6 * [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 1] - 1.2], axis=1
)
[y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = truth([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)) + 0.03 * [rng.normal](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html#numpy.random.Generator.normal)(size=400)
[Xt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [rng.uniform](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html#numpy.random.Generator.uniform)(0, 1, (2000, 2))
[convex](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.MaxAffineRegressor.html#hingekit.general.MaxAffineRegressor) = [MaxAffineRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.MaxAffineRegressor.html#hingekit.general.MaxAffineRegressor)(3, random_state=0).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[free](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor) = [AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor)(3, random_state=0).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print(
    f"   max-affine, 3 planes      test RMSE {[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)(truth([Xt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), [convex](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.MaxAffineRegressor.html#hingekit.general.MaxAffineRegressor).predict([Xt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):.4f}  (convex everywhere)"
)
print(
    f"   sum of 3 hinges           test RMSE {[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)(truth([Xt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), [free.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor.predict)([Xt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):.4f}  (no shape guaranteed)"
)
for [plane](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) in [convex](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.MaxAffineRegressor.html#hingekit.general.MaxAffineRegressor).planes_[[np.argsort](https://numpy.org/doc/stable/reference/generated/numpy.argsort.html#numpy.argsort)([convex](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.MaxAffineRegressor.html#hingekit.general.MaxAffineRegressor).planes_[:, 0])]:
    print(f"   plane: {[plane](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0]:+.2f}*load {[plane](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[1]:+.2f}*temp {[plane](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[2]:+.2f}")

print("\n2. A surface that is neither convex nor concave: y = 3 sin(x1) sin(x2)")
[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [make_sine_product](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_sine_product.html#hingekit.datasets.make_sine_product)(2000, noise=0.1, random_state=0)
[Xt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [yt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [make_sine_product](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_sine_product.html#hingekit.datasets.make_sine_product)(2000, random_state=1)
for [name](https://docs.python.org/3/builtins/stdtypes.html#str), [model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ensemble.HingeBoostingRegressor.html#hingekit.ensemble.HingeBoostingRegressor) in [
    ("max-affine, 8 planes", [MaxAffineRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.MaxAffineRegressor.html#hingekit.general.MaxAffineRegressor)(8, random_state=0)),
    ("difference of convex, 8 + 8", [DCHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.DCHingeRegressor.html#hingekit.general.DCHingeRegressor)(8, 8, random_state=0)),
    ("sum of 16 hinges", [AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor)(16, n_restarts=2, init="tree", random_state=0)),
    ("hinge tree, depth 4", [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(4, random_state=0)),
    (
        "60 boosted hinges",
        [HingeBoostingRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ensemble.HingeBoostingRegressor.html#hingekit.ensemble.HingeBoostingRegressor)(60, max_depth=0, learning_rate=0.3, random_state=0),
    ),
]:
    print(f"   {[name](https://docs.python.org/3/builtins/stdtypes.html#str):28s} test RMSE {[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([yt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [model.fit](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ensemble.HingeBoostingRegressor.html#hingekit.ensemble.HingeBoostingRegressor.fit)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)).predict([Xt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):.3f}")

print("\n3. Ten inputs, five of them irrelevant (Friedman's function)")
[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [make_friedman1](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_friedman1.html#sklearn.datasets.make_friedman1)(1500, noise=1.0, random_state=0)
[Xt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [yt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [make_friedman1](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_friedman1.html#sklearn.datasets.make_friedman1)(3000, noise=0.0, random_state=1)
[adaptive](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html#hingekit.adaptive.AdaptiveHingeRegressor) = [AdaptiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html#hingekit.adaptive.AdaptiveHingeRegressor)().fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print(
    f"   adaptive hinge model: {len([adaptive.basis_](https://docs.python.org/3/builtins/stdtypes.html#list))} basis functions, "
    f"inputs used: {[int(j) + 1 for j in [adaptive.selected_features_](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)]}"
)
print(f"   RMSE to the noise-free function: {[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([yt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [adaptive.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html#hingekit.adaptive.AdaptiveHingeRegressor.predict)([Xt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):.3f}")
print("   the model by groups of inputs (standard deviation of each part):")
for [row](https://docs.python.org/3/builtins/stdtypes.html#dict) in [adaptive.anova_table](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html#hingekit.adaptive.AdaptiveHingeRegressor.anova_table)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))[:6]:
    [names](https://docs.python.org/3/builtins/stdtypes.html#str) = " and ".join(f"x{j + 1}" for j in [row](https://docs.python.org/3/builtins/stdtypes.html#dict)["features"])
    print(f"     {[names](https://docs.python.org/3/builtins/stdtypes.html#str):10s} {[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['n_terms']} terms   {[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['std']:.2f}")

```

**Total running time of the script:** (0 minutes 10.796 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
