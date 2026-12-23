> Chapter 8 of the book, Reading and questioning a fitted model, explains the method.

Source: https://complexsystemsintelligence.github.io/hingekit/auto_examples/08_reading_the_model.html

# Reading a hinge model: regions, exact checks, ranking, merging, and fuzzy rules

In the book

[Chapter 8 of the book](https://complexsystemsintelligence.github.io/hingekit/book/08-reading-and-questioning-a-fitted.html), *Reading and questioning a fitted model*, explains the method. Its worked example, [Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html#sphx-glr-auto-examples-book-ch08-reading-py), goes through the functions and their parameters step by step.

```
1. Regions
   the sum of 8 hinges has 28 linear regions in the box; the data visit 27
   the tree of depth 3 has 16 linear pieces

2. Exact answers
   largest value in the box : 1.960 at x = [-2.0, -2.0]
   smallest value in the box: -2.055 at x = [-1.7, 2.0]
   steepest slope           : 2.24 per unit of input
   rising in x2 wherever x1 > 0.3: False (smallest local coefficient -0.151)
   the tree jumps by up to 0.36 at its splits; the sum of hinges has no jumps

3. Which hinges matter
   hinge 5:  70.8 % of the nonlinear variance
   hinge 7:  21.8 % of the nonlinear variance
   hinge 4:   4.3 % of the nonlinear variance
   hinge 8:   0.8 % of the nonlinear variance
   hinge 3:   0.8 % of the nonlinear variance
   hinge 2:   0.3 % of the nonlinear variance
   hinge 6:   0.7 % of the nonlinear variance
   hinge 1:   0.1 % of the nonlinear variance
   test RMSE by number of hinges kept:  8: 0.040  6: 0.088  4: 0.132  2: 0.235
   merging hinges that make the same split: 2 merged, test RMSE 0.072

4. The tree as fuzzy rules
   crisp rules reproduce the tree: True
   test RMSE, crisp tree               : 0.0463
   test RMSE, soft splits (sharpness 26.0): 0.0438
   test RMSE, consequents re-estimated : 0.0424
   largest step along a line: tree 0.120, soft tree 0.001
   the first gate, as fuzzy sets of single inputs:
     x1 is high around -0.01 (relevance 0.51)
     x2 is low  around +0.07 (relevance 0.49)
   two of the rules:
     R1: IF (x1 is high (> -0.0091) * x2 is low (< 0.066)) AND (x1 is low (< -0.026) * x2 is low (< -0.097)) AND (x1 is high (> 0.52) * x2 is low (< -0.47)) AND (x1 is high (> -0.42) * x2 is high (> -0.39)) THEN y = -1.1*x1 +0.58*x2 +0.69
     R2: IF (x1 is high (> -0.0091) * x2 is low (< 0.066)) AND (x1 is low (< -0.026) * x2 is low (< -0.097)) AND (x1 is high (> 0.52) * x2 is low (< -0.47)) AND (x1 is low (< -0.42) * x2 is low (< -0.39)) THEN y = -1.7*x1 +0.052*x2 +0.088

```

```Python
import numpy as np

from hingekit import (
    [AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor),
    FuzzyHingeModel,
    [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree),
    extrema,
    linear_regions,
    merge_hinges,
    prune_hinges,
    rank_hinges,
    [rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse),
    verify_monotone,
)
from hingekit.analysis import [continuity_gaps](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.continuity_gaps.html#hingekit.analysis.continuity_gaps), [lipschitz_constant](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.lipschitz_constant.html#hingekit.analysis.lipschitz_constant)

[rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.Generator) = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(0)
f = lambda [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray): [np.sin](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0]) * [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 1]
[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [rng.uniform](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html#numpy.random.Generator.uniform)(-2, 2, (800, 2))
[y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = f([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)) + 0.05 * [rng.normal](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html#numpy.random.Generator.normal)(size=800)
[Xt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [rng.uniform](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html#numpy.random.Generator.uniform)(-2, 2, (4000, 2))
[box](https://docs.python.org/3/builtins/stdtypes.html#list) = [[-2, 2], [-2, 2]]

[model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor) = [AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor)(8, random_state=0).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(3, random_state=0).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))

print("1. Regions")
[regions](https://docs.python.org/3/builtins/stdtypes.html#list) = linear_regions([model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), bounds=[box](https://docs.python.org/3/builtins/stdtypes.html#list))
print(
    f"   the sum of 8 hinges has {len([regions](https://docs.python.org/3/builtins/stdtypes.html#list))} linear regions in the box; "
    f"the data visit {sum(r.n_samples > 0 for r in [regions](https://docs.python.org/3/builtins/stdtypes.html#list))}"
)
print(f"   the tree of depth 3 has {len(linear_regions([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)))} linear pieces")

print("\n2. Exact answers")
[ex](https://docs.python.org/3/builtins/stdtypes.html#dict) = extrema([model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [box](https://docs.python.org/3/builtins/stdtypes.html#list))
print(f"   largest value in the box : {[ex](https://docs.python.org/3/builtins/stdtypes.html#dict)['max']:.3f} at x = {[np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)([ex](https://docs.python.org/3/builtins/stdtypes.html#dict)['argmax'], 2).tolist()}")
print(f"   smallest value in the box: {[ex](https://docs.python.org/3/builtins/stdtypes.html#dict)['min']:.3f} at x = {[np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)([ex](https://docs.python.org/3/builtins/stdtypes.html#dict)['argmin'], 2).tolist()}")
print(f"   steepest slope           : {[lipschitz_constant](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.lipschitz_constant.html#hingekit.analysis.lipschitz_constant)([regions](https://docs.python.org/3/builtins/stdtypes.html#list)):.2f} per unit of input")
[mono](https://docs.python.org/3/builtins/stdtypes.html#dict) = verify_monotone([model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), 1, bounds=[[0.3, 2], [-2, 2]])
print(
    f"   rising in x2 wherever x1 > 0.3: {[mono](https://docs.python.org/3/builtins/stdtypes.html#dict)['local']} "
    f"(smallest local coefficient {[mono](https://docs.python.org/3/builtins/stdtypes.html#dict)['worst_coefficient']:+.3f})"
)
[gaps](https://docs.python.org/3/builtins/stdtypes.html#list) = [continuity_gaps](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.continuity_gaps.html#hingekit.analysis.continuity_gaps)([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print(
    f"   the tree jumps by up to {max(g['max_gap'] for g in [gaps](https://docs.python.org/3/builtins/stdtypes.html#list)):.2f} at its splits; "
    "the sum of hinges has no jumps"
)

print("\n3. Which hinges matter")
[ranking](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ols.OLSResult.html#hingekit.ols.OLSResult) = rank_hinges([model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
for [k](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.int64), [ratio](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64) in zip([ranking.order](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [ranking.err](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), strict=True):
    print(f"   hinge {[k](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.int64) + 1}: {100 * [ratio](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64):5.1f} % of the nonlinear variance")
print("   test RMSE by number of hinges kept:", end="")
for [n_keep](https://docs.python.org/3/builtins/functions.html#int) in (8, 6, 4, 2):
    [small](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor) = prune_hinges([model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [n_keep](https://docs.python.org/3/builtins/functions.html#int)=[n_keep](https://docs.python.org/3/builtins/functions.html#int))
    print(f"  {[n_keep](https://docs.python.org/3/builtins/functions.html#int)}: {[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)(f([Xt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), [small.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor.predict)([Xt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):.3f}", end="")
[merged](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [log](https://docs.python.org/3/builtins/stdtypes.html#list) = merge_hinges([model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), threshold=0.8)
print(
    f"\n   merging hinges that make the same split: {len([log](https://docs.python.org/3/builtins/stdtypes.html#list))} merged, "
    f"test RMSE {[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)(f([Xt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), [merged.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor.predict)([Xt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):.3f}"
)

print("\n4. The tree as fuzzy rules")
[view](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel) = [FuzzyHingeModel.from_tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.from_tree)([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), sharpness=[np.inf](https://docs.python.org/3/builtins/functions.html#float))
print(f"   crisp rules reproduce the tree: {[np.allclose](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html#numpy.allclose)([view.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.predict)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), [tree.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)))}")
print(f"   test RMSE, crisp tree               : {[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)(f([Xt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), [tree.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([Xt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):.4f}")
[view](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel) = [FuzzyHingeModel.from_tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.from_tree)([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)).fit_sharpness([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print(
    f"   test RMSE, soft splits (sharpness {[view.sharpness](https://docs.python.org/3/builtins/functions.html#float):4.1f}): {[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)(f([Xt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), [view.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.predict)([Xt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):.4f}"
)
[view.refit_consequents](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.refit_consequents)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print(f"   test RMSE, consequents re-estimated : {[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)(f([Xt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), [view.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.predict)([Xt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):.4f}")
[line](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.column_stack](https://numpy.org/doc/stable/reference/generated/numpy.column_stack.html#numpy.column_stack)([[np.linspace](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html#numpy.linspace)(-2, 2, 4001), [np.full](https://numpy.org/doc/stable/reference/generated/numpy.full.html#numpy.full)(4001, 0.3)])
print(
    f"   largest step along a line: tree {[np.abs](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)([np.diff](https://numpy.org/doc/stable/reference/generated/numpy.diff.html#numpy.diff)([tree.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([line](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)))).max():.3f}, "
    f"soft tree {[np.abs](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)([np.diff](https://numpy.org/doc/stable/reference/generated/numpy.diff.html#numpy.diff)([view.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.predict)([line](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)))).max():.3f}"
)
print("   the first gate, as fuzzy sets of single inputs:")
for [s](https://docs.python.org/3/builtins/stdtypes.html#dict) in [view.univariate_sets](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.univariate_sets)(0):
    print(
        f"     x{[s](https://docs.python.org/3/builtins/stdtypes.html#dict)['feature'] + 1} is {[s](https://docs.python.org/3/builtins/stdtypes.html#dict)['label']:4s} around {[s](https://docs.python.org/3/builtins/stdtypes.html#dict)['center']:+.2f} "
        f"(relevance {[s](https://docs.python.org/3/builtins/stdtypes.html#dict)['relevance']:.2f})"
    )
print("   two of the rules:")
for [rule](https://docs.python.org/3/builtins/stdtypes.html#str) in [view.rules](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel.rules)(["x1", "x2"], digits=2)[:2]:
    print("    ", [rule](https://docs.python.org/3/builtins/stdtypes.html#str))

```

**Total running time of the script:** (0 minutes 1.687 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
