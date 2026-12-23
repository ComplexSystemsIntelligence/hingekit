# 8 Reading and questioning a fitted model

> A fitted hinge model is a finite list of regions with one linear model in each. This chapter turns that fact into tools. It lists the regions and uses the list to answer questions exactly;

Source: https://complexsystemsintelligence.github.io/hingekit/book/08-reading-and-questioning-a-fitted.html

## Chapter 8
Reading and questioning a fitted model

A fitted hinge model is a finite list of regions with one linear model in each. This chapter turns that fact into tools. It lists the regions and uses the list to answer questions exactly; it measures how the output responds to each input, region by region; and it ranks the hinges by what they contribute, and removes or merges the ones that add little.

### 8.1 The regions of a model

Every model of the package answers one question through the method local_models: which plane is in force at this point? The answer changes only when the point crosses a hinge. The input space is therefore divided into convex polyhedra, and inside each of them the model is one plane. For a tree they are the two sides of the hinge of every leaf. For a sum of K hinges they are the cells into which K hyperplanes cut the space; there can be many more than K of them, though far fewer than 2K in a low-dimensional space.

The function [linear_regions](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.linear_regions.html) lists the regions that intersect a box, each with the inequalities that bound it, its plane, and the number of samples it holds. The running example of the chapter is the function y= sin ⁡(x1)x2 on the square [−2,2]2, fitted from 800 noisy samples by a sum of eight hinges.

```
box = [[-2, 2], [-2, 2]]
model = hk.[AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html)(8, random_state=0).fit(X, y)
regions = hk.[linear_regions](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.linear_regions.html)(model, X, bounds=box)
hk.analysis.[region_table](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.region_table.html)(regions, ["x1", "x2"])
```

```
{’region’: (1,1,1,1,1,1,1,1), ’n_samples’: 5, ’x1’: -0.385, ’x2’: -0.538, ’intercept’: -0.040}
{’region’: (1,1,1,0,1,1,1,1), ’n_samples’: 5, ’x1’:  0.613, ’x2’:  0.090, ’intercept’:  0.035}
...
```

![Figure 8.1](https://complexsystemsintelligence.github.io/hingekit/book/figures/reading_regions.png)

Figure 8.1. The regions of a sum of eight hinges fitted toy= sin ⁡(x1)x2. The lines are the hinges and the dots the training samples. The triangles mark the largest and the smallest value of the model on the square, both found exactly.

The eight hinges cut the square into 28 regions, of which the data visit 27 (fig. [8.1]). A region without samples deserves attention: its plane is determined entirely by the regions around it, and nothing in the data has tested it.

### 8.2 Exact answers from the region list

Questions about a black-box model are answered by sampling, and the answer is as good as the sample. With the region list the same questions have exact answers, because on each region the model is linear and the region is a polyhedron.

The largest value of a linear function on a polyhedron is found by a linear programme, so the largest value of the model on a box is the best of one linear programme per region. If region r is the polyhedron Arx≤br and the model is ŷ(x)=crTx+cr,0 on it, then

| max⁡x∈boxŷ(x)=max⁡r{max⁡xcrTx+cr,0subject toArx≤br,l≤x≤u}, | (8.1) |
|---|---|

and the minimum follows in the same way. The number of programmes is the number of regions, so the method suits models with up to a few hundred regions; for larger sums of hinges the mixed-integer form of section [12.4] finds the same optimum without listing them. The other exact answers need no optimisation at all. The gradient of the model is constant on a region, so its largest norm over the list, max ⁡r ‖cr‖, bounds the change of the output per unit change of the inputs, and the model increases in input i everywhere if the i-th element of every cr is non-negative. For the example, hk.[extrema](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.extrema.html)(model, box) returns a maximum of 1.96 at the corner (-2.0, -2.0); the true function reaches 2sin ⁡2≈1.82 there. The steepest slope of the model anywhere in the box, its Lipschitz constant, is the largest coefficient norm among the regions, here 2.24. Whether the model is monotone in an input is a check of one sign per region:

```
hk.[verify_monotone](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.verify_monotone.html)(model, feature=1, bounds=[[0.5, 2], [-2, 2]])
```

```
{’local’: True, ’worst_coefficient’: 0.149, ’global’: True, ’largest_violation’: 0.0}
```

For x1 between 0.5 and 2 the true function increases in x2, and the check confirms that every local model of the fitted one does as well. This is a proof about the model on the whole box, not an observation on a sample.

The same list measures the one defect of a tree. A tree of depth three on this problem has 16 linear regions, and [continuity_gaps](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.continuity_gaps.html) finds that its prediction jumps by up to 0.36 across the boundaries of its inner nodes. Chapter [9] removes these jumps.

Functions of hingekit.analysis

linear_regions(model, X=None, bounds=None): list of [Region](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.Region.html) objects with the fields A, b (the polyhedron Ax≤b), coef, intercept, label, n_samples and the method contains. For a sum of up to 14 hinges and a box, all regions that meet the box are enumerated; otherwise the regions that the data visit. region_table(regions, feature_names): the same as rows of a table. region_ids(model, X): a label of the region of every sample. extrema(model, bounds): exact minimum and maximum on a box with their locations. lipschitz_constant(regions): the largest coefficient norm. continuity_gaps(model, X): the jumps of a tree at the boundaries of its inner nodes. verify_monotone(model, feature, increasing=True, bounds=...): sign check of a coefficient in every region.

### 8.3 Sensitivities and the importance of the inputs

The coefficient of an input in a local model is the sensitivity of the output to that input at that point. Over a data set these coefficients form a distribution, and its summary is more informative than a single importance score. The function [local_sensitivity](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.local_sensitivity.html) returns, for every input, the mean, the smallest and the largest local coefficient over the data, and the share of samples at which the coefficient is positive. An input whose coefficient changes sign across the regions has a non-monotone effect, which a global score would hide. The function [feature_importance](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.feature_importance.html) condenses the same information into one number per input: the local coefficient times the standard deviation of the input is the change of the output that a typical change of the input causes at that point; the importance is the root mean square of this quantity over the data, normalised so that the importances sum to one.

```
hk.interpret.[local_sensitivity](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.local_sensitivity.html)(model, X)   # mean, min, max, share of positive coefficients
hk.[feature_importance](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.feature_importance.html)(model, X)            # one number per input, summing to one
```

Both functions work on every model that has local_models, including the adaptive model, the EHH network and PARC.

### 8.4 Which hinges matter

Not all hinges of a model contribute equally. In our earlier work on sigmoid networks we ranked hidden neurons by orthogonal least squares [[2], [25]]; the method applies to hinges unchanged. With the hinges fixed, the model is linear in the output weights, and its regressors are the hinge outputs. Orthogonal least squares [[26]] orders the regressors so that each explains as much of the remaining output variance as possible. With the regressors orthogonalised in that order into q1,q2,…, the share of the output variance explained by the i-th is the error reduction ratio

| erri=(qiTy)2(qiTqi)(yTy). | (8.2) |
|---|---|

The function [rank_hinges](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.rank_hinges.html) applies this to the hinges of a model; the underlying routines [forward_selection](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ols.forward_selection.html) and [error_reduction_ratios](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ols.error_reduction_ratios.html) of hingekit.ols accept any matrix of regressors.

![Figure 8.2](https://complexsystemsintelligence.github.io/hingekit/book/figures/reading_ranking.png)

Figure 8.2. Left: the error reduction ratios of the eight hinges in the order of their selection. Right: a map of the hinges, in which two hinges lie close when they divide the data in a similar way.

In the example the two leading hinges explain 93 per cent of the variance that the hinges explain together (fig. [8.2], left). The ranking supports a direct trade between size and accuracy. The function [prune_hinges](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.prune_hinges.html) keeps the leading hinges and refits the output weights; table [8.1] shows what each reduction costs. A model with two hinges fits in three lines of text:

```
y = +0.159*x1 +1.01*x2 -0.385
    + max(0, -1.46*x1 -1.32*x2 +0.323)
    + min(0, +1.28*x1 -0.567*x2 -0.0692)
```

Table 8.1. Test error of the model after pruning to the leading hinges.

| Hinges kept | 8 | 6 | 4 | 2 |
|---|---|---|---|---|
| RMSE | 0.04 | 0.088 | 0.132 | 0.235 |

A second source of redundancy is similarity. Two hinges that divide the data in nearly the same way do nearly the same work. For fuzzy sets this is measured by the Jaccard index of the membership functions, the basis of rule-base simplification [[27]]; for hinges we compare the sets of samples on their active sides, Sij=|Ai∩Aj|∕|Ai∪Aj|, computed by [hinge_similarity](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.hinge_similarity.html). The function [merge_hinges](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.merge_hinges.html) joins pairs above a threshold and refits; in the example two pairs exceed a similarity of 0.8. The matrix of similarities also gives a picture. Classical multidimensional scaling places the hinges on a plane so that distances reflect dissimilarity (fig. [8.2], right); the two coordinates reproduce 89 per cent of the structure. Hinges that fall on top of each other are candidates for merging, and isolated ones do work that no other does.

### 8.5 Worked example: questioning a fitted model: regions, exact answers and the hinges that matter

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/hingekit/blob/gh-pages/notebooks/auto_examples/book/ch08_reading.ipynb)[This example in the gallery, with its notebook and script: `ch08_reading.py`](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html)

A sum of eight hinges is fitted to y= sin ⁡(x1)x2 and then examined with the tools of chapter [8]: its regions are listed, its extrema and its monotonicity are settled exactly, its sensitivities are summarised, and its hinges are ranked, pruned and merged.

The example is the script examples/book/ch08_reading.py of the repository; the [example gallery of the documentation](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html) shows it with its outputs and offers it as a notebook.

#### 8.5.1 The list of regions

[linear_regions](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.linear_regions.html) returns one [Region](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.Region.html) per linear piece that meets the box: the inequalities A x <= b of its polyhedron, the plane coef, intercept that holds in it, a label (the pattern of active hinges) and the number of samples inside. The listing shows the four regions with the most samples, and counts the regions that no sample has visited: their planes are pure extrapolation from the neighbours.

```
import numpy as np

import hingekit as hk

rng = np.random.default_rng(0)
f = lambda Z: np.sin(Z[:, 0]) * Z[:, 1]
X = rng.uniform(-2, 2, (800, 2))
y = f(X) + 0.05 * rng.normal(size=800)
box = [[-2, 2], [-2, 2]]
model = hk.[AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html)(8, random_state=0).fit(X, y)

regions = hk.[linear_regions](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.linear_regions.html)(model, X, bounds=box)
print(
    len(regions),
    "regions in the box;",
    sum(r.n_samples == 0 for r in regions),
    "without samples",
)
print("samples   plane (x1, x2, 1)            active hinges")
for r in sorted(regions, key=lambda r: -r.n_samples)[:4]:
    print(
        f"{r.n_samples:7d}   {r.coef[0]:+.2f} {r.coef[1]:+.2f} {r.intercept:+.2f}          {r.label}"
    )
first = max(regions, key=lambda r: r.n_samples)
inside = X[first.contains(X)]
print(
    f"the largest region: A has shape {first.A.shape}; contains() finds {len(inside)} samples in it"
)
```

```
28 regions in the box; 1 without samples
samples   plane (x1, x2, 1)            active hinges
    176   -0.02 +0.97 +0.03          (1, 1, 1, 0, 0, 0, 0, 0)
    158   -0.01 -0.98 -0.01          (0, 0, 0, 1, 1, 1, 1, 1)
     50   +0.72 +0.68 -0.49          (1, 1, 1, 0, 0, 1, 0, 0)
     47   -0.83 -0.63 -0.51          (0, 1, 0, 1, 1, 1, 1, 1)
the largest region: A has shape (8, 2); contains() finds 176 samples in it
```

#### 8.5.2 Exact extrema against sampling

The usual way to find the largest value of a model is to evaluate it at many random points. On a piecewise-linear model the answer can be computed: one linear programme per region. The listing compares the two. Sampling approaches the exact value from below and never certifies it; the exact method returns the value, the point, and with it a guarantee. The Lipschitz constant, the steepest slope of the model anywhere in the box, is read from the same list; it is a little above that of the true function, because a few small regions near the corners have steep planes.

```
exact = hk.[extrema](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.extrema.html)(model, box)
print(
    f"exact maximum {exact[’max’]:.4f} at {np.round(exact[’argmax’], 3)}"
    f"   exact minimum {exact[’min’]:.4f} at {np.round(exact[’argmin’], 3)}"
)
for n in (100, 10_000, 1_000_000):
    sample = rng.uniform(-2, 2, (n, 2))
    print(
        f"largest of {n:9,d} random evaluations: {model.predict(sample).max():.4f}"
    )
print(
    f"Lipschitz constant on the box: {hk.[lipschitz_constant](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.lipschitz_constant.html)(regions):.3f}"
    "   (true function: 2.000, at x1 = 0 and x2 = 2)"
)
```

```
exact maximum 1.9596 at [-2. -2.]   exact minimum -2.0551 at [-1.7  2. ]
largest of       100 random evaluations: 1.6456
largest of    10,000 random evaluations: 1.9592
largest of 1,000,000 random evaluations: 1.9593
Lipschitz constant on the box: 2.237   (true function: 2.000, at x1 = 0 and x2 = 2)
```

#### 8.5.3 A proof of monotonicity, and a counterexample

The true function increases in x2 where sin ⁡(x1)>0. [verify_monotone](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.verify_monotone.html) checks the sign of the coefficient in every region of a box. On the right half of the square the model is proven monotone. On the whole square it is not, and the report gives the most negative coefficient, which is the size of the violation.

```
for label, bounds in (
    ("x1 in [0.5, 2]", [[0.5, 2], [-2, 2]]),
    ("whole square", box),
):
    report = hk.[verify_monotone](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.verify_monotone.html)(model, feature=1, bounds=bounds)
    print(
        f"{label:15s} increasing in x2: {report[’local’]!s:5}  smallest coefficient "
        f"{report[’worst_coefficient’]:+.3f}"
    )
```

```
x1 in [0.5, 2]  increasing in x2: True   smallest coefficient +0.149
whole square    increasing in x2: False  smallest coefficient -1.373
```

#### 8.5.4 Sensitivities

The local coefficient of an input is the sensitivity of the output at that point. [local_sensitivity](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.local_sensitivity.html) summarises its distribution over the data. Both inputs have a mean sensitivity near zero and a wide range with both signs: their effect reverses across the square, which a single importance number would hide. [feature_importance](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.feature_importance.html) gives that number for completeness.

```
sens = hk.[local_sensitivity](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.local_sensitivity.html)(model, X)
print("input   mean     min     max    share positive")
for j, name in enumerate(("x1", "x2")):
    print(
        f"{name:5s}  {sens[’mean’][j]:+.2f}   {sens[’min’][j]:+.2f}   {sens[’max’][j]:+.2f}"
        f"   {sens[’share_positive’][j]:.2f}"
    )
print("importance:", np.round(hk.[feature_importance](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.feature_importance.html)(model, X), 2))
```

```
input   mean     min     max    share positive
x1     +0.00   -2.24   +2.21   0.30
x2     +0.05   -1.37   +1.21   0.54
importance: [0.49 0.51]
```

#### 8.5.5 Ranking, pruning and merging the hinges

[rank_hinges](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.rank_hinges.html) orders the hinges by the share of the output variance each explains once the earlier ones are in the model. [prune_hinges](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.prune_hinges.html) keeps the leading ones and refits the weights. The two leading hinges explain more than nine tenths of the variance, and the model built from them alone has the right shape. The table shows that accuracy is another matter: every reduction costs, and going from eight hinges to six doubles the test error. The ranking tells which hinges carry the shape of the model; the table tells what a smaller model costs. [merge_hinges](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.merge_hinges.html) removes near-duplicates by similarity instead of by contribution.

```
import matplotlib.pyplot as plt

from hingekit import plotting

X_test = rng.uniform(-2, 2, (4000, 2))
ranking = hk.[rank_hinges](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.rank_hinges.html)(model, X, y)
print(
    "order of the hinges:",
    ranking.order,
    "  error reduction ratios:",
    np.round(ranking.err, 3),
)
print("\nhinges kept  test RMSE")
for keep in (8, 6, 4, 3, 2):
    small = hk.[prune_hinges](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.prune_hinges.html)(model, X, y, n_keep=keep)
    print(
        f"{keep:11d}  {hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(f(X_test), small.predict(X_test)):.3f}"
    )
merged, pairs = hk.[merge_hinges](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.merge_hinges.html)(model, X, y, threshold=0.8)
joined = ", ".join(
    f"{i} and {j} (similarity {s:.2f})" for i, j, s in pairs
)
print(f"\nmerging at similarity 0.8 joins the hinges {joined}:")
print(
    f"{merged.hinges_.shape[0]} hinges left, test RMSE "
    f"{hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(f(X_test), merged.predict(X_test)):.3f}"
)
with plotting.[style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html)():
    fig, ax = plt.subplots(figsize=(4.6, 2.7), layout="constrained")
    plotting.[plot_error_reduction](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_error_reduction.html)(ranking, ax=ax)
```

```
order of the hinges: [4 6 3 7 2 1 5 0]   error reduction ratios: [0.71 0.22 0.04 0.01 0.01 0 ...

hinges kept  test RMSE
          8  0.041
          6  0.087
          4  0.130
          3  0.152
          2  0.237

merging at similarity 0.8 joins the hinges 0 and 3 (similarity 0.87), 1 and 6 (similarity 0.82):
6 hinges left, test RMSE 0.072
```

![Figure 8.3](https://complexsystemsintelligence.github.io/hingekit/book/figures/worked_ch08_1.png)

Figure 8.3. Error reduction ratios of the eight hinges in the order of their selection.

#### 8.5.6 The jumps of a tree

A tree is not continuous across the boundaries of its inner nodes. [continuity_gaps](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.continuity_gaps.html) measures the jump at each such boundary on the samples that lie closest to it. The largest jumps of a depth-three tree on these data are several times its average error. A model that is accurate on average can thus change abruptly between two neighbouring operating points, which is the motivation for the soft tree of chapter [9].

```
tree = hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(3, random_state=0).fit(X, y)
print(
    f"tree: {len(hk.[linear_regions](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.linear_regions.html)(tree))} linear regions, test RMSE "
    f"{hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(f(X_test), tree.predict(X_test)):.3f}"
)
for gap in hk.[continuity_gaps](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.continuity_gaps.html)(tree, X)[:4]:
    print(
        {
            k: (round(v, 3) if isinstance(v, float) else v)
            for k, v in gap.items()
        }
    )
```

```
tree: 16 linear regions, test RMSE 0.046
{’node’: 0, ’max_gap’: 0.36, ’mean_gap’: 0.077}
{’node’: 1, ’max_gap’: 0.177, ’mean_gap’: 0.047}
{’node’: 2, ’max_gap’: 0.256, ’mean_gap’: 0.079}
{’node’: 3, ’max_gap’: 0.198, ’mean_gap’: 0.085}
```

In a nutshell: Tools for a fitted model

[linear_regions](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.linear_regions.html), [extrema](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.extrema.html), [verify_monotone](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.verify_monotone.html), [lipschitz_constant](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.lipschitz_constant.html) and [continuity_gaps](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.continuity_gaps.html) answer questions exactly. [local_sensitivity](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.local_sensitivity.html) and [feature_importance](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.feature_importance.html) summarise the local coefficients. [rank_hinges](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.rank_hinges.html), [prune_hinges](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.prune_hinges.html) and [merge_hinges](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.merge_hinges.html) reduce a model.
