# 5 Models that find their own structure

> The hinges of a tree or of a sum use every input. With many inputs, some of them irrelevant, this wastes parameters and hides the structure.

Source: https://complexsystemsintelligence.github.io/hingekit/book/05-models-that-find-their-own.html

## Chapter 5
Models that find their own structure

The hinges of a tree or of a sum use every input. With many inputs, some of them irrelevant, this wastes parameters and hides the structure. The models of this chapter build themselves from one-input hinges and decide which inputs and which interactions to use: adaptive hinging hyperplanes and their fast Lasso variant, and the EHH network. Two further models take different routes to structure: PARC partitions the input space by a piecewise-linear separator, and boosting stacks many small trees.

### 5.1 Adaptive hinging hyperplanes

The adaptive hinging hyperplane model of Xu, Huang and Wang [[17]] builds its basis functions from one-input hinges, max ⁡(0,xj−c) and max ⁡(0,c−xj), and combines them by taking minima,

| B(x)=min⁡(max⁡(0,±(xj1−c1)),…⁡,max⁡(0,±(xjq−cq))). | (5.1) |
|---|---|

The model is a weighted sum of such functions, ŷ=β0+∑ ⁡iβiBi(x). The construction follows Friedman’s adaptive regression splines [[18]] with the minimum in place of the product, so that the model stays piecewise linear and continuous. A basis function with one factor is a bend along one input. A function with two factors is non-zero only where both of its hinges are, and expresses an interaction.

![Algorithm](https://complexsystemsintelligence.github.io/hingekit/book/main_web9x.svg)

Algorithm [5.1] has two passes. The forward pass is greedy and deliberately builds too large a model; the candidates are scored by projecting them on the residual, so that no model is refitted for a trial. The backward pass removes terms and keeps the model with the smallest generalised cross-validation score, GCV=(SSE∕N)∕(1−C∕N)2, in which the effective number of parameters C charges a penalty (three by default) for every knot.

The result is an additive model that states which inputs it uses and how. On Friedman’s benchmark function, which has ten inputs of which five matter, the model selects 17 terms that involve the inputs 1, 2, 3, 4, 5 and no others, with an error of 0.506 against the noise-free function.

![Figure 5.1](https://complexsystemsintelligence.github.io/hingekit/book/figures/adaptive_terms.png)

Figure 5.1. The adaptive model on Friedman’s function. The first three panels compare the one-input terms of the model with the true terms of the generating function; the fourth shows the importance of the ten inputs, of which the last five are noise.

Figure [5.1] plots the one-input terms against the truth. The quadratic term of the third input is approximated by a few linear pieces, and the linear terms of the fourth and fifth are recovered as lines.

```
ahh = hk.[AdaptiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html)(max_terms=21, max_degree=2, n_knots=10).fit(X, y)
ahh.selected_features_, ahh.feature_importances_
print(ahh.describe(feature_names))     # the model as a formula
ahh.anova_table(X)                     # share of the variance by group of inputs
ahh.component(X, (2,))                 # the term of the third input alone
ahh.basis_matrix(X)                    # the basis functions evaluated at X
```

A small model prints as a short formula; (x - c)+ stands for max ⁡(0,x−c):

```
y = +0.582
    -0.801 * (x - 2.65)+
    +1.82 * (x - 4.98)+
```

The backward pass refits the model once per term and step, which becomes slow when the forward pass was allowed many terms. With pruning="lasso" it is replaced by a single Lasso path [[19]] over the candidate terms: every support along the path is refitted by least squares and scored by the same GCV. On Friedman’s function with up to 31 terms the stepwise variant reaches an error of 0.302 in 0.59 s and the Lasso variant 0.287 in 0.5 s. At this size the two are close in both respects; the Lasso path is the safer choice when the forward pass is allowed many more terms.

### 5.2 EHH networks

The efficient hinging hyperplanes network of Xu and co-authors [[20]] arranges the same building blocks as a network with two kinds of nodes. A source node is a one-input hinge max ⁡(0,xj−β) with its knot β at a quantile of input j. An intermediate node is the minimum of source nodes of different inputs. The output is a sparse linear combination of the nodes. Where the adaptive model grows its terms one by one, the network generates many candidate nodes at once and lets a sparse regression choose.

![Algorithm](https://complexsystemsintelligence.github.io/hingekit/book/main_web10x.svg)

The two stages of algorithm [5.2] matter. Intermediate nodes drawn among all inputs are mostly interactions with irrelevant inputs, and they crowd out the useful ones. The first stage finds the inputs that matter, and includes a few interactions so that an input that acts only through an interaction is not missed. The second stage then spends the candidates on the relevant inputs.

```
ehh = hk.[EHHRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.EHHRegressor.html)(n_knots=8, n_intermediate=400, max_degree=2, random_state=0).fit(X, y)
ehh.nodes_          # selected nodes: tuples of (input, knot) pairs
ehh.anova_table(feature_names)
```

On Friedman’s function the network keeps 29 nodes on the inputs 1, 2, 3, 4, 5, in 9 groups, and reaches an error of 0.31. Its table of nodes shows the structure of the generating function: 16 of the nodes are interactions of the first two inputs, which the function couples through sin ⁡(πx1x2), and the third input, which enters as a parabola, has the most one-input nodes. On the sine product, a pure interaction with no one-input effect, the network reaches 0.09, the smallest error of all the models in the book on this surface.

### 5.3 PARC: a partition by a piecewise-linear separator

Bemporad’s PARC [[21]] takes the classical route to piecewise-affine models: cluster the samples, fit a plane in every cluster, and find the boundaries between the clusters. Its boundaries are themselves a hinge construction. With one score ωjTx+γj per region, region j is where its score is the largest of all,

| region(x)=arg⁡max⁡j(ωjTx+γj),ŷ(x)=xeT𝜃region(x), | (5.2) |
|---|---|

so the regions are the polyhedral cells of a max-affine function. The algorithm alternates between the planes, the separator and the assignment of the samples (algorithm [5.3]).

![Algorithm](https://complexsystemsintelligence.github.io/hingekit/book/main_web11x.svg)

The cost in the third step balances two wishes: a sample should be in the cluster whose plane fits it, and it should be on the correct side of the separator. The start deserves a remark. Clustering the inputs, or the inputs with the output, often puts the two sides of a bend in one cluster, from which the alternation does not recover. Fitting a small local plane through every sample and its neighbours and clustering these planes, an idea from the identification of piecewise-affine systems [[22]], separates the sides from the start, since samples on the same linear piece have the same local plane.

![Figure 5.2](https://complexsystemsintelligence.github.io/hingekit/book/figures/structure_parc.png)

Figure 5.2. PARC with eight regions on the sine-product surface. Left: the regions of the separator with a quarter of the samples. Right: the fitted surface; it is linear inside a region and may jump at a boundary.

```
parc = hk.[PARCRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.PARCRegressor.html)(n_regions=8, sigma=1.0, random_state=0).fit(X, y)
parc.planes_, parc.separator_      # local models and scores, one row per region
parc.apply(X_new)                  # the region of every row
```

Figure [5.2] shows the result on the sine product. The error falls from 0.837 with four regions to 0.402 with eight and 0.258 with twelve. The model differs from the others in one respect that the right panel makes visible: the planes of neighbouring regions are fitted separately and need not meet, so the surface can jump at a boundary. For regression this is a drawback against a sum of hinges with the same number of regions. The strength of PARC is the explicit partition, which is what hybrid-system identification and the predictive control of such systems need.

### 5.4 Boosted hinge trees

The last model gives up the small model for accuracy. A boosted ensemble fits a shallow hinge tree to the data, then another to the residual of the first, and so on, each stage scaled by a learning rate ν:

| F0=ȳ,Ft(x)=Ft−1(x)+νTt(x),Ttfitted to y−Ft−1(x). | (5.3) |
|---|---|

A sum of piecewise-linear functions is piecewise linear, so the ensemble is still a member of the family; in practice it has too many regions to be listed. The stages are fitted with the fast Newton form of the hinge search. With subsample below one, each stage sees a random part of the data, and with n_iter_no_change the boosting stops when the training error no longer improves.

```
boost = hk.[HingeBoostingRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ensemble.HingeBoostingRegressor.html)(n_estimators=100, learning_rate=0.1, max_depth=1,
                                  subsample=0.8, random_state=0).fit(X, y)
errors = [hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(y_test, p) for p in boost.staged_predict(X_test)]   # error after each stage
```

The method staged_predict returns the prediction after every stage, which shows how many stages are needed without refitting.

### 5.5 The regression models side by side

Two synthetic problems show how the models of this and the previous two chapters differ. Each model is fitted once, and table [5.1] reports its error against the noise-free function. Friedman’s function is additive with one interaction; the sine product, y=3sin ⁡(x1)sin ⁡(x2) on the square [−3,3]2, is a pure interaction with four hills and valleys and is one of the synthetic sets of our original study [[1]]. The cross-validated comparison of all models is in chapter [13].

Table 5.1. Test error (RMSE against the noise-free function) of regression models fitted once.

| Model | Friedman | Sine product | What the result is |
|---|---|---|---|
| Linear regression | 2.42 | 1.57 | one plane |
| Hinge tree, depth 3 | 0.64 | 0.46 | up to 16 local models |
| Sum of 8 hinges | 0.55 | 0.55 | continuous, 8 units |
| Difference of convex, 6 + 6 | 0.53 | 1.04 | two convex parts |
| Adaptive hinges | 0.51 | 0.42 | terms by input |
| EHH network | 0.31 | 0.09 | nodes by input |
| Boosted hinge trees, 100 | 0.46 | 0.15 | ensemble |

The table carries three lessons. Every hinge model reduces the error of the linear model several-fold on Friedman’s function with a handful of pieces. The structure of the problem decides the ranking among them: the models built from one-input hinges do best where few inputs matter, and the difference-of-convex model does poorly on the sine product, whose convex and concave parts are both large and cancel. And the EHH network is the most accurate model on both problems while remaining a model that can be printed term by term.

### 5.6 Worked example: selecting inputs and interactions on Friedman’s function

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/hingekit/blob/gh-pages/notebooks/auto_examples/book/ch05_structure.ipynb)[This example in the gallery, with its notebook and script: `ch05_structure.py`](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch05_structure.html)

Friedman’s function has ten inputs, of which five matter: y=10sin ⁡(πx1x2)+20(x3−0.5)2+10x4+5x5. The example applies the structure-finding models of chapter [5] to it and reads the structure they find. PARC and boosting follow on a second data set.

The example is the script examples/book/ch05_structure.py of the repository; the [example gallery of the documentation](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch05_structure.html) shows it with its outputs and offers it as a notebook.

#### 5.6.1 The adaptive model and its decomposition

[AdaptiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html) is fitted to 1500 samples with noise of unit standard deviation. Its attributes list the inputs it uses and their importances. anova_table groups the terms by the inputs they involve and reports how much each group contributes to the spread of the prediction. The model uses the five relevant inputs and none of the five noise inputs, and its only interaction is the one between the first two inputs, which the function couples through a product.

```
import time

import numpy as np
from sklearn.datasets import make_friedman1

import hingekit as hk

X, y = make_friedman1(1500, noise=1.0, random_state=0)
X_test, y_test = make_friedman1(3000, noise=0.0, random_state=1)
names = [f"x{j + 1}" for j in range(10)]

ahh = hk.[AdaptiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html)(max_terms=31).fit(X, y)
print(
    "terms:",
    len(ahh.basis_),
    "  inputs used:",
    [names[j] for j in ahh.selected_features_],
)
print(
    "test RMSE against the noise-free function:",
    round(hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(y_test, ahh.predict(X_test)), 3),
)
print("\ninputs      terms  standard deviation of the component")
for row in ahh.anova_table(X):
    group = " * ".join(names[j] for j in row["features"])
    print(f"{group:10s}  {row[’n_terms’]:5d}  {row[’std’]:.2f}")
print("\nfirst lines of the formula:")
print("\n".join(ahh.describe(names).splitlines()[:5]))
```

```
terms: 23   inputs used: [’x1’, ’x2’, ’x3’, ’x4’, ’x5’]
test RMSE against the noise-free function: 0.302

inputs      terms  standard deviation of the component
x4              2  2.97
x2              3  2.89
x1              2  2.69
x1 * x2        10  1.76
x5              1  1.50
x3              4  1.48

first lines of the formula:
y = +4.39
    +10.2 * (x4 - 0.167)+
    -8.83 * (0.167 - x4)+
    -13.4 * (0.628 - x1)+
    -11.3 * (0.508 - x2)+
```

The components of the model can be drawn one by one. component(X, (j,)) evaluates the sum of the terms that involve input j alone; plotted against that input it is the model’s estimate of the one-input effect.

```
import matplotlib.pyplot as plt

from hingekit import plotting

true_effect = {
    2: lambda v: 20 * (v - 0.5) ** 2,
    3: lambda v: 10 * v,
    4: lambda v: 5 * v,
}
grid = np.linspace(0, 1, 200)
with plotting.[style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html)():
    fig, axes = plt.subplots(
        1, 3, figsize=(7.2, 2.4), layout="constrained"
    )
    for ax, j in zip(axes, (2, 3, 4), strict=True):
        probe = np.full((200, 10), 0.5)
        probe[:, j] = grid
        part = ahh.component(probe, (j,))
        ax.plot(
            grid,
            part - part.mean(),
            color=plotting.COLORS[0],
            label="model",
        )
        ax.plot(
            grid,
            true_effect[j](grid) - true_effect[j](grid).mean(),
            color=plotting.INK,
            linewidth=0.9,
            linestyle=(0, (4, 2)),
            label="true",
        )
        ax.set_xlabel(names[j])
    axes[0].legend(fontsize=7)
```

![Figure 5.3](https://complexsystemsintelligence.github.io/hingekit/book/figures/worked_ch05_1.png)

Figure 5.3. The one-input components of the adaptive model for the third, fourth and fifth input (lines) and the true effects (dashed), both centred.

#### 5.6.2 The parameters of the adaptive model

Four parameters shape the model. max_terms limits the forward pass and has the largest effect: with 11 terms the pass stops before all effects are in, the default of 21 is still short for this function, and 41 terms reach the accuracy the data allow. max_degree=1 forbids interactions: the model is then purely additive and cannot represent the product of the first two inputs. penalty is the charge per knot in the GCV score; between two and four it changes the result very little here. pruning="lasso" replaces the stepwise deletion by one Lasso path and is faster at the same accuracy.

```
print("setting                        terms  test RMSE  time, s")
for label, params in (
    ("default (21 terms, degree 2)", {}),
    ("max_degree=1", {"max_degree": 1}),
    ("max_terms=11", {"max_terms": 11}),
    ("max_terms=41", {"max_terms": 41}),
    ("max_terms=41, penalty=2", {"max_terms": 41, "penalty": 2.0}),
    ("max_terms=41, penalty=4", {"max_terms": 41, "penalty": 4.0}),
    (
        "max_terms=41, pruning=lasso",
        {"max_terms": 41, "pruning": "lasso"},
    ),
):
    start = time.perf_counter()
    model = hk.[AdaptiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html)(**params).fit(X, y)
    seconds = time.perf_counter() - start
    print(
        f"{label:29s}  {len(model.basis_):5d}  {hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(y_test, model.predict(X_test)):9.3f}"
        f"  {seconds:7.2f}"
    )
```

```
setting                        terms  test RMSE  time, s
default (21 terms, degree 2)      17      0.506     0.21
max_degree=1                      15      1.348     0.06
max_terms=11                       9      1.562     0.06
max_terms=41                      30      0.312     1.09
max_terms=41, penalty=2           30      0.312     1.10
max_terms=41, penalty=4           28      0.310     1.08
max_terms=41, pruning=lasso       37      0.316     0.76
```

#### 5.6.3 The EHH network

The network reaches a similar accuracy with a different search: candidate nodes are generated in bulk and a sparse regression selects among them. Its anova_table counts the selected nodes by the inputs they use. The number of knots per input sets the resolution of the one-input hinges, and the number of candidate intermediate nodes sets how thoroughly the interactions are searched. The table shows that both have a best range. With 100 candidates the interaction of the first two inputs is covered too thinly. With four knots the hinges are too coarse, and with twelve knots and 800 candidates there are so many nodes to choose from that some on the noise inputs are selected; in both cases the error is higher than with the defaults.

```
print("knots  candidates  nodes  inputs used     test RMSE")
for knots, candidates in ((4, 400), (8, 100), (8, 400), (12, 800)):
    ehh = hk.[EHHRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.EHHRegressor.html)(
        n_knots=knots, n_intermediate=candidates, random_state=0
    ).fit(X, y)
    used = ",".join(str(j + 1) for j in ehh.selected_features_)
    print(
        f"{knots:5d}  {candidates:10d}  {len(ehh.nodes_):5d}  {used:14s}  "
        f"{hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(y_test, ehh.predict(X_test)):.3f}"
    )
ehh = hk.[EHHRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.EHHRegressor.html)(random_state=0).fit(X, y)
print("\nnodes of the default network by inputs:")
print(
    "  ".join(
        f"{row[’inputs’]}: {row[’n_nodes’]}"
        for row in ehh.anova_table(names)
    )
)
```

```
knots  candidates  nodes  inputs used     test RMSE
    4         400     24  1,2,3,4,5,7,8,10  0.475
    8         100     21  1,2,3,4,5       0.721
    8         400     29  1,2,3,4,5       0.310
   12         800     39  1,2,3,4,5,6,8,9,10  0.512

nodes of the default network by inputs:
x1: 1  x2: 1  x3: 4  x4: 1  x5: 1  x1 * x2: 16  x1 * x3: 2  x2 * x3: 2  x3 * x5: 1
```

#### 5.6.4 PARC: regions and the separation weight

PARC is tried on the sine-product surface. More regions reduce the error. The weight sigma balances the fit against the separability of the clusters. With zero the samples are assigned by the fit alone; the clusters then overlap in the input space, the separator cannot reproduce them, and the error on new data is clearly higher. Between one and ten the result hardly changes, and the larger weight converges in fewer iterations.

```
from hingekit.datasets import make_sine_product

X2, y2 = make_sine_product(2000, noise=0.1, random_state=0)
X2_test, y2_test = make_sine_product(3000, random_state=1)
print("regions  sigma  regions kept  iterations  test RMSE")
for regions, sigma in (
    (4, 1.0),
    (8, 0.0),
    (8, 1.0),
    (8, 10.0),
    (12, 1.0),
):
    parc = hk.[PARCRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.PARCRegressor.html)(regions, sigma=sigma, random_state=0).fit(
        X2, y2
    )
    print(
        f"{regions:7d}  {sigma:5.1f}  {parc.n_regions_:12d}  {parc.n_iter_:10d}  "
        f"{hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(y2_test, parc.predict(X2_test)):.3f}"
    )
```

```
regions  sigma  regions kept  iterations  test RMSE
      4    1.0             4          15  0.837
      8    0.0             8          30  0.580
      8    1.0             8          14  0.402
      8   10.0             8           5  0.408
     12    1.0            12          30  0.258
```

#### 5.6.5 Boosting: stages and the learning rate

staged_predict returns the prediction after every stage of a boosted ensemble, so one fit shows how the error develops. With a learning rate of 0.3 the error falls about three times as fast as with 0.1, and it is still ahead after 120 stages; the smaller rate needs more stages for the same error. Both curves are still falling at the end, so the number of stages, not the rate, limits the accuracy here.

```
curves = {}
for rate in (0.1, 0.3):
    boost = hk.[HingeBoostingRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ensemble.HingeBoostingRegressor.html)(
        n_estimators=120,
        learning_rate=rate,
        max_depth=1,
        random_state=0,
    ).fit(X2, y2)
    curves[rate] = [
        hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(y2_test, p) for p in boost.staged_predict(X2_test)
    ]
print("stage    rate 0.1   rate 0.3")
for stage in (5, 10, 20, 40, 80, 120):
    print(
        f"{stage:5d}    {curves[0.1][stage - 1]:.3f}      {curves[0.3][stage - 1]:.3f}"
    )
with plotting.[style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html)():
    fig, ax = plt.subplots(figsize=(4.8, 2.8), layout="constrained")
    for rate, colour in zip(
        (0.1, 0.3), plotting.COLORS[:2], strict=True
    ):
        ax.plot(
            np.arange(1, 121),
            curves[rate],
            color=colour,
            label=f"learning rate {rate}",
        )
    ax.set_xlabel("number of stages")
    ax.set_ylabel("test RMSE")
    ax.set_yscale("log")
    ax.legend()
```

```
stage    rate 0.1   rate 0.3
    5    1.150      0.643
   10    0.881      0.373
   20    0.544      0.208
   40    0.268      0.136
   80    0.171      0.083
  120    0.132      0.073
```

![Figure 5.4](https://complexsystemsintelligence.github.io/hingekit/book/figures/worked_ch05_2.png)

Figure 5.4. Test error of boosted hinge trees on the sine product after each stage, for two learning rates.
