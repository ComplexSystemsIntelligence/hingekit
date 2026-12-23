# 13 Benchmarks and honest limits

> The earlier chapters showed each tool on an example chosen to explain it. This chapter puts the regression models side by side under cross-validation, with a conventional tree, a linear model and a gradient-boosting ensemble as…

Source: https://complexsystemsintelligence.github.io/hingekit/book/13-benchmarks-and-honest-limits.html

## Chapter 13
Benchmarks and honest limits

The earlier chapters showed each tool on an example chosen to explain it. This chapter puts the regression models side by side under cross-validation, with a conventional tree, a linear model and a gradient-boosting ensemble as references, and then states plainly where hinge models are the wrong choice.

### 13.1 The protocol

Three synthetic problems with known ground truth are used, each with 2000 noisy samples, and one real data set. Friedman’s function has ten inputs, five of them irrelevant, and noise of unit standard deviation [[18]]. The sine product, y=3sin ⁡(x1)sin ⁡(x2), and the sinc surface are two-input problems from our original study [[1]]; the first is smooth with four extrema, the second has a single sharp peak. The fourth set is real. The diabetes data that ship with scikit-learn have 442 samples and ten inputs, and a response that is close to linear in them.

Every model is evaluated by five-fold cross-validation on the noisy data, with fixed hyperparameters and without tuning, so the errors include the noise and the comparison favours no model through its settings. The pruned tree is grown to depth four on three quarters of each training fold and pruned on the remaining quarter. The script benchmarks/models.py reproduces the tables, and with --data file.csv --name label it runs the same protocol on any table whose last column is the output.

### 13.2 Accuracy and cost

Table 13.1. Test RMSE, mean (standard deviation) over five folds. The noise level is1.0on Friedman’s function,0.1on the sine product and0.05on the sinc surface.

| Model | Friedman | Sine product | Sinc surface | Diabetes |
|---|---|---|---|---|
| Hinge tree, depth 3 (clustering) | 1.182 (0.045) | 0.326 (0.130) | 0.170 (0.025) | 58.964 (2.416) |
| Hinge tree, depth 3 (Newton) | 1.189 (0.039) | 0.222 (0.007) | 0.199 (0.016) | 65.289 (4.645) |
| Sum of 8 hinges | 1.124 (0.040) | 0.505 (0.154) | 0.133 (0.026) | 56.859 (4.352) |
| Difference of convex, 6 + 6 | 1.131 (0.057) | 0.915 (0.121) | 0.189 (0.022) | 59.978 (5.396) |
| Hinge tree, depth 4, pruned | 1.207 (0.042) | 0.187 (0.006) | 0.199 (0.016) | 56.691 (2.034) |
| Adaptive hinges | 1.086 (0.019) | 0.386 (0.042) | 0.197 (0.017) | 56.715 (2.826) |
| Adaptive hinges, Lasso | 1.041 (0.034) | 0.257 (0.041) | 0.197 (0.017) | 57.033 (1.984) |
| EHH network | 1.133 (0.028) | 0.137 (0.002) | 0.061 (0.002) | 57.991 (2.472) |
| PARC, 8 regions | 1.494 (0.072) | 0.412 (0.009) | 0.165 (0.022) | 65.296 (4.296) |
| Boosted hinge trees, 100 ×depth 1 | 1.080 (0.036) | 0.184 (0.006) | 0.195 (0.017) | 58.418 (2.889) |
| CART | 2.497 (0.076) | 0.261 (0.007) | 0.083 (0.002) | 64.842 (3.439) |
| Linear regression | 2.589 (0.079) | 1.563 (0.034) | 0.199 (0.016) | 54.527 (2.094) |
| Gradient boosting | 1.417 (0.068) | 0.426 (0.022) | 0.099 (0.006) | 57.863 (3.744) |

Table 13.2. Fitting time per fold in seconds on two cores.

| Model | Friedman | Sine product | Sinc surface | Diabetes |
|---|---|---|---|---|
| Hinge tree, depth 3 (clustering) | 1.29 | 0.86 | 1.11 | 0.57 |
| Hinge tree, depth 3 (Newton) | 0.30 | 0.13 | 0.01 | 0.13 |
| Sum of 8 hinges | 2.08 | 1.34 | 0.98 | 1.37 |
| Difference of convex, 6 + 6 | 2.97 | 0.17 | 0.31 | 1.22 |
| Hinge tree, depth 4, pruned | 0.35 | 0.20 | 0.01 | 0.08 |
| Adaptive hinges | 0.24 | 0.06 | 0.00 | 0.05 |
| Adaptive hinges, Lasso | 0.49 | 0.04 | 0.01 | 0.08 |
| EHH network | 0.42 | 0.36 | 0.63 | 1.93 |
| PARC, 8 regions | 0.91 | 1.74 | 0.97 | 0.36 |
| Boosted hinge trees, 100 ×depth 1 | 13.13 | 5.75 | 1.50 | 6.62 |
| CART | 0.01 | 0.00 | 0.00 | 0.00 |
| Linear regression | 0.00 | 0.00 | 0.00 | 0.00 |
| Gradient boosting | 0.29 | 0.08 | 0.08 | 0.06 |

On Friedman’s function every hinge model except PARC comes close to the noise level of 1.0, and all of them are well ahead of the conventional tree and of gradient boosting with default settings (table [13.1]; CART is a conventional regression tree with at least ten samples per leaf). The function is made of smooth terms in few inputs, which a small number of oblique linear pieces approximates well and which axis-parallel constant pieces approximate poorly. The adaptive model in both variants and the boosted trees are the most accurate, and the EHH network and the sum of hinges are close behind. PARC is the weakest hinge model here: eight regions in ten inputs, half of them noise, are too few and too hard to separate.

The sine product separates the models. The EHH network is far ahead: its intermediate nodes are exactly the two-input bumps this surface is made of. The pruned tree, the boosted trees and the Newton-fitted tree follow. The tree fitted by clustering and the sum of hinges have a large spread between folds: on this surface with four extrema the search for hinges has several good and several poor solutions, and a single run may end in either. More restarts cure this at a proportional cost.

The sinc surface is the cautionary case for models with global hinges: its peak is narrow, most of the surface is nearly flat, and a few global hinges cannot isolate a local feature. Several of the hinge models do no better than the linear regression. The EHH network changes the picture. Minima of one-input hinges are local functions, and with them the network has the smallest error of all models, ahead of the conventional tree and of gradient boosting.

The diabetes data are a reminder of the other limit. The response is nearly linear, there are few samples, and the linear regression wins; the best hinge models, which reduce to a few terms, come within a few per cent of it, and the models that insist on bends lose more.

The costs in table [13.2] follow the methods of chapter [2]. The Newton form is several times faster than the clustering. The adaptive model and the EHH network are the cheapest of the hinge models, since their selection is a sequence of linear problems. The boosted ensemble is the most expensive.

### 13.3 Where hinge models are the wrong tool

The results, and our experience with these models, suggest five limits.

Local features. A hinge extends across the whole input space. A relation that is flat almost everywhere with a narrow peak or a step needs many such hinges. Within the family, the models built from minima of one-input hinges are the ones with local basis functions and should be tried first; a step is still better served by an axis-parallel tree.

Many inputs with little structure. The hinge of a tree or of a sum has one coefficient per input. With hundreds of inputs and no selection the hinges are poorly determined. The adaptive model and the EHH network, which select inputs, are then the members of the family worth trying, and tree ensembles are the natural competitors.

Large data and pure accuracy. When the only aim is the smallest prediction error on a large table, boosted ensembles of conventional trees are faster to train and usually at least as accurate. The reason to use a hinge model is that the result is needed for something beyond prediction: reading, checking, linearising, optimising.

Nearly linear data. With few samples and a response that is close to linear, a linear model is hard to beat, and a hinge model should be allowed to reduce to one: prune it, or choose its size by cross-validation.

Local optima. Except for the mixed-integer formulation, every identification method here is a local search. The spread between folds in table [13.1] is the visible sign. Restarts, the tree initialisation of the additive model, and a comparison of methods are the practical safeguards, and the global method is available as a reference on small problems.

### 13.4 Choosing a model

The benchmarks and the limits lead to a short guide. It starts from what the model is for, since the purpose decides more than the data do.

In a nutshell: A short guide

A process model for control or analysis: a hinge tree with constraints, wrapped in [NARXModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html), or a Hammerstein or Wiener model when the structure is known; check the static curve.
A continuous surrogate to optimise over: a sum of hinges, exported with [to_milp](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.to_milp.html).
Many inputs, few of them relevant: the adaptive model or the EHH network, read through their terms.
A local feature or a pure interaction: the EHH network.
An explicit partition for a hybrid system: PARC.
A relation known to be convex: the max-affine model.
A readable classifier with bent boundaries: the additive hinge classifier.
Accuracy first, still piecewise linear: boosted hinge trees.
A step, or hundreds of unstructured inputs: another family of models.

Whatever the choice, the tools of chapters [8], [9], [11] and [12] apply to the result, because they depend only on the model being piecewise linear. That is the idea the package is built on: a model made of a few linear pieces can be understood and used as a whole.
