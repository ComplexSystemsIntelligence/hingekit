# 9 The model as a fuzzy rule base

> Every hinge has a reading in the language of fuzzy systems, and the techniques that were developed to make sigmoid networks and support vector models readable carry over to hinges. This chapter makes the correspondence explicit.

Source: https://complexsystemsintelligence.github.io/hingekit/book/09-the-model-as-a-fuzzy.html

## Chapter 9
The model as a fuzzy rule base

Every hinge has a reading in the language of fuzzy systems, and the techniques that were developed to make sigmoid networks and support vector models readable carry over to hinges. This chapter makes the correspondence explicit. It reads a hinge as two rules with a soft boundary, factorises the oblique boundary into statements about single inputs, compares and maps the gates, and uses the soft boundary to turn a tree with jumps into a continuous model.

### 9.1 A hinge as two fuzzy rules

The starting point is a statement about a single hinge. The statement “plane 1 is in force” is true on one side of the hinge and false on the other. Replace the crisp truth value with a degree,

| μ(x)=11+exp⁡(−κd(x)), | (9.1) |
|---|---|

where d(x) is the signed distance of the point from the hinge and κ a sharpness, and the hinge becomes two rules of a Takagi–Sugeno fuzzy model [[28]]: ifxis on the first side then yis plane 1, if xis on the second side then yis plane 2, combined by the weighted average. As κ grows the degree approaches a step and the fuzzy model approaches the hinge. In this sense every hinge model is the crisp limit of a fuzzy model, and [FuzzyHingeModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html) makes the correspondence explicit. For a tree, built by from_tree, every inner node and every leaf hinge is a gate, and a rule is a path from the root to one plane of a leaf: its degree of fulfilment is the product of the gate memberships along the path. For a sum of hinges, built by from_additive, every hinge is a gate, and its rule switches the hinge’s plane on.

```
view = hk.[FuzzyHingeModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html).from_tree(tree, X, sharpness=50.0)   # or .from_additive(net, X)
view.gate_memberships(X_new)     # (n, gates): degree of being on the first side
view.rule_memberships(X_new)     # (n, rules): degrees of fulfilment, summing to one
view.predict(X_new)              # the blended model
view.local_models(X_new)         # the blended local planes
```

With sharpness=np.inf the memberships are steps and predict reproduces the hinge model exactly.

### 9.2 From an oblique gate to statements about single inputs

The condition “on the first side of an oblique hyperplane” is still not something a person reads easily. Benítez, Castro and Requena showed that a sigmoid of a weighted sum factorises exactly into univariate sigmoid memberships joined by a particular operator, the interactive-or [[29]]; we used the result to extract rules from sigmoid networks and from support vector models [[25], [30]]. Their identity reads

| σ(∑j=1dzj)=σ(z1)∗σ(z2)∗⋯∗σ(zd),a∗b=abab+(1−a)(1−b), | (9.2) |
|---|---|

where σ is the logistic function. The operator ∗ is commutative and associative, has the neutral element 12, and behaves as an “or” above 12 and as an “and” below it. The exponent of the gate in eq. ([9.1]) is a weighted sum of the inputs, κd(x)=∑ ⁡jκwj(xj−cj), once the offset is distributed over the inputs. Applied to this sum, the identity turns a hinge into statements about single inputs: x1is high, x2is low, each with a membership function whose centre is the projection of the data centre onto the hinge. Inputs with a small coefficient in the gate have a flat membership and are dropped from the text (min_relevance).

![Figure 9.1](https://complexsystemsintelligence.github.io/hingekit/book/figures/fuzzy_memberships.png)

Figure 9.1. The one-input membership functions into which the gates of a depth-one tree factorise, drawn by [plot_memberships](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_memberships.html). Each row is a gate, each panel an input; the ticks below the curves are the data.

Figure [9.1] shows the sets for the tree of the running example. A steep curve belongs to an input that decides on which side of the hinge a point lies; a flat one to an input that hardly matters for that gate. The sets are available as numbers through univariate_sets(gate), a list with the centre, the slope, the label (high or low) and the relevance of every input, and set_memberships(gate, X) evaluates them. The module also exposes the building blocks: [sigmoid_membership](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.sigmoid_membership.html), [gaussian_membership](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.gaussian_membership.html), [interactive_or](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.interactive_or.html) and [interactive_or_reduce](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.interactive_or_reduce.html).

```
tree = hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(1, random_state=0).fit(X, y)
view = hk.[FuzzyHingeModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html).from_tree(tree, X)
print("\n".join(view.rules(["x1", "x2"])))
```

```
R1: IF (x1 is high (> -0.009) * x2 is low (< 0.066)) AND (x1 is low (< -0.026) * x2 is low (< -0.097))
    THEN y = -1.24*x1 -0.00873*x2 -0.063
R2: IF (x1 is high (> -0.009) * x2 is low (< 0.066)) AND (x1 is high (> -0.026) * x2 is high (> -0.097))
    THEN y = -0.0419*x1 +0.944*x2 +0.0609
R3: IF (x1 is low (< -0.009) * x2 is high (> 0.066)) AND (x1 is high (> 0.159) * x2 is high (> 0.050))
    THEN y = +1.34*x1 +0.0488*x2 -0.125
R4: IF (x1 is low (< -0.009) * x2 is high (> 0.066)) AND (x1 is low (< 0.159) * x2 is low (< 0.050))
    THEN y = +0.0785*x1 -0.949*x2 +0.125
```

The four rules describe the saddle of sin ⁡(x1)x2 quadrant by quadrant. Where x1 is high and x2 is not low, the output follows x2 with a slope close to one (R2); in the opposite quadrant it follows x2 with a slope close to minus one (R4); in the remaining two it depends on x1. The asterisk in the antecedents stands for the interactive-or. The text is not an approximation of the model. In the crisp limit the rule base and the tree compute the same function.

### 9.3 Similar gates

Seen as fuzzy sets over the data, two gates can be compared by the Jaccard index of their memberships,

| S(A,B)=∑kmin⁡(μA(xk),μB(xk))∑kmax⁡(μA(xk),μB(xk)), | (9.3) |
|---|---|

which is the measure used for simplifying fuzzy rule bases [[27]]. The method gate_similarity(X) returns the matrix, and gate_map(X) places the gates on a plane by classical multidimensional scaling of 1−S; the map of fig. [8.2] was drawn this way. The helper functions [jaccard_similarity](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.jaccard_similarity.html), [gaussian_similarity](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.gaussian_similarity.html) and [merge_similar_values](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.merge_similar_values.html) are the generic versions for sets sampled on a grid.

### 9.4 A tree without jumps

The fuzzy reading also solves a problem. With a finite sharpness, the rules of a tree blend into each other across the boundaries, and the model becomes continuous. The blended model is

| ŷ(x)=∑r=1Rβr(x)xeT𝜃r,βr(x)=∏g∈path(r)μg±(x),∑rβr(x)=1, | (9.4) |
|---|---|

where μg+=μg and μg−=1−μg according to the side the path takes. The sharpness is one number, and it is fitted to the data by a one-dimensional search (fit_sharpness); the planes are then refitted for the blended model by least squares on the regressors βr(x)xe (refit_consequents). This is a new use of an old idea: the smooth transition that fuzzy models have always had, applied to a tree found by hinge identification.

```
view = hk.[FuzzyHingeModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html).from_tree(tree, X).fit_sharpness(X, y)
view.refit_consequents(X, y)
view.predict(X_new)
```

![Figure 9.2](https://complexsystemsintelligence.github.io/hingekit/book/figures/reading_soft_tree.png)

Figure 9.2. Left: a cut through the depth-three tree with crisp and with soft splits. Right: the univariate membership functions extracted from the root hinge.

For the tree of depth three the fitted sharpness is 26. Along the cut of fig. [9.2] the largest step of the crisp tree between neighbouring grid points is 0.12; the soft tree changes by at most 0.001. The test error falls from 0.0463 to 0.0424. The model gains continuity and a little accuracy, and it keeps its rules, since the antecedents of the rule base are the same memberships that do the blending.

### 9.5 Worked example: from a hinge tree to a rule base and a tree without jumps

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/hingekit/blob/gh-pages/notebooks/auto_examples/book/ch09_fuzzy.ipynb)[This example in the gallery, with its notebook and script: `ch09_fuzzy.py`](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch09_fuzzy.html)

The fuzzy view of chapter [9] applied to a tree: the rules and their degrees of fulfilment, the one-input sets behind an oblique gate, the effect of the sharpness, and the comparison of gates in a sum of hinges.

The example is the script examples/book/ch09_fuzzy.py of the repository; the [example gallery of the documentation](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch09_fuzzy.html) shows it with its outputs and offers it as a notebook.

#### 9.5.1 The rule base of a tree

A tree of depth one on y= sin ⁡(x1)x2 has three gates (the root and its two leaf hinges) and four rules, one per plane. rules prints them. rule_memberships gives the degree to which each rule applies at a point; the degrees sum to one. Where a point lies well inside a region, one rule has all the weight; near a hinge, as at the first of the three points, two rules share it and the prediction is a blend of their planes.

```
import numpy as np

import hingekit as hk

rng = np.random.default_rng(0)
f = lambda Z: np.sin(Z[:, 0]) * Z[:, 1]
X = rng.uniform(-2, 2, (800, 2))
y = f(X) + 0.05 * rng.normal(size=800)
X_test = rng.uniform(-2, 2, (4000, 2))

tree = hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(1, random_state=0).fit(X, y)
view = hk.[FuzzyHingeModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html).from_tree(tree, X, sharpness=20.0)
for line in view.rules(["x1", "x2"]):
    print(line[:150])
points = np.array([[1.5, 1.5], [0.0, 1.0], [-1.5, 1.5]])
np.set_printoptions(precision=2, suppress=True)
print(
    "\nrule memberships at three points (rows), rules R1..R4 (columns):"
)
print(view.rule_memberships(points))
print("predictions:", view.predict(points), "  true:", f(points))
```

```
R1: IF (x1 is high (> -0.00912) * x2 is low (< 0.0664)) AND (x1 is low (< -0.0262) * x2 is l ...
R2: IF (x1 is high (> -0.00912) * x2 is low (< 0.0664)) AND (x1 is high (> -0.0262) * x2 is  ...
R3: IF (x1 is low (< -0.00912) * x2 is high (> 0.0664)) AND (x1 is high (> 0.159) * x2 is hi ...
R4: IF (x1 is low (< -0.00912) * x2 is high (> 0.0664)) AND (x1 is low (< 0.159) * x2 is low ...

rule memberships at three points (rows), rules R1..R4 (columns):
[[0.   0.86 0.14 0.  ]
 [0.   0.   1.   0.  ]
 [0.   0.   0.   1.  ]]
predictions: [ 1.49 -0.08 -1.42]   true: [ 1.5  0.  -1.5]
```

#### 9.5.2 One-input sets behind an oblique gate

The gate of the root is a sigmoid of a weighted sum of both inputs. The interactive-or operator factorises it exactly into one sigmoid per input. univariate_sets returns these sets: for each input a centre, a slope, a label and a relevance. The check at the end multiplies the two one-input memberships with the operator and recovers the membership of the gate, to rounding error: the factorisation is an identity, not an approximation.

```
from hingekit import plotting
from hingekit.fuzzy import interactive_or

for item in view.univariate_sets(0):
    print(
        {
            k: (round(v, 3) if isinstance(v, float) else v)
            for k, v in item.items()
        }
    )
sets = view.set_memberships(0, points)
gate = view.gate_memberships(points)[:, 0]
print("one-input memberships:\n", sets)
print(
    "their interactive-or:",
    interactive_or(sets[:, 0], sets[:, 1]),
    "  gate:",
    gate,
)
with plotting.[style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html)():
    plotting.[plot_memberships](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_memberships.html)(view, X, feature_names=["x1", "x2"])
```

```
{’feature’: 0, ’center’: -0.009, ’label’: ’high’, ’slope’: 12.101, ’relevance’: 0.513}
{’feature’: 1, ’center’: 0.066, ’label’: ’low’, ’slope’: -11.492, ’relevance’: 0.487}
one-input memberships:
 [[1.   0.  ]
 [0.53 0.  ]
 [0.   0.  ]]
their interactive-or: [0.86 0.   0.  ]   gate: [0.86 0.   0.  ]
```

![Figure 9.3](https://complexsystemsintelligence.github.io/hingekit/book/figures/worked_ch09_1.png)

Figure 9.3. The one-input sets of the three gates of the tree. Each row is a gate, each panel an input.

#### 9.5.3 The sharpness

The sharpness sets how wide the transition between two rules is. An infinite sharpness reproduces the crisp tree. A small one blends the rules over a wide band and blurs the model. fit_sharpness finds the value that minimises the error, and refit_consequents then re-estimates the planes for the blended model. The table follows a tree of depth three through these steps; the last column is the largest change of the prediction between neighbouring points of a fine grid along a line, which measures the jumps.

```
import matplotlib.pyplot as plt

deep = hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(3, random_state=0).fit(X, y)
line = np.column_stack([np.linspace(-2, 2, 4001), np.full(4001, 0.3)])
print(
    "model                               sharpness  test RMSE  largest step"
)
rows = [
    ("crisp tree", np.inf),
    ("soft, sharpness 3", 3.0),
    ("soft, sharpness 10", 10.0),
]
for label, kappa in rows:
    soft = hk.[FuzzyHingeModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html).from_tree(deep, X, sharpness=kappa)
    print(
        f"{label:34s}  {kappa:9.0f}  {hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(f(X_test), soft.predict(X_test)):9.4f}"
        f"  {np.abs(np.diff(soft.predict(line))).max():12.4f}"
    )
soft = hk.[FuzzyHingeModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html).from_tree(deep, X).fit_sharpness(X, y)
print(
    f"{’soft, fitted sharpness’:34s}  {soft.sharpness:9.0f}  "
    f"{hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(f(X_test), soft.predict(X_test)):9.4f}"
    f"  {np.abs(np.diff(soft.predict(line))).max():12.4f}"
)
soft.refit_consequents(X, y)
print(
    f"{’soft, fitted, planes refitted’:34s}  {soft.sharpness:9.0f}  "
    f"{hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(f(X_test), soft.predict(X_test)):9.4f}"
    f"  {np.abs(np.diff(soft.predict(line))).max():12.4f}"
)
with plotting.[style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html)():
    fig, ax = plt.subplots(figsize=(5.4, 2.9), layout="constrained")
    ax.plot(
        line[:, 0],
        f(line),
        color=plotting.INK,
        linewidth=0.9,
        linestyle=(0, (4, 2)),
        label="true",
    )
    ax.plot(
        line[:, 0],
        deep.predict(line),
        color=plotting.COLORS[1],
        linewidth=1.2,
        label="crisp splits",
    )
    ax.plot(
        line[:, 0],
        soft.predict(line),
        color=plotting.COLORS[0],
        label="soft splits",
    )
    ax.set_xlabel("x1")
    ax.set_ylabel("y")
    ax.legend()
```

```
model                               sharpness  test RMSE  largest step
crisp tree                                inf     0.0463        0.1204
soft, sharpness 3                           3     0.0709        0.0003
soft, sharpness 10                         10     0.0446        0.0006
soft, fitted sharpness                     26     0.0438        0.0008
soft, fitted, planes refitted              26     0.0424        0.0010
```

![Figure 9.4](https://complexsystemsintelligence.github.io/hingekit/book/figures/worked_ch09_2.png)

Figure 9.4. A cut through the depth-three tree alongx2=0.3: crisp splits, and soft splits with the fitted sharpness and refitted planes.

#### 9.5.4 Comparing the gates of a sum of hinges

For a sum of hinges every hinge is a gate. gate_similarity compares the gates as fuzzy sets over the data, and gate_map places them on a plane so that similar gates lie close. Pairs with a similarity near one do nearly the same work and are candidates for merging.

```
net = hk.[AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html)(8, random_state=0).fit(X, y)
gates = hk.[FuzzyHingeModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html).from_additive(net, X, sharpness=5.0)
S = gates.gate_similarity(X)
pairs = [(i, j, S[i, j]) for i in range(8) for j in range(i + 1, 8)]
print("most similar pairs of gates:")
for i, j, s in sorted(pairs, key=lambda t: -t[2])[:3]:
    print(f"  gates {i} and {j}: similarity {s:.2f}")
coords, share = gates.gate_map(X)
print(
    f"the two coordinates of the map carry {100 * share:.0f} per cent of the structure"
)
with plotting.[style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html)():
    fig, ax = plt.subplots(figsize=(4.4, 3.4), layout="constrained")
    plotting.[plot_gate_map](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_gate_map.html)(coords, ax=ax, share=share)
```

```
most similar pairs of gates:
  gates 0 and 3: similarity 0.90
  gates 0 and 2: similarity 0.83
  gates 3 and 4: similarity 0.82
the two coordinates of the map carry 89 per cent of the structure
```

![Figure 9.5](https://complexsystemsintelligence.github.io/hingekit/book/figures/worked_ch09_3.png)

Figure 9.5. Map of the eight gates of a sum of hinges by classical multidimensional scaling of their dissimilarities.

In a nutshell: The fuzzy view

FuzzyHingeModel.from_tree and from_additive build the rule base. rules prints it, univariate_sets and [plot_memberships](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_memberships.html) show its one-input sets, gate_similarity and gate_map compare the gates, and fit_sharpness with refit_consequents gives the continuous tree.
