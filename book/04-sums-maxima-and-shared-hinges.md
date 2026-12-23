# 4 Sums, maxima and shared hinges

> A tree gives each hinge a part of the data. The models of this chapter let every hinge act on the whole input space. Adding hinges gives Breiman’s original model, which is a neural network with one hidden layer.

Source: https://complexsystemsintelligence.github.io/hingekit/book/04-sums-maxima-and-shared-hinges.html

## Chapter 4
Sums, maxima and shared hinges

A tree gives each hinge a part of the data. The models of this chapter let every hinge act on the whole input space. Adding hinges gives Breiman’s original model, which is a neural network with one hidden layer. Taking the maximum of many planes gives convex models, and signed sums of maxima give every continuous piecewise-linear function. The chapter ends with a model in which several outputs share one set of hinges, and with the choice of the number of hinges.

### 4.1 Sums of hinges

Breiman’s original model adds hinges instead of nesting them [[4]]:

| ŷ(x)=xeT𝜃0+∑j=1Ksjmax⁡(0,sjxeTwj),sj∈{−1,+1}. | (4.1) |
|---|---|

A term with sj=+1 is a convex bend, max ⁡(0,xeTwj); a term with sj=−1 is a concave one, min ⁡(0,xeTwj). By eq. ([1.2]) the model is a neural network with one hidden layer of K rectified linear units and a direct linear path. Each hinge acts on the whole input space, so the model is continuous everywhere, and K hinges can form many more than K regions.

Two counts describe the capacity of the model. It has (K+1)(d+1) parameters, a plane for every hinge and one for the linear part, where d is the number of inputs. Its regions are the cells into which K hyperplanes cut the input space, and K hyperplanes in general position form

| R(K,d)=∑i=0min⁡(K,d)(Ki) | (4.2) |
|---|---|

cells. Eight hinges in two inputs can therefore form up to 1+8+28=37 regions with 27 parameters, where a tree with eight leaves has at most sixteen. The regions of a sum are not free, however: the planes of neighbouring cells differ by exactly one hinge term, which is what keeps the surface continuous. Breiman showed that this constrained family is still rich. For functions that are smooth enough, in the sense of a bounded second moment of their Fourier transform, the best sum of K hinges has an integrated squared error that falls as 1∕K, at a rate that does not depend on the number of inputs [[4]]. The rate is the one known for sigmoid networks, and it explains why sums of hinges remain usable in problems with many inputs, where a grid of local models is out of reach.

![Figure 4.1](https://complexsystemsintelligence.github.io/hingekit/book/figures/relu_units.png)

Figure 4.1. A sum of three hinges on the sine wave. The thin lines are the individual units, each zero on one side of its hinge; the thick line is their sum with the linear part.

Figure [4.1] shows the parts of a fitted model. The parameters are found by nonlinear least squares (algorithm [4.1]). Once the active side of every hinge is fixed, the model is linear in its parameters, so the Jacobian is exact and cheap, and the trust-region solver of SciPy converges in a few dozen iterations. The starting point matters more than the solver. The package offers two: random hyperplanes through the data, and the hinges of a tree fitted first. A hinge that is active for almost no sample, or for almost all, has turned into a part of the linear term; such starts are redrawn (min_active).

![Algorithm](https://complexsystemsintelligence.github.io/hingekit/book/main_web8x.svg)

```
net = hk.[AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html)(n_hinges=8, init="tree", n_restarts=2, random_state=0)
net.fit(X, y)
net.linear_, net.hinges_, net.signs_    # the plane, the hinge directions, their signs
net.active(X_new)                       # which hinges are active at each row
print(hk.interpret.[describe_additive](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.describe_additive.html)(net, feature_names))
```

The last line prints the model as a formula, one line per hinge, as in section [8.4].

### 4.2 Convex and difference-of-convex models

A single maximum can be taken over more than two planes. The maximum of M planes is a convex piecewise-linear function, the max-affine model, and it is the right model when the relation is known to be convex: a cost curve, an energy demand. With convex=False the minimum is taken, for concave relations. Wang and Sun proved that every continuous piecewise-linear function is a signed sum of such maxima, the generalised hinging hyperplane model [[15]],

| ŷ(x)=∑i=1Isimax⁡(xeT𝜃i,1,…⁡,xeT𝜃i,Mi),si∈{−1,+1}, | (4.3) |
|---|---|

with at most d+1 planes in each maximum. The smallest useful case is the difference of two maxima, a convex part minus a convex part [[16]]. The form is general, and it keeps a structure that optimisation methods can use.

These models are fitted by the generalisation of the hinge-finding idea. Each sample is assigned to the plane that is in force for it in every unit; with the assignments fixed the model is linear and is solved by least squares; the assignments are updated, and the alternation is finished by a nonlinear least-squares polish over all planes.

![Figure 4.2](https://complexsystemsintelligence.github.io/hingekit/book/figures/convex_dc.png)

Figure 4.2. Left: a convex relation fitted by the maximum of four planes. Right: a wavy relation fitted by a difference-of-convex model; the convex and the concave parts, shifted to a common level, add up to the fitted curve.

Figure [4.2] shows both models in one input. On the left the fitted curve is the upper envelope of four lines and cannot be anything but convex, however noisy the data are. On the right neither part follows the data, yet their sum does, with a coefficient of determination of 0.983.

```
convex = hk.[MaxAffineRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.MaxAffineRegressor.html)(n_pieces=4, random_state=0).fit(X, y)        # convex.planes_
dc = hk.[DCHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.DCHingeRegressor.html)(n_convex=3, n_concave=3, random_state=0).fit(X, y)  # dc.convex_, dc.concave_
ghh = hk.[GeneralizedHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.GeneralizedHingeRegressor.html)(n_units=4, order=3, random_state=0).fit(X, y)
```

In [GeneralizedHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.GeneralizedHingeRegressor.html), n_units is the number of maxima, order the number of planes in each, and signs their signs (alternating by default). All three share the attributes pieces_ and signs_ and the methods active and local_models.

### 4.3 Several outputs with shared hinges

A process often has several outputs that change their behaviour at the same operating boundaries: a temperature and a conversion that both respond to the same saturation. Fitting one model per output would place the hinges separately, and the two models would have different regions. The shared-hinge model uses one set of hinges for all outputs,

| ŷo(x)=xeT𝜃o+∑j=1Kcojmax⁡(0,xeTwj),o=1,…⁡,nout, | (4.4) |
|---|---|

so the model has one partition of the input space, and only the planes inside the regions differ between outputs. For fixed hinges the weights coj and the linear parts follow from least squares for all outputs at once, so only the hinges are searched.

```
shared = hk.[MultiOutputHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.MultiOutputHingeRegressor.html)(n_hinges=1, random_state=0).fit(X, Y)   # Y: N x 2
shared.hinges_                 # the common hinges
coef, intercept = shared.local_models(X_new)   # (n, outputs, d) and (n, outputs)
```

In a test with two outputs that both bend along the line x1+0.5x2=0, with different slopes on either side and noise of 0.05, one shared hinge recovers the line as x1+0.5x2=0 and fits the outputs with errors of 0.05 and 0.052, the noise level.

### 4.4 How many hinges

The number of hinges is the one size parameter of a sum. Too few and the model misses bends; too many and it follows the noise. Cross-validation answers the question directly: [select_size](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.select_size.html) fits every candidate size on the folds and reports the mean error and its spread.

```
result = hk.[select_size](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.select_size.html)(
    lambda k: hk.[AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html)(k, n_restarts=2, init="tree", random_state=0),
    X, y, sizes=[2, 4, 6, 8, 10], cv=4)
result["mean"], result["std"], result["best"], result["best_one_se"]
```

The right panel of fig. [3.4] shows the result for a surface with four hills. The error falls steeply up to six hinges and slowly after; the spread over the folds is large at six and eight hinges, a sign that the search finds solutions of different quality there, and small at ten. Both the smallest error and the one-standard-error rule select 10 hinges. The same function chooses any size parameter, such as the depth of a tree or the number of pieces of a convex model, and [information_criteria](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.information_criteria.html) of section [3.5] gives a second opinion without refitting.

### 4.5 Worked example: a sum of hinges from the first fit to the choice of its size

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/hingekit/blob/gh-pages/notebooks/auto_examples/book/ch04_sums.ipynb)[This example in the gallery, with its notebook and script: `ch04_sums.py`](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch04_sums.html)

The models of chapter [4] are applied to one surface and to one convex relation: a sum of hinges with its formula, its starting points and its regions; the number of hinges; a convex model; and two outputs that share their hinges.

The example is the script examples/book/ch04_sums.py of the repository; the [example gallery of the documentation](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch04_sums.html) shows it with its outputs and offers it as a notebook.

#### 4.5.1 A sum of four hinges and its formula

The data are 1000 samples of y= sin ⁡(x1)x2 with a little noise. [AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html) returns the model as three arrays: the plane linear_, the hinge directions hinges_ (one row per hinge, intercept last) and their signs. [describe_additive](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.describe_additive.html) prints them as a formula. A max term bends the surface upwards along its hinge, a min term downwards.

```
import numpy as np

import hingekit as hk

rng = np.random.default_rng(0)
f = lambda Z: np.sin(Z[:, 0]) * Z[:, 1]
X = rng.uniform(-2, 2, (1000, 2))
y = f(X) + 0.05 * rng.normal(size=1000)
X_test = rng.uniform(-2, 2, (4000, 2))

net = hk.[AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html)(n_hinges=4, random_state=0).fit(X, y)
print(hk.interpret.[describe_additive](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.describe_additive.html)(net, ["x1", "x2"]))
print(
    "signs:",
    net.signs_,
    "  test RMSE:",
    round(hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(f(X_test), net.predict(X_test)), 3),
)
print("hinges active at (1, 1):", net.active(np.array([[1.0, 1.0]]))[0])
```

```
y = +0.0356*x1 -0.0321*x2 -1.04
    + max(0, -1.05*x1 -0.468*x2 +0.521)
    + min(0, +1.06*x1 -0.469*x2 +0.589)
    + max(0, +1.07*x1 +0.486*x2 +0.503)
    + min(0, -1.12*x1 +0.511*x2 +0.567)
signs: [ 1. -1.  1. -1.]   test RMSE: 0.059
hinges active at (1, 1): [False False  True  True]
```

#### 4.5.2 The starting point

The fit is a nonlinear least-squares problem with local minima, so the start decides the result. The table fits six hinges from ten seeds with each of the two starts and with one or three restarts. The tree start reaches the best error from every seed. A single random start is twice as bad in the worst of the ten runs; three random restarts repair most of the damage, at three times the cost. The tree start is therefore the default.

```
print(
    "init     restarts   best    mean    worst  (test RMSE over 10 seeds)"
)
for init in ("tree", "random"):
    for restarts in (1, 3):
        errors = [
            hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(
                f(X_test),
                hk.[AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html)(
                    6, init=init, n_restarts=restarts, random_state=seed
                )
                .fit(X, y)
                .predict(X_test),
            )
            for seed in range(10)
        ]
        print(
            f"{init:7s}  {restarts:8d}  {min(errors):.3f}   {np.mean(errors):.3f}   {max(errors):.3f}"
        )
```

```
init     restarts   best    mean    worst  (test RMSE over 10 seeds)
tree            1  0.040   0.040   0.040
tree            3  0.040   0.040   0.040
random          1  0.040   0.055   0.093
random          3  0.040   0.044   0.049
```

#### 4.5.3 Hinges and regions

Each hinge is a line across the square, and K lines in general position cut the plane into 1+K+K(K−1)∕2 cells. The count of [linear_regions](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.linear_regions.html) stays below this bound, because not all pairs of hinges cross inside the square. The error falls as the regions multiply; the figure shows the regions of the model with eight hinges.

```
import matplotlib.pyplot as plt

from hingekit import plotting

box = [[-2, 2], [-2, 2]]
print("hinges  bound  regions in the square  test RMSE")
models = {}
for k in (2, 4, 6, 8):
    models[k] = hk.[AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html)(
        k, n_restarts=2, random_state=0
    ).fit(X, y)
    regions = hk.[linear_regions](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.linear_regions.html)(models[k], bounds=box)
    print(
        f"{k:6d}  {1 + k + k * (k - 1) // 2:5d}  {len(regions):21d}  "
        f"{hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(f(X_test), models[k].predict(X_test)):9.3f}"
    )
with plotting.[style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html)():
    fig, ax = plt.subplots(figsize=(4.4, 3.9), layout="constrained")
    plotting.[plot_regions_2d](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_regions_2d.html)(
        models[8], [-2, -2], [2, 2], X=X, annotate=False, ax=ax
    )
```

```
hinges  bound  regions in the square  test RMSE
     2      4                      4      0.114
     4     11                      9      0.059
     6     22                     15      0.049
     8     37                     18      0.035
```

![Figure 4.3](https://complexsystemsintelligence.github.io/hingekit/book/figures/worked_ch04_1.png)

Figure 4.3. The regions of a sum of eight hinges. Every line is a hinge; inside each cell the model is one plane.

#### 4.5.4 How many hinges

[select_size](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.select_size.html) answers the question by cross-validation. The mean error falls up to eight hinges, and the fall from six to eight is larger than the spread over the folds, so both the smallest error and the one-standard-error rule choose eight; the rule would accept a smaller model only if the gain of the larger one were within that spread. [information_criteria](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.information_criteria.html) gives a second opinion from the training data alone, and agrees. Since the largest size tried is the one chosen, the next step in practice is to try larger ones.

```
sizes = [2, 4, 6, 8]
cv = hk.[select_size](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.select_size.html)(
    lambda k: hk.[AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html)(
        k, n_restarts=2, random_state=0
    ),
    X,
    y,
    sizes,
    cv=4,
)
print("hinges  CV RMSE (std)      BIC")
for k, mean, std in zip(sizes, cv["mean"], cv["std"], strict=True):
    bic = hk.[information_criteria](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.information_criteria.html)(models[k], X, y)["bic"]
    print(f"{k:6d}  {mean:.3f} ({std:.3f})  {bic:8.0f}")
print(
    "smallest error:",
    cv["best"],
    "hinges;  one-SE rule:",
    cv["best_one_se"],
    "hinges",
)
```

```
hinges  CV RMSE (std)      BIC
     2  0.129 (0.010)     -4103
     4  0.075 (0.004)     -5129
     6  0.073 (0.007)     -5297
     8  0.060 (0.001)     -5574
smallest error: 8 hinges;  one-SE rule: 8 hinges
```

#### 4.5.5 A convex relation

When the relation is known to be convex, the max-affine model builds the knowledge in: whatever the noise, its fit is convex. The data are a noisy parabola. The table shows the error against the true curve for a growing number of planes, and for comparison a sum of hinges with the same number of linear pieces, which is free to bend either way. From three planes on, the convex model is the more accurate of the two at every size. The sorted slopes of its planes increase from left to right, which is what convexity means for a piecewise-linear curve.

```
Xc = rng.uniform(-2, 2, (150, 1))
yc = 0.5 * Xc[:, 0] ** 2 + 0.15 * rng.normal(size=150)
grid = np.linspace(-2, 2, 400)[:, None]
print(
    "planes  max-affine  sum of hinges   (RMSE against the true parabola)"
)
for pieces in (2, 3, 4, 6):
    convex = hk.[MaxAffineRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.MaxAffineRegressor.html)(n_pieces=pieces, random_state=0).fit(
        Xc, yc
    )
    free = hk.[AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html)(
        pieces - 1, n_restarts=2, random_state=0
    ).fit(Xc, yc)
    print(
        f"{pieces:6d}  {hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(0.5 * grid[:, 0] ** 2, convex.predict(grid)):10.3f}"
        f"  {hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(0.5 * grid[:, 0] ** 2, free.predict(grid)):13.3f}"
    )
slopes = np.sort(convex.planes_[:, 0])
print("slopes of the six planes, sorted:", np.round(slopes, 2))
```

```
planes  max-affine  sum of hinges   (RMSE against the true parabola)
     2       0.153          0.153
     3       0.077          0.153
     4       0.052          0.073
     6       0.031          0.051
slopes of the six planes, sorted: [-1.97 -1.18 -0.74 -0.05  0.95  1.7 ]
```

#### 4.5.6 Two outputs with one set of hinges

Both outputs bend along the line x1+0.5x2=0. A separate model per output places the hinge twice. With clean data, as here, the two positions differ in the third decimal only, so the shared model gains no accuracy. What it gains is structure: one hinge, used by both outputs, and therefore one partition of the input space, in which the local models of the two outputs can be read side by side.

```
bend = np.abs(X[:, 0] + 0.5 * X[:, 1])
Y = np.column_stack(
    [bend + X[:, 1], 2.0 - 1.5 * bend]
) + 0.05 * rng.normal(size=(1000, 2))
shared = hk.[MultiOutputHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.MultiOutputHingeRegressor.html)(n_hinges=1, random_state=0).fit(
    X, Y
)
w = shared.hinges_[0] / shared.hinges_[0, 0]
print(f"shared hinge:    x1 {w[1]:+.3f} x2 {w[2]:+.3f} = 0")
for o in range(2):
    single = hk.[AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html)(1, random_state=0).fit(
        X, Y[:, o]
    )
    v = single.hinges_[0] / single.hinges_[0, 0]
    print(f"output {o + 1} alone:  x1 {v[1]:+.3f} x2 {v[2]:+.3f} = 0")
error = np.sqrt(np.mean((shared.predict(X) - Y) ** 2, axis=0))
print(
    f"RMSE of the shared model: {error[0]:.3f}, {error[1]:.3f} (noise 0.05)"
)
coef, intercept = shared.local_models(np.array([[1.0, 1.0]]))
print(
    "local models at (1, 1), one row per output:\n",
    np.round(coef[0], 2),
)
```

```
shared hinge:    x1 +0.499 x2 +0.000 = 0
output 1 alone:  x1 +0.500 x2 +0.003 = 0
output 2 alone:  x1 +0.499 x2 -0.001 = 0
RMSE of the shared model: 0.050, 0.048 (noise 0.05)
local models at (1, 1), one row per output:
 [[ 1.    1.5 ]
 [-1.5  -0.75]]
```

In a nutshell: Models whose hinges act everywhere

A sum of hinges is the continuous all-purpose model; start it from a tree. Use the max-affine model when convexity is known and the difference-of-convex model when an optimiser needs that structure. Share the hinges when several outputs belong to one process. Choose the number of hinges by cross-validation.
