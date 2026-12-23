# 6 Telling the model what is known

> Data are rarely the only source of knowledge about a process. An engineer knows that a gain is positive, that a response is monotone, that the process is stable.

Source: https://complexsystemsintelligence.github.io/hingekit/book/06-telling-the-model-what-is.html

## Chapter 6
Telling the model what is known

Data are rarely the only source of knowledge about a process. An engineer knows that a gain is positive, that a response is monotone, that the process is stable. This chapter shows how such statements become linear conditions on the planes of a hinge, how they enter the identification, and what they buy when the data are few or noisy.

### 6.1 Knowledge as linear conditions on the local models

A piecewise-linear model is linear in each region, and what is usually known about a process is a statement about its local behaviour. The two meet naturally. “The output never decreases when the first input grows” says that the first coefficient of every local model is non-negative. “The steady-state gain lies between zero and forty-two” is, for a dynamic model with output coefficients ai and input coefficients bj, the pair of conditions 0≤∑ ⁡jbj≤42(1−∑iai), which are linear in the parameters once the stability of the local model is assumed. Conditions of this kind were introduced for fuzzy models of the Takagi–Sugeno type [[23], [24]]; hinge models accept them in the same form.

In the clustering of section [2.4] the two planes of a hinge are found by a quadratic programme. A set of conditions A𝜃≤b is added to that programme as it stands, so the constrained planes are the best planes that satisfy the conditions, not an unconstrained fit repaired afterwards. In a tree the conditions are applied at every node, and therefore hold in every leaf.

A constraint is a pair (A,b) that acts on the stacked parameter vector of a hinge, 𝜃=[𝜃1,𝜃2], each block holding the d coefficients of a plane followed by its intercept. The condition “both planes are non-decreasing in the first of two inputs” is the pair of rows

| [−100000000−100]𝜃≤[00], | (6.1) |
|---|---|

and this is what constraints.[monotone](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.monotone.html)(2, 0) returns. The constructors of the package write the common cases; any other linear condition can be passed as arrays of the same form.

Constraint constructors in hingekit.constraints

monotone(n_features, feature, increasing=True) fixes the sign of a coefficient.
coefficient_bounds(n_features, feature, lower, upper) bounds a coefficient.
gain_bounds(n_y, n_u, lower, upper) bounds the steady-state gain of a local ARX model.
shared_coefficients(n_features, features) forces the two planes of a hinge to share coefficients (an equality constraint).
combine(...) joins several sets of inequalities. Inequalities go to the argument constraints of an estimator, equalities to equality_constraints.

### 6.2 A monotone response from sixty samples

The first example is static. Sixty noisy samples are drawn from a saturating curve, y=1−e−1.5x, and a tree of depth two is fitted with and without the knowledge that the curve never decreases.

```
from hingekit import constraints
free = hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(2, min_samples_leaf=6, random_state=0).fit(X, y)
bound = hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(2, min_samples_leaf=6, random_state=0,
                                 constraints=constraints.[monotone](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.monotone.html)(1, 0)).fit(X, y)
```

![Figure 6.1](https://complexsystemsintelligence.github.io/hingekit/book/figures/constraints_monotone.png)

Figure 6.1. A saturating curve identified from sixty noisy samples by a hinge tree, without and with the condition that every local model is non-decreasing.

In fig. [6.1] the unconstrained tree follows the noise on the flat part of the curve, where its steepest downward slope is −3.07. The constrained tree has no negative slope anywhere, by construction. It is also the more accurate of the two: its error against the true curve is 0.053, compared with 0.095. A correct constraint removes a way of being wrong, so it reduces the variance of the model without adding bias.

The guarantee can be checked independently of how the model was built. The function [verify_monotone](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.verify_monotone.html) of chapter [8] inspects every region of a fitted model inside a box and reports whether any local slope has the wrong sign.

### 6.3 Gains that stay physical

The second example is dynamic and anticipates chapter [10]. A water heater is modelled from short records of 300 samples with measurement noise. Each leaf of the tree is a local linear dynamic model, and its steady-state gain is the ratio ∑ ⁡jbj∕(1−∑iai). When a local model is fitted to few noisy samples, the denominator can come close to zero, and the gain takes values that have nothing to do with the process.

Over twenty such records, the unconstrained tree produces at least one local gain outside the physically possible range of 0 to 42°C per unit of heating signal in 15 cases; the gains found range from −627 to 2197. With gain_bounds(2, 2, lower=0.0, upper=42.0) every local gain of every model lies between 0 and 42. A controller that inverts the local gain, as the one in section [10.8] does, works with the second kind of model and fails with the first.

The bound comes from the definition of the gain. For a local model with output coefficients ai and input coefficients bj the steady state satisfies y=∑ ⁡iaiy+ ∑jbju+c, so the gain is K=∑ ⁡jbj∕(1−∑iai). For a stable local model the denominator is positive, and Kmin≤K≤Kmax becomes two linear inequalities,

| ∑jbj+Kmax∑iai≤Kmax,−∑jbj−Kmin∑iai≤−Kmin, | (6.2) |
|---|---|

to which the constructor adds ∑ ⁡iai≤1−𝜀 with a small margin, so that the assumption under which they were derived holds as well.

### 6.4 Shared dynamics

Equality constraints express structure. Many processes are nonlinear in their input and nearly linear in their dynamics: a static nonlinearity followed by a linear lag, the Hammerstein structure. In a hinge model this means that the two planes of a hinge differ only in the coefficients of the inputs and in the offset, while the coefficients of the past outputs are shared. The constraint [shared_coefficients](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.shared_coefficients.html) imposes exactly this, and it halves the number of dynamic parameters that the data have to determine. Its effect on prediction and on control is the subject of chapter [10].

For a model with two past outputs and two past inputs the regressor has four components, of which the first two are the past outputs:

```
shared = constraints.[shared_coefficients](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.shared_coefficients.html)(4, [0, 1])    # the same a_1, a_2 in both planes
tree = hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(1, equality_constraints=shared, random_state=0)
```

The two planes of every hinge then have the same poles and time constants, and differ in their gain and offset only. The local models of the tree describe one dynamic behaviour at several gains, which is what a process with a static input nonlinearity shows.

### 6.5 Constraints that cannot be met

Constraints can contradict each other, or leave no room for a hinge: with them the two planes cannot be made to cross where the data are. The quadratic programme then has no solution. The package handles the cases as follows. If one orientation of the crossing constraint is infeasible, the other is used. If no hinge satisfies the constraints at a node, the node receives the single best plane that does, and the tree stops growing there; contradictory constraints raise an error that names the problem.

A fitted model can always be checked from outside, without trust in the identification, by [verify_monotone](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.verify_monotone.html) and by inspecting the local models through [linear_regions](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.linear_regions.html) (chapter [8]).

When a constraint is wrong

A constraint is a claim, and the model will obey it even when the process does not. Compare the constrained and the unconstrained fit on held-out data. A constraint that costs much accuracy is a statement worth re-examining.

### 6.6 Worked example: prior knowledge as constraints, from a matrix to a safer model

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/hingekit/blob/gh-pages/notebooks/auto_examples/book/ch06_constraints.ipynb)[This example in the gallery, with its notebook and script: `ch06_constraints.py`](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html)

The example of chapter [6] in detail: what a constraint looks like as numbers, how much a correct constraint helps as the data get fewer, how to check a fitted model against it, and how constraints keep the gains and the dynamics of a process model physical.

The example is the script examples/book/ch06_constraints.py of the repository; the [example gallery of the documentation](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html) shows it with its outputs and offers it as a notebook.

#### 6.6.1 A constraint is a matrix and a vector

Every constructor of hingekit.constraints returns a pair (A, b) that stands for A𝜃≤b on the stacked parameters of the two planes of a hinge, each plane with its coefficients first and its intercept last. For one input, “both planes are non-decreasing” has two rows; a bound on a coefficient has four, an upper and a lower one per plane. [combine](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.combine.html) stacks sets.

```
import numpy as np

import hingekit as hk
from hingekit import constraints

A, b = constraints.[monotone](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.monotone.html)(1, 0)
print("monotone(1, 0):\n", A, b)
A2, b2 = constraints.[coefficient_bounds](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.coefficient_bounds.html)(1, 0, lower=0.0, upper=2.0)
print("coefficient_bounds(1, 0, 0, 2):\n", A2, b2)
both = constraints.[combine](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.combine.html)(
    constraints.[monotone](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.monotone.html)(1, 0),
    constraints.[coefficient_bounds](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.coefficient_bounds.html)(1, 0, upper=2.0),
)
print("combined:", both[0].shape[0], "rows")
```

```
monotone(1, 0):
 [[-1. -0.  0.  0.]
 [ 0.  0. -1. -0.]] [-0. -0.]
coefficient_bounds(1, 0, 0, 2):
 [[ 1.  0.  0.  0.]
 [ 0.  0.  1.  0.]
 [-1. -0.  0.  0.]
 [ 0.  0. -1. -0.]] [ 2.  2. -0. -0.]
combined: 4 rows
```

#### 6.6.2 How much a correct constraint is worth

The saturating curve y=1−e−1.5x is sampled with noise of 0.15 and fitted by a tree of depth two, with and without the monotonicity constraint, from 30, 60, 120 and 480 samples. Each case is repeated over 20 data sets. The constraint helps most when the data are few: with 30 samples it removes more than a third of the error, with 480 a tenth. Knowledge substitutes for data. The last column counts the data sets on which the unconstrained tree has a decreasing piece somewhere; this stays the rule even with 480 samples, because the flat end of the curve is fitted to noise.

```
grid = np.linspace(0, 4, 400)[:, None]
truth = 1.0 - np.exp(-1.5 * grid[:, 0])
print(
    "samples  RMSE free  RMSE constrained  free fits that decrease somewhere"
)
for n in (30, 60, 120, 480):
    free_err, cons_err, violations = , , 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        X = rng.uniform(0, 4, (n, 1))
        y = 1.0 - np.exp(-1.5 * X[:, 0]) + 0.15 * rng.standard_normal(n)
        leaf = max(4, n // 10)
        free = hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(
            2, min_samples_leaf=leaf, random_state=0
        ).fit(X, y)
        cons = hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(
            2,
            min_samples_leaf=leaf,
            random_state=0,
            constraints=constraints.[monotone](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.monotone.html)(1, 0),
        ).fit(X, y)
        free_err.append(hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(truth, free.predict(grid)))
        cons_err.append(hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(truth, cons.predict(grid)))
        violations += free.local_models(grid)[0].min() < -1e-9
    print(
        f"{n:7d}  {np.mean(free_err):9.3f}  {np.mean(cons_err):16.3f}  {violations:8d} of 20"
    )
```

```
samples  RMSE free  RMSE constrained  free fits that decrease somewhere
     30      0.125             0.078        16 of 20
     60      0.087             0.063        19 of 20
    120      0.046             0.043        14 of 20
    480      0.024             0.021        18 of 20
```

#### 6.6.3 Checking a fitted model

[verify_monotone](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.verify_monotone.html) inspects every region of a model inside a box, whatever the way the model was built. For a pair of trees fitted to 60 samples it confirms the constrained one and reports the most negative slope of the other.

```
rng = np.random.default_rng(0)
X = rng.uniform(0, 4, (60, 1))
y = 1.0 - np.exp(-1.5 * X[:, 0]) + 0.15 * rng.standard_normal(60)
free = hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(
    2, min_samples_leaf=6, random_state=0
).fit(X, y)
cons = hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(
    2,
    min_samples_leaf=6,
    random_state=0,
    constraints=constraints.[monotone](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.monotone.html)(1, 0),
).fit(X, y)
box = [[0.0, 4.0]]
for label, model in (("free", free), ("constrained", cons)):
    report = hk.[verify_monotone](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.verify_monotone.html)(model, 0, bounds=box)
    print(
        f"{label:12s} monotone: {report[’local’]!s:5}  smallest slope "
        f"{report[’worst_coefficient’]:+.3f}"
    )
```

```
free         monotone: False  smallest slope -3.068
constrained  monotone: True   smallest slope +0.000
```

#### 6.6.4 Gains that stay physical

A water heater is identified from short, noisy records. Each leaf of the tree is a local dynamic model, and its steady-state gain is the sum of the input coefficients divided by one minus the sum of the output coefficients. Physics puts the gain between 0 and 42 degrees per unit of heating signal. [gain_bounds](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.gain_bounds.html) imposes this on every local model. The table lists the local gains of both trees for five records: without the constraint some are negative or far too large, with it all are inside the bounds. The one-step-ahead error is the same in four of the five records and slightly higher in one: the wrong gains were bought by almost no gain in fit.

```
from hingekit.datasets import make_water_heater

bounds = constraints.[gain_bounds](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.gain_bounds.html)(2, 2, lower=0.0, upper=42.0)


def local_gains(tree):
    return [
        r.coef[2:].sum() / (1 - r.coef[:2].sum())
        for r in hk.[linear_regions](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.linear_regions.html)(tree)
    ]


print(
    "record  gains without constraint        gains with constraint   RMSE free / constrained"
)
for seed in range(5):
    record = make_water_heater(300, random_state=100 + seed)
    noisy = record.y + 0.1 * np.random.default_rng(
        seed
    ).standard_normal(300)
    Xd, yd = hk.[narx_regressors](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.narx_regressors.html)(noisy, record.u, n_y=2, n_u=2, delay=3)
    free = hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(1, random_state=0).fit(Xd, yd)
    cons = hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(
        1, constraints=bounds, random_state=0
    ).fit(Xd, yd)
    print(
        f"{seed:6d}  {np.round(local_gains(free), 0)!s:30s}  {np.round(local_gains(cons), 0)!s:22s}"
        f"  {hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(yd, free.predict(Xd)):.3f} / {hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(yd, cons.predict(Xd)):.3f}"
    )
```

```
record  gains without constraint        gains with constraint   RMSE free / constrained
     0  [ 30.   8. -11. 499.]           [30.  8.  0.  0.]       0.175 / 0.173
     1  [49. 14. 16. -3.]               [42. 14. 16.  0.]       0.159 / 0.159
     2  [37. -8.  2. 12.]               [37.  0.  2. 12.]       0.175 / 0.175
     3  [ 9. 18. 35.  1.]               [ 9. 18. 35.  6.]       0.169 / 0.169
     4  [  9.  35.   6. -22.]           [26. 27.  7.  0.]       0.166 / 0.178
```

#### 6.6.5 Shared dynamics

The equality constraint [shared_coefficients](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.shared_coefficients.html) forces the two planes of a hinge to have the same coefficients for the past outputs. The local models then share their poles and differ in their gain only, the structure of a process with a static input nonlinearity. The listing prints the output coefficients a1,a2 of the two planes of one hinge, and the free-run error of both models on a test record. The error is unchanged, while the number of dynamic parameters that the data have to determine is halved.

```
train, test = (
    make_water_heater(1000, random_state=0),
    make_water_heater(1000, random_state=1),
)
shared = constraints.[shared_coefficients](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.shared_coefficients.html)(4, [0, 1])
for label, kwargs in (
    ("free", {}),
    ("shared", {"equality_constraints": shared}),
):
    est = hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(0, random_state=0, **kwargs)
    model = hk.[NARXModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html)(
        est, n_y=2, n_u=2, delay=3, sample_time=2.0
    ).fit(train.y, train.u)
    theta = est.tree_.hinge.theta
    print(
        f"{label:6s}  plane 1: a = {np.round(theta[0, :2], 3)}   plane 2: a = "
        f"{np.round(theta[1, :2], 3)}   free-run RMSE "
        f"{model.free_run_rmse(test.y, test.u, clip=(0, 60)):.3f}"
    )
```

```
free    plane 1: a = [ 1.408 -0.447]   plane 2: a = [ 1.562 -0.591]   free-run RMSE 0.649
shared  plane 1: a = [ 1.533 -0.564]   plane 2: a = [ 1.533 -0.564]   free-run RMSE 0.651
```
