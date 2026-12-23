# 2 Finding one hinge

> Everything in the package is built by placing hinges one at a time, so the quality of a model rests on how well a single hinge is found.

Source: https://complexsystemsintelligence.github.io/hingekit/book/02-finding-one-hinge.html

## Chapter 2
Finding one hinge

Everything in the package is built by placing hinges one at a time, so the quality of a model rests on how well a single hinge is found. The chapter explains why the problem is harder than it looks and presents four ways to solve it, each as an algorithm: the classical hinge-finding algorithm, its damped Newton form, fuzzy clustering under a crossing constraint, and a mixed-integer programme that returns the proven optimum. It closes with the options of the default method and a comparison.

### 2.1 Why the problem is not least squares

If we knew which samples belong to which plane, finding the hinge would be two ordinary regressions. If we knew the two planes, assigning the samples would be a comparison. The difficulty is that neither is known, and each depends on the other. The sum of squared errors of the hinge in eq. ([1.1]),

| V(𝜃1,𝜃2)=∑k=1N(yk−max⁡(xe,kT𝜃1,xe,kT𝜃2))2, | (2.1) |
|---|---|

is piecewise quadratic in the parameters: it changes its form each time a sample moves from one plane to the other. It has local minima, and it has flat stretches where a plane has lost all its samples and no longer feels the data.

The four methods of the package differ in how they handle the assignment. Two treat it as crisp, one as fuzzy, and one as a set of binary variables. All of them return the same object, a [HingeFit](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeFit.html), whose field hinge is a [HingeFunction](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeFunction.html) with the two planes in theta and the kind, "max" or "min"; the kind is decided by the data, by trying both and keeping the one with the smaller error.

### 2.2 The hinge-finding algorithm

Breiman’s algorithm alternates between the two easy halves of the problem [[4]]. Given the current hinge, the samples are split by the plane that is in force for them; each plane is then refitted by least squares to its own samples; the new planes define a new split. Algorithm [2.1] states it. The iteration stops when the split no longer changes.

![Algorithm](https://complexsystemsintelligence.github.io/hingekit/book/main_web2x.svg)

The algorithm is fast, since each step is two linear regressions. It fails in two ways. It can cycle between two splits without settling. And a step may move the hinge outside the data, after which one plane has no samples and the iteration cannot continue.

### 2.3 The damped Newton form

Pucar and Sjöberg showed that algorithm [2.1] is Newton’s method applied to eq. ([2.1]) with a step length of one [[9]]. Within a fixed split the criterion is quadratic, so the Newton step from the current parameters 𝜃 lands exactly on the least-squares planes 𝜃LS of that split. The observation explains both failures: a full Newton step on a criterion that is only piecewise quadratic may overshoot. The cure follows from the same observation. The step is shortened until the error decreases (algorithm [2.2]), and with this change the method converges to a local minimum. The same idea drives the recent hinge regression tree of Li, Lin and Xu, which the authors analyse as a damped Newton method [[10]].

![Algorithm](https://complexsystemsintelligence.github.io/hingekit/book/main_web3x.svg)

Both forms are available through one function:

```
import hingekit as hk
fit = hk.[fit_hinge_classical](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hingefinding.fit_hinge_classical.html)(X, y, method="newton", n_init=3, random_state=0)  # or "hfa"
fit.hinge.theta, fit.hinge.kind     # the two planes (one per row) and "max" or "min"
fit.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html), fit.n_iter, fit.converged
```

Each start takes its split from a Gustafson–Kessel clustering of the joint input–output data into two clusters, begun from random centres; if one of the two sides is too small to determine a plane, a random split takes its place. A small ridge term (ridge) can regularise the planes, and a hinge is accepted only if each of its planes is in force for at least min_side samples; otherwise a single plane is returned.

### 2.4 Fuzzy clustering under a crossing constraint

The third method replaces the crisp split with a soft one. Fuzzy c-regression clustering [[11]] looks for two linear models and for the degree μik to which sample k belongs to model i, by minimising

| J=∑i=12∑k=1Nμikm(yk−xe,kT𝜃i)2,μ1k+μ2k=1. | (2.2) |
|---|---|

For fixed planes the memberships are computed from the squared errors eik=(yk−xe,kT𝜃i)2 in closed form,

| μik=eik−2∕(m−1)e1k−2∕(m−1)+e2k−2∕(m−1). | (2.3) |
|---|---|

The exponent deserves a remark. The memberships that minimise eq. ([2.2]) for fixed planes have the exponent 1∕(m−1) on the squared errors. The package uses 2∕(m−1), which draws the partition closer to the crisp split: it gives the memberships that are optimal for the smaller fuzziness (m+1)∕2, so 1.5 for the default m=2. With squared errors of 1 and 4 and m=2, the sample belongs to the better plane to the degree 0.94 instead of 0.80. The sharper rule keeps the two planes apart when further constraints are added; with the exponent 1∕(m−1) a constrained fit can collapse into a single plane. The alternation is therefore not an exact descent on eq. ([2.2]), and it is stopped when the memberships settle.

A sample that both planes describe equally well belongs half to each, so close to the hinge the two planes share their data instead of competing for it. This is what makes the search less sensitive to its starting point.

Two regression models found this way need not form a hinge: nothing forces them to cross inside the data. Our contribution [[1]] was to add this requirement to the clustering. Let vi=∑ ⁡kμikmxe,k∕∑kμikm be the centre of cluster i. The two centres must lie on opposite sides of the hinge:

| v1T(𝜃1−𝜃2)≤0,v2T(𝜃1−𝜃2)≥0, | (2.4) |
|---|---|

or the same with both signs reversed. The conditions are linear in the parameters. For fixed memberships, eq. ([2.2]) is quadratic in the parameters, so the two planes are the solution of a small quadratic programme with eq. ([2.4]) as constraints. That programme is the entry point for everything in chapter [6]: any further linear condition on the parameters is added to it as another row.

![Algorithm](https://complexsystemsintelligence.github.io/hingekit/book/main_web4x.svg)

Algorithm [2.3] is the default method of the package. The final polish matters in practice: the clustering locates the hinge, and the crisp steps adjust the planes for the hinge function that is finally used, which is crisp.

```
fit = hk.[fit_hinge](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.fit_hinge.html)(X, y, m=2.0, n_init=3, random_state=0)
fit.membership         # N x 2: degree of belonging to each plane
fit.condition          # agreement of fuzzy and crisp split (1 = same)
```

fit_hinge(X, y, *, m=2.0, n_init=3, init="gk", estimation="local", orientation="objective", refine_steps=5, min_side=None, constraints=None, equality_constraints=None)

m: fuzziness; values near one approach the crisp split. init: "gk" starts from a Gustafson–Kessel clustering of the joint input–output data, "random" from a random partition. estimation: "local" fits each plane to its cluster by weighted least squares; "global" fits the membership-weighted blend of both planes; "tls" uses weighted total least squares, for inputs that are noisy as well (without the crossing constraint). orientation: which of the two orientations of the crossing constraint is kept, by the clustering objective or by the hinge error. refine_steps: number of polishing steps, 0 to switch them off. min_side: smallest number of samples per plane, by default twice the number of parameters of a plane. constraints, equality_constraints: pairs (A,b) on the stacked vector [𝜃1,𝜃2].

![Figure 2.1](https://complexsystemsintelligence.github.io/hingekit/book/figures/hinge_fit.png)

Figure 2.1. A hinge identified from 300 noisy samples. The two fitted planes cross atx=0.495; the data were generated with a hinge at0.5.

### 2.5 The proven optimum by mixed-integer programming

All three methods above are local. Roll, Bemporad and Ljung showed that the hinge problem can be solved to the global optimum when the error is measured by absolute values instead of squares [[12]]. Write the model as a plane plus signed rectified units, ŷk=xe,kT𝜃0+∑ ⁡jsjzjk with zjk= max ⁡(0,xe,kTwj). A binary variable δjk says whether unit j is active at sample k, and with a bound M on |xe,kTwj| the maximum becomes four linear inequalities,

| zjk≥0,zjk≥xe,kTwj,zjk≤Mδjk,zjk≤xe,kTwj+M(1−δjk). | (2.5) |
|---|---|

The absolute error is bounded by a variable tk≥|yk−ŷk|, and the objective is ∑ ⁡ktk. The result is a mixed-integer linear programme, which the package hands to the HiGHS solver shipped with SciPy.

```
best = hk.[fit_hinges_global](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.globalfit.fit_hinges_global.html)(X[:40], y[:40], signs=(1.0,), time_limit=60)
best.sae, best.optimal, best.gap   # sum of absolute errors; was optimality proven?
best.linear, best.hinges           # the plane and the hinge directions
```

The argument signs sets the number of hinges and whether each is added or subtracted; (1.0, -1.0) is one convex and one concave hinge. The number of binary variables equals the number of samples times the number of hinges, so the method is limited to small problems: tens of samples, a few hinges. Its value is as a reference. On the first 40 samples of fig. [2.1] the proven optimum has a sum of absolute errors of 2.745; the hinge found by clustering, which minimises squares, reaches 2.78 on the same measure. The local method is within about one per cent of the best that any hinge can do, and we know this only because the global answer exists.

### 2.6 The methods compared

On clean, well-conditioned data the three local methods agree. For the data of fig. [2.1] each of them places the hinge at 0.495 with an error of 0.0985, which is the noise level.

They differ in cost and robustness. Table [2.1] repeats the experiment on 100 smaller and noisier samples from a single random start: the clustering finds the hinge every time and is the slowest of the three, the classical forms are an order of magnitude faster and miss it once in a hundred runs. With several restarts, which is the default, the differences in reliability disappear on problems of this size; they return when the hinge is oblique in many inputs and the data are few.

Table 2.1. One hinge found from a single random start on 100 noisy samples of 120 points. Hits: runs out of 100 in which the hinge is within0.25of its true place. The mixed-integer programme returns the proven optimum and takes seconds to minutes.

| Method | Hits | Time, ms | Constraints |
|---|---|---|---|
| Fuzzy clustering with crossing constraint | 100 | 10.4 | yes |
| Damped Newton | 99 | 1.5 | no |
| Hinge-finding algorithm | 99 | 1 | no |
| Mixed-integer programme | optimum | >103 | no |

### 2.7 Worked example: finding one hinge, step by step

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/hingekit/blob/gh-pages/notebooks/auto_examples/book/ch02_one_hinge.ipynb)[This example in the gallery, with its notebook and script: `ch02_one_hinge.py`](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch02_one_hinge.html)

One hinge in two inputs is identified from noisy data with every method of chapter [2]. The example shows what the functions return, how the fuzzy memberships look, what the parameters of the clustering change, and how far the local methods are from the proven optimum.

The example is the script examples/book/ch02_one_hinge.py of the repository; the [example gallery of the documentation](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch02_one_hinge.html) shows it with its outputs and offers it as a notebook.

#### 2.7.1 The data

The true function is the maximum of two planes, y= max ⁡(x1+0.5x2,−0.8x1+x2+0.6). The two planes are equal on the line 1.8x1−0.5x2−0.6=0, which is the hinge. Noise with a standard deviation of 0.1 is added to 400 samples.

```
import time

import numpy as np

import hingekit as hk

rng = np.random.default_rng(0)
X = rng.uniform(-2, 2, (400, 2))
truth = np.array(
    [[1.0, 0.5, 0.0], [-0.8, 1.0, 0.6]]
)  # rows: planes, intercept last
y = (np.c_[X, np.ones(400)] @ truth.T).max(axis=1) + 0.1 * rng.normal(
    size=400
)
print(X.shape, y.shape)
```

```
 (400,)
```

#### 2.7.2 The default method and what it returns

[fit_hinge](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.fit_hinge.html) runs the constrained fuzzy clustering. It returns a [HingeFit](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeFit.html): the hinge itself with its two planes and its kind, the memberships, the sum of squared errors, and diagnostics of the iteration. The planes are recovered to two decimals, the kind is found to be a maximum, and the error equals the noise level. The difference of the two planes, scaled, is the equation of the hinge.

```
fit = hk.[fit_hinge](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.fit_hinge.html)(X, y, random_state=0)
np.set_printoptions(precision=3, suppress=True)
print("kind:", fit.hinge.kind)
print("planes (x1, x2, 1):\n", fit.hinge.theta)
print(
    f"RMSE {fit.rmse:.3f}   iterations {fit.n_iter}   converged {fit.converged}"
    f"   condition {fit.condition:.2f}"
)
d = fit.hinge.theta[0] - fit.hinge.theta[1]
print(
    f"hinge: x1 {d[1] / d[0]:+.2f} x2 {d[2] / d[0]:+.2f} = 0   "
    "(true: x1 -0.28 x2 -0.33 = 0)"
)
print(
    "prediction at (0, 0) and (1, 1):",
    fit.hinge(np.array([[0.0, 0.0], [1.0, 1.0]])),
)
```

```
kind: max
planes (x1, x2, 1):
 [[ 1.     0.499 -0.009]
 [-0.791  0.998  0.605]]
RMSE 0.093   iterations 10   converged True   condition 0.99
hinge: x1 -0.28 x2 -0.34 = 0   (true: x1 -0.28 x2 -0.33 = 0)
prediction at (0, 0) and (1, 1): [0.605 1.489]
```

#### 2.7.3 The memberships and the fuzziness

The column membership[:, 0] is the degree to which a sample belongs to the first plane. Far from the hinge it is zero or one; close to the hinge the sample is shared. The exponent m sets the width of the shared band: the figure plots the membership against the signed distance of the sample from the hinge for three values. With m near one the split is almost crisp, and the method behaves like the hinge-finding algorithm; with a large m every sample contributes to both planes and the planes are pulled together.

```
import matplotlib.pyplot as plt

from hingekit import plotting

with plotting.[style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html)():
    fig, axes = plt.subplots(
        1, 3, figsize=(7.2, 2.4), sharey=True, layout="constrained"
    )
    for ax, m in zip(axes, (1.3, 2.0, 4.0), strict=True):
        f = hk.[fit_hinge](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.fit_hinge.html)(X, y, m=m, refine_steps=0, random_state=0)
        d = f.hinge.theta[0] - f.hinge.theta[1]
        distance = (X @ d[:2] + d[2]) / np.linalg.norm(d[:2])
        ax.scatter(
            distance,
            f.membership[:, 0],
            s=5,
            color=plotting.COLORS[0],
            linewidths=0,
        )
        ax.set_title(f"m = {m}", fontsize=9)
        ax.set_xlabel("signed distance from the hinge")
    axes[0].set_ylabel("membership in plane 1")
```

![Figure 2.2](https://complexsystemsintelligence.github.io/hingekit/book/figures/worked_ch02_1.png)

Figure 2.2. Membership in the first plane against the distance from the hinge, for three values of the fuzziness. Each dot is a sample.

#### 2.7.4 What the parameters change

The data above are easy: every setting finds the hinge. The parameters matter when the problem is hard, so the study uses a second data set with five inputs, 120 samples and four times the noise. Three parameters are varied: the fuzziness m, the initial partition init, and the number of polishing steps refine_steps. Each combination is run from 40 seeds with a single start (n_init=1); a run counts as a success when its error is within five per cent of the best error found by an extensive search.

The table has a clear message. Without the polishing steps no run reaches the best error: the clustering locates the hinge, but its planes are fitted with fuzzy weights and are slightly off for the crisp hinge that is finally used. With five polishing steps nearly every run succeeds. The start and the fuzziness matter less; the one visible weakness is a random start combined with an almost crisp clustering (m = 1.3), which is the setting closest to the classical hinge-finding algorithm.

```
Xh = rng.uniform(-2, 2, (120, 5))
planes = np.array(
    [[1.0, 0.5, -0.5, 0.3, 0.0, 0.0], [-0.8, 1.0, 0.4, 0.0, 0.5, 0.6]]
)
yh = (np.c_[Xh, np.ones(120)] @ planes.T).max(
    axis=1
) + 0.4 * rng.normal(size=120)
best = min(
    hk.[fit_hinge](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.fit_hinge.html)(Xh, yh, n_init=10, random_state=seed).rmse
    for seed in range(3)
)
print(f"best RMSE found: {best:.3f} (noise 0.4)\n")
print(" m    init     refine   success   mean RMSE")
for m in (1.3, 2.0, 4.0):
    for init in ("gk", "random"):
        for refine in (0, 5):
            errors = np.array(
                [
                    hk.[fit_hinge](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.fit_hinge.html)(
                        Xh,
                        yh,
                        m=m,
                        init=init,
                        refine_steps=refine,
                        n_init=1,
                        random_state=seed,
                    ).rmse
                    for seed in range(40)
                ]
            )
            print(
                f"{m:4.1f}  {init:7s}  {refine:6d}   {np.mean(errors < 1.05 * best):7.2f}"
                f"   {errors.mean():9.3f}"
            )
```

```
best RMSE found: 0.373 (noise 0.4)

 m    init     refine   success   mean RMSE
 1.3  gk            0      0.00       0.407
 1.3  gk            5      1.00       0.373
 1.3  random        0      0.00       0.483
 1.3  random        5      0.97       0.384
 2.0  gk            0      0.00       0.404
 2.0  gk            5      1.00       0.373
 2.0  random        0      0.00       0.452
 2.0  random        5      1.00       0.373
 4.0  gk            0      0.00       0.429
 4.0  gk            5      1.00       0.374
 4.0  random        0      0.00       0.459
 4.0  random        5      1.00       0.374
```

#### 2.7.5 The classical methods

[fit_hinge_classical](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hingefinding.fit_hinge_classical.html) runs the hinge-finding algorithm or its damped Newton form. On the first, easy data set both reach the same hinge as the clustering in less time. The clustering costs more because every iteration solves a quadratic programme; that programme is what makes constraints possible (chapter [6]).

```
print("method                 RMSE    time, ms")
for name, call in (
    ("fuzzy clustering", lambda: hk.[fit_hinge](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.fit_hinge.html)(X, y, random_state=0)),
    (
        "damped Newton",
        lambda: hk.[fit_hinge_classical](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hingefinding.fit_hinge_classical.html)(
            X, y, method="newton", random_state=0
        ),
    ),
    (
        "hinge finding",
        lambda: hk.[fit_hinge_classical](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hingefinding.fit_hinge_classical.html)(
            X, y, method="hfa", random_state=0
        ),
    ),
):
    start = time.perf_counter()
    for _ in range(5):
        result = call()
    print(
        f"{name:20s}  {result.rmse:.4f}  {1000 * (time.perf_counter() - start) / 5:8.1f}"
    )
```

```
method                 RMSE    time, ms
fuzzy clustering      0.0928      18.9
damped Newton         0.0928       9.0
hinge finding         0.0928       4.3
```

#### 2.7.6 The proven optimum

On a subsample of 30 points the mixed-integer programme returns the hinge with the smallest possible sum of absolute errors and proves it. The local solution minimises squares, not absolute values, and is within ten per cent of the optimum on the absolute measure. The global method needs less than a second for 30 samples, but its cost grows exponentially with their number, so it serves as a reference, not as a replacement.

```
Xs, ys = X[:30], y[:30]
start = time.perf_counter()
best_fit = hk.[fit_hinges_global](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.globalfit.fit_hinges_global.html)(Xs, ys, signs=(1.0,), time_limit=60)
seconds = time.perf_counter() - start
local = hk.[fit_hinge](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.fit_hinge.html)(Xs, ys, random_state=0)
print(
    f"global: sum of absolute errors {best_fit.sae:.3f}, proven optimal: {best_fit.optimal},"
    f" {seconds:.1f} s"
)
print(
    f"local:  sum of absolute errors {np.abs(ys - local.hinge(Xs)).sum():.3f}"
)
```

```
global: sum of absolute errors 1.663, proven optimal: True, 0.5 s
local:  sum of absolute errors 1.804
```

In a nutshell: Choosing a method for one hinge

The fuzzy clustering is the default: it is the most robust and the only one that accepts constraints. The damped Newton form is the choice when speed matters, as in boosting or in deep trees on large data. The mixed-integer programme is for small data and for checking the others.
