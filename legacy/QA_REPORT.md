# QA report: hingekit 0.4.1

Reviewed 2026-11-29 on a copy of the package; no package file was changed (checked by
SHA-1 of every file before and after). Environment: Python 3.13.18, NumPy 2.5.5,
SciPy 1.18.1, scikit-learn 1.9.1 — the versions `docs/benchmarks.md` names.

Every reproducer below is self-contained. Run it with the project venv and
`MPLBACKEND=Agg` from any folder.

## Summary

| Step | Result |
|---|---|
| `pytest` | 400 passed, 5 skipped (sklearn array-API checks), no warnings |
| `examples/*.py --plot` | all 7 exit 0, no warnings, 15 figures; 3 look odd (below) |
| Property tests (scratch) | `predict == local_models` holds for every model class; additive model == sum of its units; **constraints fail in 11 of 60 random cases** |
| Docs numbers | **examples 02, 03, 05, 06 and 07 are out of date in the docs and the PDF**; benchmark tree numbers no longer reproduce |
| `scripts/check_docs.py` | passes (35 blocks run), but it checks only that blocks run, not the numbers they print |

Severity: **High** = wrong results or a documented guarantee that is false, likely to
be hit; **Medium** = wrong in edge cases or misleading docs; **Low** = robustness,
validation and polish.

---

## High

### H1. Infeasible constraints are accepted silently; the fit violates them

`_qp.solve_qp` (src/hingekit/_qp.py:68-76) falls back to SLSQP and returns `result.x`
without looking at `result.success` or at feasibility. An infeasible set, such as
contradictory bounds or contradictory equality constraints, therefore gives a model
that breaks the constraints, with no error or warning. The docs promise the opposite:
"a guarantee about the model" (docs/guide/constraints.md:8-9).

```python
import numpy as np
from hingekit import HingingHyperplaneTree, constraints as C
rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, (200, 1)); y = np.abs(X[:, 0])
cons = C.combine(C.monotone(1, 0), C.coefficient_bounds(1, 0, upper=-1.0))  # slope >= 0 and slope <= -1
tree = HingingHyperplaneTree(max_depth=0, constraints=cons, random_state=0).fit(X, y)
print("slopes:", tree.tree_.hinge.theta[:, 0])
print("max violation of A @ theta <= b:", (cons[0] @ tree.tree_.hinge.theta.ravel() - cons[1]).max())
```
```
slopes: [-0.00622777  0.00777711]
max violation of A @ theta <= b: 1.007777114550586
```
The same happens with inconsistent equality constraints, e.g. `(np.array([[1,0,0,0],[1,0,0,0]]), np.array([0., 1.]))`.

**Suggested fix:** check feasibility once in `fit_hinge`, for example with
`scipy.optimize.linprog` on the user constraints, and raise `ValueError`. Also check
the result of every QP (see M1).

### H2. Trees fitted on few samples spike far outside the data between training points; a "monotone" tree can drop steeply

A leaf hinge fitted on a handful of samples can place a near-vertical plane in a gap
between samples. The training error stays small, but in between the prediction jumps
far outside the range of the target. With the setup that docs/guide/constraints.md and
example 03 use (60 samples, `max_depth=2`, `min_samples_leaf=6`), one leaf gets
`y = max(1220*x - 407, 0.06*x + 0.07)`, which reaches **119.7** inside the data
interval of a target that lies in [-0.3, 1.3]. With the monotone constraint this
happens more often. It also happens with the default `min_samples_leaf`.

```python
import numpy as np
from hingekit import HingingHyperplaneTree, constraints as C
grid = np.linspace(0, 4, 4001)[:, None]
for label, kw in [("min_samples_leaf=6 (as in docs/examples)", dict(min_samples_leaf=6)),
                  ("default min_samples_leaf", {})]:
    for cons in (None, C.monotone(1, 0)):
        peaks = []
        for seed in range(30):
            rng = np.random.default_rng(seed)
            X = rng.uniform(0, 4, (60, 1)); y = 1 - np.exp(-1.5 * X[:, 0]) + 0.1 * rng.normal(size=60)
            t = HingingHyperplaneTree(max_depth=2, constraints=cons, random_state=seed, **kw).fit(X, y)
            peaks.append(np.abs(t.predict(grid)).max())
        peaks = np.array(peaks)
        print(f"{label:42s} {'monotone' if cons else 'free':8s}: |pred| > 2 on [0,4] in "
              f"{np.sum(peaks > 2):2d}/30 fits, worst {peaks.max():.1f}")
```
```
min_samples_leaf=6 (as in docs/examples)   free    : |pred| > 2 on [0,4] in  1/30 fits, worst 119.7
min_samples_leaf=6 (as in docs/examples)   monotone: |pred| > 2 on [0,4] in  4/30 fits, worst 119.7
default min_samples_leaf                   free    : |pred| > 2 on [0,4] in  0/30 fits, worst 1.2
default min_samples_leaf                   monotone: |pred| > 2 on [0,4] in  3/30 fits, worst 10.9
```
Measured another way: 16 of 20 monotone trees (seeds 0-19, `min_samples_leaf=6`)
decrease somewhere on [0, 4]; the largest drop is 119.

**The docs:**
- docs/guide/constraints.md:17 says `monotone` makes "the model never decrease". That is
  true only per local model; the tree as a whole can step down across a split.
- The caption at constraints.md:47 mentions steps, but suggests they are harmless.

**Suggested fixes:**
- State the claim per local model.
- Reject or flag hinges whose kink falls in a gap with too few samples on one side,
  for example by requiring a minimum number of samples on each side of a leaf's kink,
  as `_refine_crisp` already does.

### H3. `reduced_set` creates clusters of near-duplicate rules with huge cancelling consequents, in both example-07 models

**Where:** svr.py:221-222 (`is_new` tolerance of 1e-6 × span), svr.py:164 and
svr.py:238-244.

**What happens:**
- The fixed-point iteration keeps returning to the same attractor. Centres 2e-4 apart
  count as "new", and the least-squares consequents blow up (cond(Kz) ≈ 8.6e11).
- One-input example: 4 of 8 rules sit at x ≈ 3.54–3.65, outside the data range
  [-3, 3], with consequents of about ±4e4.
- Two-input example: 7 of 15 centres sit within about 2e-3 of each other.
- Step 1 is also less accurate than it should be: the default `init="residual"` gives
  RMSE 0.047 against the SVR, while `init="random"` gives 0.025. The docs' 0.0417 (H4)
  suggests an earlier version did better.

```python
import numpy as np
from sklearn.svm import SVR
from hingekit import GaussianRuleBase, reduced_set
rng = np.random.default_rng(0)
X = np.linspace(-3.0, 3.0, 61)[:, None]
y = np.sinc(X[:, 0]) + 0.05 * rng.standard_normal(61)
svr = SVR(C=100.0, epsilon=0.05, gamma=1 / (2 * 0.5**2)).fit(X, y)   # same SVR as examples/07
rs = reduced_set(GaussianRuleBase.from_svr(svr), 8)
np.set_printoptions(precision=4, suppress=True, linewidth=120)
print("centres    :", rs.centers[:, 0])
print("consequents:", rs.consequents)
for init in ("residual", "random"):
    r = reduced_set(GaussianRuleBase.from_svr(svr), 8, init=init, random_state=0)
    print(init, "RMSE vs SVR:", np.sqrt(np.mean((r.predict(X) - svr.predict(X)) ** 2)).round(4),
          "max|delta|: %.3g" % np.abs(r.consequents).max())
```
```
centres    : [-0.0061 -1.529   1.3572  3.5424 -3.2864  3.5422  3.5854  3.6459]
consequents: [     0.8412     -0.408      -0.3685  40346.899      -0.1324 -40085.0843   -311.683      49.7701]
residual RMSE vs SVR: 0.047 max|delta|: 4.03e+04
random RMSE vs SVR: 0.0249 max|delta|: 5.36
```
Step 2 (set merging) hides this in the final rules of example 07, but the
intermediate "reduced set" a reader inspects is not interpretable.

**Suggested fix:** treat a centre as new only if it is at least a fraction of sigma
away from every existing centre, not 1e-6 × span. Keep fixed-point steps inside the
data box.

### H4. Documented example outputs and the PDF are out of date

The examples are deterministic: two runs give byte-identical output, on the versions
the docs name. So these are stale numbers, not noise. Each mismatch below is also in
`hingekit-user-guide.pdf`.

| Where | Docs | Actual output |
|---|---|---|
| examples.md:59 (ex. 02) | tree start 1.162 | 1.157 |
| examples.md:82, guide/constraints.md:84 (ex. 03) | 14 records with implausible gain | **15** |
| examples.md:84, guide/constraints.md:87 | lower on 14, higher on 5 | **lower on 15, higher on 4** |
| examples.md:113-116, guide/neural-network-rules.md:163-166 (ex. 06) | two rules removed 0.0583 / 0.0595 / 0.588 | **0.0634 / 0.0646 / 0.637** |
| same tables | three rules removed 0.1631 / 0.1902 / 2.161 | **0.1557 / 0.1837 / 1.999** |
| same tables | network free run 0.075; one removed 0.0161 / 0.098 | 0.076; 0.0162 / 0.099 |
| examples.md:118, neural-network-rules.md:137 | similarity 0.23 | 0.22 |
| examples.md:130, guide/support-vector-rules.md:142 (ex. 07) | step 1 RMSE 0.0417 | **0.0516** |
| examples.md:134-138 | rules R1 -3.3/-0.0525, R3 -0.00581/+0.85, R5 3.55/-0.264 | -3.29/-0.0511, -0.00614/+0.851, 3.58/-0.286 |
| support-vector-rules.md:141-144, two inputs | 20/35/0.0113, 15/30/0.0138, **13/15/0.0155, 12/15/0.0155** | 19/34/0.0112, 15/30/0.0135, **8/11/0.0171, 8/11/0.0171** |
| support-vector-rules.md:148 | fuzzy sets fall from 35 to 15 | 34 to 11 |
| guide/predictive-control.md:123 (ex. 05) | tree CE 0.88, overshoot 0.33 | 0.90, 0.32 |
| predictive-control.md:115 | tree gains 4.7, 30.5 and 1.1 | 4.7, 30.5 and 1.2 |
| guide/dynamic-models.md:53, :81 | 0.341 | 0.340 |
| examples.md:49, :110 | 7.1e-15, 1.4e-14 | 1.1e-14 (cosmetic) |

**Consequence for step 3 of the SVR pipeline:** the docs show it removing rules, but
the current example asks for `n_rules=5` and `n_rules=12`, while merging already leaves
5 and 8. So step 3 does nothing in either example. `select_rules` itself works: with
n_rules 4, 3 and 2 it gives RMSE 0.0541, 0.0636 and 0.1375.

**Text claims that no longer hold:**
- neural-network-rules.md:138: "five of these six rules are unlike all the others".
  In fact four are; rules 4 and 5 have similarity 0.216.
- predictive-control.md:128-130 says the tree-based controllers "do not" overshoot,
  but the 4-local-model tree overshoots by 0.32 °C (linear model: 0.71).

**Benchmarks (docs/benchmarks.md):**
- Rerunning `benchmarks/benchmark.py` (133 s) gives Friedman tree test RMSE 1.121
  (docs and results file: 1.120) and sinc tree train RMSE 0.151 (0.152). The
  `benchmarks/results` file predates 0.4.x. All other values reproduce exactly.
- The depth table (lines 71-74) has no results file. Recomputed, 9 of 16 values
  differ. The largest differences are Friedman depth 6 at 1.323 (docs 1.303) and leaf
  ranges 47-54 (docs 45-54) and 32-36 (docs 31-36). The conclusions in the text still
  hold.

**Suggested fix:** regenerate all example outputs and tables from one script, and
make `scripts/check_docs.py` compare printed numbers, not only run the blocks.

---

## Medium

### M1. Feasible constraints are violated by up to ~2e-4 when the QP has more than 8 rows (unchecked SLSQP)

**Where:** _qp.py:68-76, the same root cause as H1. Once the user rows plus the 2
crossing rows exceed 8, the active-set enumeration is skipped. SLSQP then reports
failure in most calls ("Positive directional derivative for linesearch"), and its
result is used as if it were exact.

**Where it shows:**
- Hinge tree: in random property tests, 9 of 60 *feasible* constraint sets ended with
  violations from 7e-8 to 2.7e-4.
- Controller: `max_move` is exceeded by up to 1.1e-4 relative once
  `control_horizon >= 3`.

The docs say the constraints are "imposed exactly" (README.md:18, docs/index.md:22).

```python
# Data = the property-test generator at seed 40 (inputs on very different scales, offsets).
import numpy as np, scipy.optimize as so, hingekit._qp as qp
from hingekit import HingingHyperplaneTree, constraints as C
calls = []
def spy(*a, **k):
    r = so.minimize(*a, **k); calls.append(r.success); return r
qp.minimize = spy
rng = np.random.default_rng(40)
d = int(rng.integers(1, 5)); n = int(rng.integers(20, 300))
scale = 10.0 ** rng.uniform(-3, 3, size=d)
offset = rng.normal(size=d) * scale * rng.choice([0, 10])
X = rng.uniform(-1, 1, size=(n, d)) * scale + offset
Xs = (X - offset) / scale
y = np.abs(Xs @ rng.normal(size=d)) + 0.5 * np.maximum(0, Xs[:, 0]) + 0.1 * rng.normal(size=n)
y *= 10.0 ** rng.uniform(-2, 2)
cons = C.combine(C.gain_bounds(1, 2, lower=0.0, upper=1.7414), C.monotone(3, 1, increasing=False))
tree = HingingHyperplaneTree(max_depth=2, growth="greedy", estimation="global", orientation="error",
                             refine_steps=0, n_init=1, constraints=cons, random_state=40).fit(X, y)
for node in tree.nodes_:
    print(f"node {node.node_id}: max violation {(cons[0] @ node.hinge.theta.ravel() - cons[1]).max():.2e}")
print(f"SLSQP calls: {len(calls)}, reported failure: {calls.count(False)}")
```
```
node 0: max violation 1.93e-04
node 1: max violation 3.31e-08
node 2: max violation 2.41e-05
node 3: max violation 4.63e-06
node 4: max violation 2.31e-06
SLSQP calls: 684, reported failure: 647
```
Controller:
```python
import numpy as np
from sklearn.linear_model import LinearRegression
from hingekit import PredictiveController, run_closed_loop, narx_regressors
from hingekit.datasets import make_water_heater
from hingekit.processes import WaterHeater
rec = make_water_heater(1000, random_state=0)
lin = LinearRegression().fit(*narx_regressors(rec.y, rec.u, n_y=2, n_u=2, delay=3))
sp = np.repeat([25.0, 34.0, 16.0, 30.0], 40)
for Hc in (2, 3, 5):
    for mm in (0.05, 1e-3, 1e-4):
        h = WaterHeater(); h.reset(0.45)
        c = PredictiveController(lin, n_y=2, n_u=2, delay=3, control_horizon=Hc, move_penalty=0.0, max_move=mm)
        _, u = run_closed_loop(c, h, sp, u_start=0.45, preview=True)
        du = np.abs(np.diff(np.concatenate([[0.45], u])))
        print(f"Hc={Hc} max_move={mm:g}: largest move / max_move = {du.max() / mm:.6f}, "
              f"moves over the limit: {(du > mm * (1 + 1e-9)).sum()}")
```
```
Hc=2 max_move=0.0001: largest move / max_move = 1.000000, moves over the limit: 0
Hc=3 max_move=0.001: largest move / max_move = 1.000003, moves over the limit: 54
Hc=3 max_move=0.0001: largest move / max_move = 1.000074, moves over the limit: 118
Hc=5 max_move=0.0001: largest move / max_move = 1.000114, moves over the limit: 118
```

**Smaller related point:** the enumeration itself accepts a solution that violates the
constraints by up to `1e3 * tol` (_qp.py:65). In standardised units that becomes
~5e-7 on a slope after mapping back to the original units (seeds 35 and 57 of the
property tests: a "monotone" slope of -6.8e-8 and -5e-7).

**Suggested fix:**
- Replace SLSQP with an exact solver, e.g. a dual active-set method, which still needs
  no dependency.
- Or at least check `result.success` and feasibility, then project or raise.
- Then tighten the acceptance tolerance.

### M2. `local_linear_model` returns a wrong model for GLMs (any estimator with `coef_` and a non-identity link)

control.py:87-89 returns `coef_` for any estimator that has `coef_` and `intercept_`.
For PoissonRegressor, GammaRegressor and TweedieRegressor that is not the gradient of
`predict`, so `PredictiveController` silently uses a wrong model.

```python
import numpy as np
from sklearn.linear_model import PoissonRegressor
from hingekit import local_linear_model
r = np.random.default_rng(0); X = r.uniform(0, 2, (200, 2)); y = np.exp(0.8 * X[:, 0] - 0.3 * X[:, 1])
m = PoissonRegressor(alpha=0).fit(X, y)
x0 = np.array([1.5, 0.5])
coef, icpt = local_linear_model(m, x0)
h = 1e-6; fd = np.array([(m.predict([x0 + h*e]) - m.predict([x0 - h*e]))[0] / (2*h) for e in np.eye(2)])
print("returned coef:", coef.round(4), " true gradient:", fd.round(4))
print("affine model at x0:", (coef @ x0 + icpt).round(4), " predict(x0):", m.predict([x0]).round(4))
```
```
returned coef: [ 0.8    -0.2999]  true gradient: [ 2.2861 -0.8569]
affine model at x0: 1.0499  predict(x0): [2.8575]
```
**Suggested fix:** take the `coef_` shortcut only for `LinearModel` subclasses with an
identity link, or check `coef_ @ x + intercept_ == predict(x)` and otherwise fall back
to finite differences.

### M3. Docstrings claim i-or reduction stays accurate under saturation, but it does not

**Where:** neural.py:331-334 (`firing_strengths`: "same quantity as
`interactive_or_reduce(self.memberships(X), axis=2)`") and fuzzy.py:62-63 ("stays
accurate when memberships saturate").

**What happens:** EPS clipping destroys saturated memberships. `firing_strengths` itself
is exact; only the stated equivalence fails.

```python
import numpy as np
from scipy.special import expit
from hingekit import SigmoidNetwork, NeuralRuleBase
from hingekit.fuzzy import interactive_or_reduce
mu = expit(np.array([40.0, -38.0]))
print("interactive_or_reduce:", interactive_or_reduce(mu), " exact sigma(40-38):", expit(2.0))
net = SigmoidNetwork([[40.0, -40.0]], [0.0], [1.0])
rb = NeuralRuleBase(net); X = np.array([[1.0, 0.95]])
print("firing_strengths:", rb.firing_strengths(X), " i-or reduce of memberships:", interactive_or_reduce(rb.memberships(X), axis=2))
```
```
interactive_or_reduce: 0.5  exact sigma(40-38): 0.8807970779778823
firing_strengths: [[0.88079708]]  i-or reduce of memberships: [[0.5]]
```

### M4. `mkdocs.yml` is missing

README.md:76 says "`mkdocs serve` renders it as a web site", and pyproject.toml lists
`/mkdocs.yml` in the sdist, but the file does not exist. Either add it or remove both
references.

### M5. The example-06 rule map draws the most similar pair as one point

**Context:** the code is correct (`classical_mds`, `plot_neuron_map`), but the figure
misleads.

**Why it happens:**
- Rules 4 and 5 have the same dissimilarity to all other rules, so their difference
  direction is the smallest MDS eigenvector and is dropped in 2-D.
- On the map they are 3.9e-6 apart, against a true dissimilarity of 0.78.
- The map keeps 46 % of the positive spectrum, and axes 2-4 are nearly tied, so the
  second axis is arbitrary.

**What inflates their similarity of 0.216:** an input on which both sets are
essentially empty (memberships ≤ 1.6e-5) still contributes a similarity of 0.547.

**Suggested fixes:**
- Report the captured share of the spectrum in `neuron_map`.
- Ignore near-empty sets in `similarity`.
- Mention in the caption that equidistant pairs collapse.

---

## Low

| # | Finding | Where | Reproducer |
|---|---|---|---|
| L1 | `max_move` is silently ignored when the previous input lies outside `u_bounds`: the final clip makes a move of any size | control.py:299 | below |
| L2 | `ranking_` survives a refit with `n_rules=None`; it is documented as "only set when n_rules is given" | svr.py:448-451 | below |
| L3 | `fit_hinge` does not validate NaN/inf; it fails later with a RuntimeWarning in `slogdet` and "array must not contain infs or NaNs". The tree validates correctly. | hinge.py:472 | `fit_hinge(X_with_nan, y)` |
| L4 | Non-integer parameters are accepted silently: `max_depth=1.5`, `n_hinges=2.5` | hinge.py:780, additive.py:125 | `HingingHyperplaneTree(max_depth=1.5).fit(X, y)` |
| L5 | `coefficient_bounds(..., lower=np.nan)` returns NaN bounds without error | constraints.py:85 | `C.coefficient_bounds(1, 0, lower=np.nan)` |
| L6 | `NeuralRuleBase.similarity(n_grid=0)` returns all ones; two sets that both underflow to 0 have similarity 1.0 | neural.py:347-391 | below |
| L7 | `init_scale=0` gives identical neurons that stay symmetric (RMSE 0.31 against 4.5e-6); a negative value is accepted | neural.py:145, 192, 229 | below |
| L8 | Opaque errors: `free_run` with `n_steps < lag` (broadcast error), `control(setpoint=[])` (IndexError), `make_water_heater(n_samples=0)` (IndexError), `make_hammerstein(hold=0)` (ZeroDivisionError); `prune(keep=[])` and `prune(keep=[-1])` are accepted | dynamics.py:138, control.py, datasets | — |
| L9 | Example 05 figure: the legend says "controller with the hinge tree", but the table has two tree controllers; it is the 4-local-model one | examples/05_predictive_control.py:82 | — |
| L10 | Example 02 figure `relu_units.png`: unit 1 has its kink at x = -0.06, outside the data range [0, 4], so it acts as a second linear part. Legitimate, but odd in a figure meant to explain units. | examples/02_relu_network.py | — |
| L11 | Example 07 step 3 removes no rules: n_rules is above what merging leaves (see H4) | examples/07_svr_rule_base.py | — |
| L12 | SVR set merging uses absolute centre distance, so the same θ merges everything or nothing depending on data units. This is documented. | svr.py:255-286 | — |

```python
# L1
import numpy as np
from sklearn.linear_model import LinearRegression
from hingekit import PredictiveController, run_closed_loop, narx_regressors
from hingekit.datasets import make_water_heater
from hingekit.processes import WaterHeater
rec = make_water_heater(1000, random_state=0)
lin = LinearRegression().fit(*narx_regressors(rec.y, rec.u, n_y=2, n_u=2, delay=3))
h = WaterHeater(); h.reset(0.9)
c = PredictiveController(lin, n_y=2, n_u=2, delay=3, u_bounds=(0.0, 0.5), max_move=0.05)
_, u = run_closed_loop(c, h, np.full(10, 25.0), u_start=0.9)
print("moves:", np.round(np.diff(np.r_[0.9, u])[:4], 3), "(max_move=0.05)")
# -> moves: [-0.4  -0.05 -0.05 -0.05] (max_move=0.05)
```
```python
# L2
import numpy as np
from hingekit import InterpretableSVR
r = np.random.default_rng(0); X = r.normal(size=(40, 3)); y = X[:, 0] ** 2
m = InterpretableSVR(n_rules=3).fit(X, y)
m.set_params(n_rules=None).fit(X, y)
print("stages:", list(m.stages_), "| ranking_ still present:", hasattr(m, "ranking_"))
# -> stages: ['svr'] | ranking_ still present: True
```
```python
# L6
from hingekit import SigmoidNetwork, NeuralRuleBase
rb = NeuralRuleBase(SigmoidNetwork([[5.0], [-5.0]], [0.0, 0.0], [1.0, 1.0]))
for n in (1001, 0): print("n_grid", n, "->", rb.similarity(n_grid=n)[0, 1])          # 0.159, 1.0
print(NeuralRuleBase(SigmoidNetwork([[0.0], [0.0]], [-800.0, -900.0], [1.0, 1.0])).similarity()[0, 1])  # 1.0
```
```python
# L7
import numpy as np
from hingekit import SigmoidNetworkRegressor
r = np.random.default_rng(0); X = r.uniform(size=(100, 1)); y = np.sin(3 * X[:, 0])
for s in (0.5, 0.0, -1.0):
    m = SigmoidNetworkRegressor(n_hidden=3, init_scale=s, random_state=0).fit(X, y)
    print(s, np.sqrt(np.mean((m.predict(X) - y) ** 2)), np.round(m.network_.hidden_weights[:, 0], 4))
```

---

## Checked and found fine

- **`predict == local_models`** (rel. tol. 1e-10):
  - `HingingHyperplaneTree`: 60 random problems with 1-4 features, feature scales from
    1e-3 to 1e3, offsets, random `estimation`, `orientation`, `init`, `growth` and
    depth, evaluated at points outside the training set.
  - `AdditiveHingeRegressor`: 30 problems.
  - `SigmoidNetwork` and `SigmoidNetworkRegressor`: worst 1.5e-15. The gradient matches
    finite differences.
- **The additive model equals the linear part plus the sum of its units**, to 1e-12.
  Every unit has the sign `signs_` documents.
- **The rule base reproduces the network** to about 1e-15, including saturated
  weights. `GaussianRuleBase.from_svr` equals the SVR to ≤ 8e-16 for every `gamma` form.
- **ERR ratios:** 500 fuzz cases. The sum is ≤ 1 + 1.6e-14 and there are no negative
  values.
- **Edge cases that behave well** (hinge tree and additive model):
  - 1, 2, 3 or 5 samples; one feature; constant columns; duplicated columns.
  - X or y scaled by 1e-8 or 1e8; X offset by 1e9; constant y.
  - NaN in estimator input is rejected. Invalid `m`, `n_init`, `min_samples_leaf`,
    constraint shapes and feature indices are rejected. `tls` with constraints raises.
- **sklearn compatibility:** `check_estimator` passes for `SigmoidNetworkRegressor`
  and `InterpretableSVR`, and `tests/test_sklearn_api.py` covers the hinge estimators.
  An int `random_state` makes fits deterministic.
- **Controller:**
  - Input bounds hold in all 24 configurations tried.
  - `max_move` holds exactly for `control_horizon ≤ 2`.
  - `arx_step_response` matches direct simulation.
- **`free_run`** of an exact ARX model reproduces the series for 5 lag structures.
  `WaterHeater` steady state, output range and delay match the docs.
- **Doc numbers that match:**
  - README, index and getting-started snippets.
  - Examples 01 (12/12) and 04, apart from 0.341 against 0.340.
  - hinge-tree.md (7/7) and additive-model.md.
  - Most of constraints.md and predictive-control.md.
  - Both main benchmark tables and the starts table against `benchmarks/results`.
  - 16 doctests in api.md.
- **The PDF** is built from the current docs (version 0.4.1, created 2026-11-29) and
  contains all their text. It also carries every mismatch in H4.
- **Figures:** 12 of 15 look right and agree with the printed numbers and captions.
  The constrained gains stay within 0-42, and the monotone tree has no negative slope
  in any local model.

## Not checked

- The Abalone and kin8nm benchmark rows (the data are not shipped). `benchmarks/starts.py`
  was not rerun (> 3 min).
- The CHANGELOG claims "unchanged, digit for digit" and "about twice as long" (they
  need the previous version).
- Building the sdist or wheel (no network for hatchling); pandas and sparse inputs
  beyond the existing tests.
- `docs/img` against the regenerated figures pixel by pixel (they differ byte-wise; 2
  were compared visually and agree).
- Convergence quality of `train_sigmoid_network` in general.
