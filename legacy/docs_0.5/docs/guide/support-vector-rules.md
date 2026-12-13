# Support vector regression as a rule base

## An SVR is a fuzzy model

An epsilon-SVR with a Gaussian kernel predicts

$$
f(\mathbf{x}) = \sum_{i=1}^{N_x} \gamma_i\, k(\mathbf{x}_i, \mathbf{x}) + b,
\qquad k(\mathbf{x}_i, \mathbf{x}) = \exp\!\left(-\frac{\|\mathbf{x}-\mathbf{x}_i\|^2}{2\sigma^2}\right),
$$

where the $\mathbf{x}_i$ are the support vectors and $\gamma_i = \alpha_i - \alpha_i^*$.
Because the Gaussian kernel is a product of univariate Gaussians, this is a zero-order
Takagi-Sugeno fuzzy model with one rule per support vector:

> $R_i$: **if** $x_1$ is $A_{i1}$ **and** ... **and** $x_n$ is $A_{in}$ **then** $y = \delta_i$

with $A_{ij}(x_j) = \exp\left(-(x_j - z_{ij})^2 / (2\sigma^2)\right)$, the product as
the *and*, centres $\mathbf{z}_i = \mathbf{x}_i$ and consequents $\delta_i = \gamma_i$.

```python
import numpy as np
from sklearn.svm import SVR
from hingekit import GaussianRuleBase

rng = np.random.default_rng(0)
X = np.linspace(-3.0, 3.0, 61)[:, None]
y = np.sinc(X[:, 0]) + 0.05 * rng.standard_normal(61)

svr = SVR(kernel="rbf", C=100, epsilon=0.05, gamma=1 / (2 * 0.3**2)).fit(X, y)
rules = GaussianRuleBase.from_svr(svr)  # predicts exactly what svr predicts
```

<!-- numbers: 07_svr_rule_base -->
The catch is size: every support vector is a rule, and a model easily keeps dozens of
them (19 of the 61 samples in the first example below). That is too many rules to read.
Three steps reduce them.

## Step 1: the reduced set method

The expansion $\Psi = \sum_i \gamma_i\phi(\mathbf{x}_i)$ in feature space is
approximated by $\Psi' = \sum_{i=1}^{N_R}\delta_i\phi(\mathbf{z}_i)$ with far fewer,
freely placed vectors (Schölkopf et al., 1999). The squared distance
$\|\Psi-\Psi'\|^2$ only needs kernel evaluations. The vectors are found one at a time:

1. Form the residual expansion, with coefficients
   $(\gamma_1,\dots,\gamma_{N_x},-\delta_1,\dots,-\delta_{m-1})$ on the vectors
   $(\mathbf{x}_1,\dots,\mathbf{x}_{N_x},\mathbf{z}_1,\dots,\mathbf{z}_{m-1})$.
2. Find $\mathbf{z}_m$ by the fixed-point iteration

    $$
    \mathbf{z}^{n+1} = \frac{\sum_i \epsilon_i \exp\!\left(-\|\mathbf{v}_i-\mathbf{z}^n\|^2/(2\sigma^2)\right)\mathbf{v}_i}
                             {\sum_i \epsilon_i \exp\!\left(-\|\mathbf{v}_i-\mathbf{z}^n\|^2/(2\sigma^2)\right)} .
    $$

3. Recompute all coefficients, $\boldsymbol\delta = (K^z)^{-1}K^{zx}\boldsymbol\gamma$.

```python
from hingekit import reduced_set

small = reduced_set(rules, n_rules=10)
```

A rule of thumb is $N_R \approx N_x / 10$ (`n_reduced="auto"` in the
estimator).

The new vectors are kept at least half a kernel width apart (`min_separation=0.5`) and
inside the range of the support vectors. Left free, two of them can settle almost on
the same point, and the coefficients of step 3 then become huge with opposite signs:
a model that still predicts well and cannot be read. Where there is no room for the
number asked for, fewer rules are returned.

## Step 2: merging similar fuzzy sets

After step 1 the model has $N_R \cdot n$ membership functions, and many of them are
nearly indistinguishable. Two Gaussian sets are compared by (Jin, 2000)

$$
S(A, B) = \frac{1}{1 + \sqrt{(z_A - z_B)^2 + (\sigma_A - \sigma_B)^2}},
$$

which, with a common width, depends on the distance of the centres only. Per input,
sets with $S \ge \theta$ are merged at their weighted mean; rules that become identical
are combined.

```python
from hingekit import merge_fuzzy_sets

merged = merge_fuzzy_sets(small, similarity_threshold=0.9)  # centres closer than 1/0.9 - 1 = 0.11
```

## Step 3: rule selection by orthogonal least squares

Steps 1 and 2 move the membership functions, so the consequents are re-estimated to
keep the rule base close to the support vector model, minimising
$\|\mathbf{y}_s - B\boldsymbol\delta\|^2$, where $B$ holds the firing strengths and
$\mathbf{y}_s$ the SVR output. The same linear structure lets orthogonal least squares
rank the rules by their error reduction ratio and keep the best ones.

```python
from hingekit import refit_consequents, select_rules

target = svr.predict(X)
merged = refit_consequents(merged, X, target)
final, ranking = select_rules(merged, X, target, n_rules=6)
```

## All of it in one estimator

`InterpretableSVR` trains the SVR and runs the steps whose parameter is set:

```python
from hingekit import InterpretableSVR

model = InterpretableSVR(
    C=100,
    epsilon=0.05,
    sigma=0.3,
    n_reduced=10,  # step 1
    similarity_threshold=0.9,  # step 2
    n_rules=6,  # step 3
).fit(X, y)

model.report_  # one row per stage: n_rules, n_fuzzy_sets, rmse
model.stages_  # the rule base after each stage
model.rule_base_  # the final one, used by predict
model.rules()  # as text
```

| Parameter | Default | Meaning |
|---|---|---|
| `C`, `epsilon` | `1.0`, `0.1` | SVR regularisation and tube width. |
| `tol` | `1e-5` | Stopping tolerance of the SVR solver. At the 0.001 of scikit-learn the set of support vectors is not settled, and the number of rules depends on the computer. |
| `sigma` | `"scale"` | Kernel width, which is the width of every membership function. |
| `n_reduced` | `None` | Rules after step 1; `"auto"` is a tenth of the support vectors. |
| `similarity_threshold` | `None` | $\theta \in (0, 1]$ of step 2; lower merges more. |
| `n_rules` | `None` | Rules kept by step 3. |
| `refit_target` | `"svr"` | Re-estimate consequents against the SVR output or against the data (`"data"`). |

Read `report_` as the price list of interpretability: every step makes the model
smaller and, usually, a little less accurate.

## What to expect

`examples/07_svr_rule_base.py` runs the three steps on 61 noisy samples of a one-input
function and on a dynamic system with two inputs:

<!-- numbers: 07_svr_rule_base -->
| Stage | One input: rules | RMSE | Two inputs: rules | Fuzzy sets | RMSE |
|---|---|---|---|---|---|
| Support vector model | 19 | 0.0386 | 16 | 30 | 0.0111 |
| Step 1, reduced set | 8 | 0.0425 | 12 | 23 | 0.0145 |
| Step 2, set merging | not used | | 12 | 10 | 0.0134 |
| Step 3, rule selection | 5 | 0.0578 | 8 | 8 | 0.0160 |

<!-- numbers: 07_svr_rule_base -->
With one input, 19 rules shrink to 5 at the price of half as much error again, and the
5 rules can be read: one bump in the middle, two dips beside it and two small
corrections at the ends. Step 2 is left out there. With one input a fuzzy set is a
rule, and the reduced set already keeps its rules apart, so nothing is similar enough
to merge. Merging pays with several inputs, where two rules can share a set on one
input and differ on another: with two inputs the number of fuzzy sets falls from 30 to
8, which is what makes the rule base legible. Step 2 lowers the error a little here,
because the consequents are estimated again after it.

![Noisy samples of a sinc function with the support vector fit and the fit of the five remaining rules](../img/svr_fit.png)

<!-- numbers: 07_svr_rule_base -->
*The one-input example: the support vector model with 19 rules and the model after the steps, with 5.*

![Five Gaussian membership functions](../img/svr_memberships.png)

*The five fuzzy sets that remain, all centred inside the range of the data. From `examples/07_svr_rule_base.py --plot`.*

## References

- B. Schölkopf, S. Mika, C. J. C. Burges, P. Knirsch, K.-R. Müller, G. Rätsch,
  A. J. Smola, "Input space versus feature space in kernel-based methods", *IEEE
  Transactions on Neural Networks* 10(5), 1000-1017, 1999.
- Y. Jin, "Fuzzy modeling of high-dimensional systems: complexity reduction and
  interpretability improvement", *IEEE Transactions on Fuzzy Systems* 8(2),
  212-221, 2000.
- M. Setnes, R. Babuška, U. Kaymak, H. R. van Nauta Lemke, "Similarity measures in
  fuzzy rule base simplification", *IEEE Transactions on Systems, Man, and Cybernetics,
  Part B* 28, 376-386, 1998.
- T. Kenesei, J. Abonyi, "Interpretable support vector regression", *Artificial
  Intelligence Research* 1, 11-21, 2012.
- T. Kenesei, J. Abonyi, "Interpretable support vector machines in regression and
  classification - application in process engineering", *Hungarian Journal of
  Industrial Chemistry* 35, 101-108, 2007.
