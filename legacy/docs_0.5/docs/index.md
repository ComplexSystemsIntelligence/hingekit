# hingekit

**Interpretable regression models: hinge models and rule bases.**

Many relations in engineering data are nonlinear in a simple way: a gain that changes
with the operating point, a valve that saturates, an efficiency curve with a bend. A
linear model misses the bend; a black-box model captures it but cannot be read, checked
against process knowledge, or handed to a controller as a linear model. hingekit fits
models that sit in between: continuous pieces of hyperplanes, joined along *hinges*.
It also takes two common black boxes, the sigmoid neural network and the support
vector regressor, and rewrites them as fuzzy rule bases that can be ranked, reduced
and read.

## What is in the package

| Component | What it does |
|---|---|
| [`HingingHyperplaneTree`](guide/hinge-tree.md) | A small regression tree with oblique, hinge-shaped splits and two local linear models per leaf. |
| [`AdditiveHingeRegressor`](guide/additive-model.md) | A sum of hinges over the whole input space, which is a one-hidden-layer ReLU network with a linear skip connection. |
| [`NeuralRuleBase`](guide/neural-network-rules.md) | A sigmoid neural network read as a fuzzy rule base; ranking, pruning and a similarity map of its neurons. |
| [`InterpretableSVR`](guide/support-vector-rules.md) | Support vector regression reduced to a handful of fuzzy rules. |
| [`hingekit.constraints`](guide/constraints.md) | Monotonicity, coefficient bounds, gain bounds and shared dynamics, imposed exactly on every local model. |
| [`narx_regressors`, `free_run`](guide/dynamic-models.md) | Dynamic models from input-output records and their simulation. |
| [`PredictiveController`](guide/predictive-control.md) | Model predictive control on the local linear models. |
| `hingekit.processes`, `hingekit.datasets` | A process simulator and data generators for examples and tests. |

All estimators follow the scikit-learn interface.

## Thirty seconds

```python
import numpy as np
from hingekit import HingingHyperplaneTree

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, size=(600, 2))
y = np.maximum(X[:, 0] + X[:, 1], 0.5 - X[:, 0] + 0.5 * X[:, 1])
y = y + 0.05 * rng.standard_normal(600)

tree = HingingHyperplaneTree(max_depth=0, random_state=0).fit(X, y)
print(tree.describe(["x1", "x2"]))
```

<!-- output: page -->
```text
node 0 [N=600, RMSE=0.051, rho=1.00]: y = max(h1, h2)
  h1 = -0.991*x1 +0.499*x2 +0.501
  h2 = +1.05*x1 +1*x2 -0.0272
```

The printed model is the whole model: two planes and the rule that picks between them.

## Where to go next

- [Getting started](getting-started.md): installation and a first analysis.
- [Concepts](concepts.md): hinges, trees, sums of hinges and how they relate to ReLU
  networks.
- [Examples](examples.md): seven scripts with their output.
- [Benchmarks](benchmarks.md): how the models compare with CART, linear regression and
  gradient boosting.
- [Background](background.md): the literature behind the methods and related software.

## Authors and contact

Tamás Kenesei and János Abonyi. Questions, remarks and reports of errors are welcome at
<tamas.kenesei@gmail.com> (Tamás Kenesei).
