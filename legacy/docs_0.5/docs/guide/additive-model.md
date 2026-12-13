# The additive hinge model

`AdditiveHingeRegressor` fits one plane plus a sum of $K$ hinges,

$$
f(\mathbf x) = \mathbf x_e^T\boldsymbol\theta_0
  + \sum_{k=1}^{K} s_k \max\bigl(0,\; s_k\,\mathbf x_e^T\mathbf w_k\bigr),
  \qquad s_k \in \{+1, -1\}.
$$

Each term is zero on one side of a hyperplane and linear on the other. A term with
$s_k = +1$ bends the surface upwards along its hyperplane, one with $s_k = -1$ bends it
downwards.

```python
from sklearn.datasets import make_friedman1
from hingekit import AdditiveHingeRegressor

X, y = make_friedman1(1500, noise=1.0, random_state=0)
model = AdditiveHingeRegressor(n_hinges=4, random_state=0).fit(X, y)
model.linear_  # theta_0, intercept last
model.hinges_  # one row per hinge: w_k, intercept last
model.signs_  # the s_k
```

## The same model as a ReLU network

Written with weights and biases, the model is a neural network with one hidden layer of
rectified linear units and a linear skip connection from the inputs to the output:

```python
import numpy as np

weights, biases = model.hinges_[:, :-1], model.hinges_[:, -1]
hidden = np.maximum(0.0, model.signs_ * (X @ weights.T + biases))  # ReLU layer
output = X @ model.linear_[:-1] + model.linear_[-1] + hidden @ model.signs_
assert np.allclose(output, model.predict(X))
```

The output weights are fixed to $+1$ or $-1$ because the scale of a unit can be moved
into its input weights; this removes a redundancy from the estimation. The
correspondence works in both directions: any network of this shape can be loaded into
the attributes above and inspected with the methods below.

![A piecewise-linear fit with three kinks, and below it the straight line and the three hinge units that add up to the fit](../img/relu_units.png)

*A model with one input and three hinges, and the parts it is the sum of: a line and three units, each zero on one side of its kink and linear on the other. Unlike a tree, the sum has no jumps. The fit was started from a hinge tree, which puts the kinks where the curve bends. From `examples/02_relu_network.py --plot`, drawn by `plotting.plot_additive_units_1d`.*

## Fitting

All parameters are estimated together by nonlinear least squares (Levenberg-Marquardt).
The problem is not convex, and the sign of a hinge cannot change during a fit, so the
estimator runs `n_restarts` starts and keeps the best.

| `init` | First start | Other starts |
|---|---|---|
| `"random"` (default) | Random directions, placed so that every unit is active for between 10 and 90 % of the samples | The same |
| `"tree"` | The hinges of a `HingingHyperplaneTree` grown on the same data: their positions become the positions of the units, and their amplitudes are set by linear least squares | Random |

```python
structured = AdditiveHingeRegressor(n_hinges=4, n_restarts=1, init="tree", random_state=0)
structured.fit(X, y)
```

A tree places its hinges one region at a time, each where the data of that region bend
most. Using those positions as the starting point gives the network a structured start
in place of a random one.

<!-- numbers: benchmarks/results/starts.md -->
On the [benchmarks](../benchmarks.md) one tree start has a lower test error than the best
of five random starts in 5 of the 8 comparisons and is at most 3 % higher in the
others, in 16 to 114 % of the fitting time.

## Regions and local models

```python
pattern = model.active(X)  # (n_samples, n_hinges), True where a unit is on
regions = {tuple(row) for row in pattern}  # the linear regions the data visit
coef, intercept = model.local_models(X[:5])  # the linear model valid at each sample
```

Within a region, the set of points that share an activation pattern, the model is
linear: $\boldsymbol\theta_0$ plus the parameter vectors of the active hinges. With $K$
hinges there are at most $2^K$ patterns, and far fewer are usually visited by the data.

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `n_hinges` | `4` | Number of hinges $K$. |
| `n_restarts` | `5` | Number of starts; the best fit is kept. |
| `init` | `"random"` | How the first start is placed; see above. |
| `max_nfev` | `2000` | Residual evaluations allowed per start. |
| `min_active` | `0.1` | Smallest fraction of samples on either side of a randomly placed hinge. |
| `random_state` | `None` | Seed for reproducible fits. |

## Limits

- The regions are not listed and their number grows quickly with $K$; with more than a
  handful of hinges the model is better thought of as a network than as a rule base.
- Constraints on the local models are not available for this estimator yet. Use the
  [tree](hinge-tree.md) when prior knowledge has to be imposed.
- Results of nonlinear least squares can differ in the last digits between SciPy
  versions.
