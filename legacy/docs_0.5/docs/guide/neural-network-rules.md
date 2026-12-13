# Neural networks as rule bases

A trained sigmoid network is a black box only until it is written differently. This
page shows the exact rewriting as a fuzzy rule base, and the two analyses that the
rewriting makes possible: ranking and removing rules, and measuring how similar two
rules are.

## A network is a rule base

Take a feed-forward network with one hidden layer of logistic units and a linear output,

$$
y = \sum_{j=1}^{h} \delta_j\, \sigma\!\left(\sum_{i=1}^{n} w_{ji}x_i + \tau_j\right) + b,
\qquad \sigma(z) = \frac{1}{1+e^{-z}} .
$$

Benítez, Castro and Requena (1997) showed that it equals a fuzzy additive system. The
key is the **interactive-or** (i-or) operator

$$
a \ast b = \frac{ab}{(1-a)(1-b) + ab},
$$

for which $\sigma(u) \ast \sigma(v) = \sigma(u+v)$. A multivariate sigmoid therefore
factorises into univariate ones:

$$
\sigma\!\left(\sum_i w_{ji}x_i + \tau_j\right)
= \sigma\!\left(w_{j1}x_1 + \tfrac{\tau_j}{n}\right) \ast \dots \ast
  \sigma\!\left(w_{jn}x_n + \tfrac{\tau_j}{n}\right).
$$

Each hidden neuron is thus one rule

> $R_j$: **if** $x_1$ is $A_j^1$ $\ast$ ... $\ast$ $x_n$ is $A_j^n$ **then** $y = \delta_j$

with membership functions $A_j^i(x_i) = \sigma(w_{ji}x_i + \tau_j/n)$. The rule base and
the network compute the same function; nothing is approximated.

```python
import numpy as np
from hingekit import NeuralRuleBase, SigmoidNetwork, train_sigmoid_network

rng = np.random.default_rng(0)
X = rng.uniform(0.0, 1.0, size=(400, 2))
y = np.tanh(4.0 * X[:, 0] - 2.0) + 0.5 * X[:, 1] ** 2

network = train_sigmoid_network(X, y, n_hidden=4, random_state=0)
rules = NeuralRuleBase(network)

rules.memberships(X)  # (n_samples, n_rules, n_inputs)
rules.firing_strengths(X)  # i-or of the memberships = hidden neuron outputs
rules.predict(X)  # identical to network.predict(X)
rules.rules(["x1", "x2"])
```

`SigmoidNetwork.from_sklearn(mlp)` reads a fitted
`MLPRegressor(activation="logistic")` with one hidden layer.

### Training

`train_sigmoid_network` fits the network by Levenberg-Marquardt least squares with an
analytic Jacobian and keeps the best of `n_restarts` random starts. For the small
networks used in process modelling this reaches much lower errors than first-order
training. Scale inputs and target first, or use the estimator `SigmoidNetworkRegressor`,
which follows the scikit-learn interface, scales internally and returns the trained
network in the units of the data as `network_`:

```python
from hingekit import SigmoidNetworkRegressor

model = SigmoidNetworkRegressor(n_hidden=4, random_state=0).fit(X, y)
rules = NeuralRuleBase(model.network_)
coef, intercept = model.local_models(X[:3])  # tangent model at each sample
```

The weights of a sigmoid network are not unique. The error surface has long, flat
valleys along which the fit hardly changes while the weights keep moving, so the
training often ends at its limit of evaluations (`max_nfev`, by default 100 per
parameter) and not at a stationary point; `model.converged_` says which. The predictions
of two such fits agree closely. Their rules can differ: another start, another computer
or another version of SciPy can give other weights, another order of the rules and
another map. Read a rule base as one description of the fitted function, not as the
only one.

## Ranking and removing neurons

With the hidden layer fixed, the output is linear in the consequents $\delta_j$, so
orthogonal least squares applies. The hidden outputs are orthogonalised and each
neuron's **error reduction ratio** is the share of the output it explains
([details](#orthogonal-least-squares)). Neurons with a negligible ratio can go:

```python
ranking = rules.rank(X, y)  # ranking.order, ranking.err
smaller = rules.prune(X, y, n_remove=1)  # drop the last-ranked neuron, refit consequents
```

After removal the consequents and the bias are re-estimated by least squares.
`rules.refit_output(X, y)` does only the re-estimation.

Two options control the ranking:

| Option | Default | Alternative |
|---|---|---|
| `method` | `"forward"`: greedy forward selection, independent of neuron order | `"sequential"`: orthogonalise in stored order, then sort |
| `center` | `True`: rank by explained variance | `False`: rank by explained raw energy, which favours a saturated neuron that acts as a constant |

## Comparing neurons

OLS judges a rule by its consequent. The antecedents carry information too: two neurons
whose membership functions nearly coincide do the same job. For each input the sets of
two neurons are compared by

$$
S_{jl}^i = \frac{\int \min\left(A_j^i, A_l^i\right)dx_i}{\int \max\left(A_j^i, A_l^i\right)dx_i},
$$

and the per-input values are combined (by product, or by `"min"` or `"mean"`):

```python
S = rules.similarity(lower=0.0, upper=1.0)  # (n_rules, n_rules), 1 on the diagonal
coords, share = rules.neuron_map(S, return_share=True)  # 2-D map and what it keeps
```

`lower` and `upper` give the range of each input; the defaults fit data scaled to
`[0, 1]`. A set whose membership stays below `empty` (0.001 by default) over the whole
range is treated as the empty set: its similarity to a set that is not empty is 0, and
the ratio of two vanishing areas does not make two such sets look alike by accident.

On the map, neurons that land close together are candidates for removal, and the OLS
ranking says which of them to keep. The map is a projection onto two axes, and `share`
is the part of the structure of `S` that the two axes keep. Rules that are unlike all
the others are all equally far from each other, which no picture in a plane can show:
the projection then puts some of them on one spot. A low `share` is the warning, and a
pair is confirmed in `S` before anything is removed.

`hingekit.plotting` draws the three standard pictures: `plot_memberships`,
`plot_error_reduction` and `plot_neuron_map`. A rule has the same colour in all three.
For the network of `examples/06_neural_network_rules.py` they look like this:

![Membership functions of six rules in four panels, one per input](../img/nn_memberships.png)

*The fuzzy sets of the six rules, one panel per input.*

![Bar chart of the error reduction ratios of six rules on a logarithmic axis](../img/nn_ranking.png)

<!-- numbers: 06_neural_network_rules -->
*The ranking. Rule 4 has a ratio of 0.62 and rule 1 of 0.37: the two explain nearly all of the variance of the output.*

![Map with six labelled points on three spots: rules 1 and 3, rules 2 and 4, rules 5 and 6](../img/nn_rule_map.png)

<!-- numbers: 06_neural_network_rules -->
*The map. Rules 1 and 3 share a spot and are the most similar pair, with a similarity of
0.47. Rules 2 and 4 share a spot as well, and so do rules 5 and 6, but their
similarities are 0.02 and 0.00. Four of the six rules are unlike all the others; the two
axes keep 53 % of the structure, and the figure says so under its axis.*

## Orthogonal least squares

For $\mathbf{y} = P\boldsymbol\theta + \mathbf{e}$, decompose $P = WA$ with orthogonal
columns $\mathbf{w}_i$ and unit upper-triangular $A$. With
$g_i = \mathbf{w}_i^T\mathbf{y} / \mathbf{w}_i^T\mathbf{w}_i$, regressor $i$ explains
the share

$$
\varrho_i = \frac{g_i^2\, \mathbf{w}_i^T\mathbf{w}_i}{\mathbf{y}^T\mathbf{y}}
$$

of the output energy. `hingekit.ols.error_reduction_ratios` computes the ratios in a
given column order; `hingekit.ols.forward_selection` picks, at every step, the
remaining column with the largest ratio.

## What to expect

`examples/06_neural_network_rules.py` trains a network with six hidden neurons as a
dynamic model of the simulated water heater and removes rules in the order of the
ranking (RMSE in degrees Celsius):

<!-- numbers: 06_neural_network_rules -->
| Model | Train | Test | Free run |
|---|---|---|---|
| Network, 6 neurons | 0.0091 | 0.0107 | 0.056 |
| One rule removed | 0.0101 | 0.0118 | 0.071 |
| Two rules removed | 0.1007 | 0.1069 | 0.487 |
| Three rules removed | 0.2923 | 0.3164 | 25.694 |

The rule base and the network give the same values. One rule can go at little cost; the
second removal is expensive, and the third leaves a model whose simulation runs away.

<!-- numbers: 06_neural_network_rules -->
The ranking shows this in advance, if it is read on the scale of the model. A ratio
$\varrho$ is a share of the variance of the output, so it stands for an error of
$\sqrt{\varrho}$ times the spread of the output, which is 4.88 degrees here. The last
rule stands for 0.004 degrees, less than the error of the network. The rule before it
has a ratio of only 0.0004, and that stands for 0.100 degrees: ten times the error of
the network. A small ratio is small only against the accuracy that the model has.

## References

- J. M. Benítez, J. L. Castro, I. Requena, "Are artificial neural networks black
  boxes?", *IEEE Transactions on Neural Networks* 8(5), 1156-1164, 1997.
- S. Chen, S. A. Billings, W. Luo, "Orthogonal least squares methods and their
  application to non-linear system identification", *International Journal of Control*
  50(5), 1873-1896, 1989.
- T. Kenesei, B. Feil, J. Abonyi, "Visualization and complexity reduction of neural
  networks", in *Applications of Soft Computing*, Springer, 43-52, 2009.
