# API reference

Generated from the docstrings of hingekit 0.5.1 by
`scripts/generate_api.py`. Arrays are NumPy arrays; a plane is stored as its
coefficients followed by the intercept.

The estimators inherit `score`, `get_params` and `set_params` from scikit-learn.

## Estimators

### `HingingHyperplaneTree`

```python
HingingHyperplaneTree(
    max_depth: int = 3,
    *,
    growth: str = 'balanced',
    max_leaves: int | None = None,
    split_criterion: str = 'sse',
    min_samples_leaf: int | None = None,
    require_improvement: bool = True,
    m: float = 2.0,
    max_iter: int = 50,
    tol: float = 1e-06,
    n_init: int = 3,
    init: str = 'gk',
    estimation: str = 'local',
    orientation: str = 'objective',
    refine_steps: int = 5,
    constraints: tuple[ArrayLike, ArrayLike] | None = None,
    equality_constraints: tuple[ArrayLike, ArrayLike] | None = None,
    random_state: int | RandomState | None = None,
)
```

Binary regression tree whose nodes are hinging hyperplanes.

Every node holds a hinge identified by constrained fuzzy c-regression
(`fit_hinge`).  The hinge splits the node's data into the operating
regions of its two planes, and each region is modelled by a hinge again.
Splits are therefore oblique and no splitting variable has to be searched
for.  The terminal nodes together form a continuous-within-leaf,
piecewise-linear model with two affine pieces per leaf.


**Parameters**

- `max_depth` (*int, default=3*)
  Maximum depth of the tree; the root alone is depth 0.  A tree of depth
  `d` holds at most `2**(d + 1) - 1` hinges.
- `growth` (*{"balanced", "greedy"}, default="balanced"*)
  `"balanced"` splits every node down to `max_depth`.  `"greedy"`
  repeatedly splits the worst-performing leaf until `max_leaves` leaves
  exist.
- `max_leaves` (*int, optional*)
  Leaf budget for greedy growth.  Defaults to `2**max_depth`.
- `split_criterion` (*{"sse", "rmse"}, default="sse"*)
  How greedy growth picks the leaf to split: the largest sum of squared
  errors, or the largest root mean squared error.
- `min_samples_leaf` (*int, optional*)
  A node is split only if both children receive at least this many
  samples.  Defaults to `4 * (n_features + 1)`.  The hinge of a node is
  accepted only if each of its two planes is the active one for at least
  half as many samples, and for no fewer than `n_features + 2`;
  otherwise the node gets a single plane.  This keeps a plane from
  resting on one or two samples.
- `require_improvement` (*bool, default=True*)
  Keep a split only if the two children together have a smaller sum of
  squared errors than their parent.  `False` splits whenever enough
  samples are available.
- `m` (*float, default=2.0*)
  Fuzziness exponent of the regression clustering.
- `max_iter` (*int, default=50*)
- `tol` (*float, default=1e-6*)
- `n_init` (*int, default=3*)
  Number of starts per node.
- `init` (*{"gk", "random"}, default="gk"*)
- `estimation` (*{"local", "global", "tls"}, default="local"*)
  How the planes are estimated; see `fit_hinge`.
- `orientation` (*{"objective", "error"}, default="objective"*)
  How the orientation of the crossing constraint is chosen; see `fit_hinge`.
- `refine_steps` (*int, default=5*)
  Crisp hinge-finding steps after the fuzzy clustering; see `fit_hinge`.
  `0` switches them off.
- `constraints` (*tuple (A, b), optional*)
  Linear inequality constraints applied to the hinge of every node; see
  `fit_hinge`.
- `equality_constraints` (*tuple (A, b), optional*)
  Linear equality constraints applied to the hinge of every node; see
  `fit_hinge`.
- `random_state` (*int, RandomState instance or None, default=None*)


**Attributes**

- `tree_` (*HingeNode*)
  Root of the fitted tree.
- `nodes_` (*list of HingeNode*)
  All nodes in breadth-first order; `node_id` indexes this list.
- `leaves_` (*list of HingeNode*)
- `n_nodes_`, `n_leaves_`, `depth_` (*int*)
- `n_iter_` (*int*)
  Largest number of alternating-optimisation steps used at any node.
- `n_features_in_` (*int*)


**References**

T. Kenesei, J. Abonyi, "Hinging hyperplane based regression tree identified
by fuzzy clustering and its application", Applied Soft Computing 13(2),
782-792, 2013.

L. Breiman, "Hinging hyperplanes for regression, classification, and
function approximation", IEEE Trans. Information Theory 39(3), 999-1013, 1993.

R. J. Hathaway, J. C. Bezdek, "Switching regression models and fuzzy
clustering", IEEE Trans. Fuzzy Systems 1(3), 195-204, 1993.


**Examples**

```pycon
>>> import numpy as np
>>> from hingekit import HingingHyperplaneTree
>>> rng = np.random.default_rng(0)
>>> X = rng.uniform(-2, 2, size=(300, 1))
>>> y = np.maximum(0.5 * X[:, 0], -X[:, 0] + 0.3)
>>> tree = HingingHyperplaneTree(max_depth=0, random_state=0).fit(X, y)
>>> bool(tree.score(X, y) > 0.99)
True
```

**Methods**

- `apply(X: ArrayLike)`: Return the `node_id` of the leaf every sample ends up in.
- `describe(feature_names: list[str] | None = None, digits: int = 3)`: Readable listing of the tree: hinge planes, split rules and node statistics.
- `fit(X: ArrayLike, y: ArrayLike)`: Grow the tree on the training data `(X, y)`.
- `local_models(X: ArrayLike)`: Affine model that is active at each sample.
- `node_table()`: Per-node statistics as a list of records (ready for `pandas.DataFrame`).
- `predict(X: ArrayLike)`: Piecewise-linear prediction, shape `(n_samples,)`.

### `AdditiveHingeRegressor`

```python
AdditiveHingeRegressor(
    n_hinges: int = 4,
    *,
    n_restarts: int = 5,
    init: str = 'random',
    max_nfev: int = 2000,
    min_active: float = 0.1,
    random_state: int | RandomState | None = None,
)
```

Sum of hinge functions fitted by nonlinear least squares.


**Parameters**

- `n_hinges` (*int, default=4*)
  Number of hinges added to the linear part.
- `n_restarts` (*int, default=5*)
  Number of starts; the fit with the smallest squared error is kept.
  The problem is not convex, and the sign of every hinge is fixed
  within a start, so several starts are worth their cost.
- `init` (*{"random", "tree"}, default="random"*)
  `"random"` draws every start at random.  `"tree"` takes the first
  start from a `HingingHyperplaneTree` grown on the same
  data: the positions of its hinges become the positions of the units
  and their amplitudes are set by linear least squares.  The remaining
  `n_restarts - 1` starts are random, so `n_restarts=1` gives a
  single, structured start.
- `max_nfev` (*int, default=2000*)
  Maximum number of residual evaluations per start.
- `min_active` (*float, default=0.1*)
  Every randomly placed hinge starts so that it is active for at least
  this fraction of the samples and inactive for at least the same
  fraction, which keeps units from starting outside the data.
- `random_state` (*int, RandomState instance or None, default=None*)


**Attributes**

- `linear_` (*ndarray of shape (n_features + 1,)*)
  Parameters of the linear part; the intercept is the last entry.
- `hinges_` (*ndarray of shape (n_hinges, n_features + 1)*)
  Parameter vector of every hinge, intercept last.
- `signs_` (*ndarray of shape (n_hinges,)*)
  `+1` for a hinge that adds `max(0, .)` and `-1` for one that
  adds `min(0, .)`.
- `cost_` (*float*)
  Sum of squared errors of the fit that was kept.
- `n_iter_` (*int*)
  Residual evaluations used by that fit.
- `n_features_in_` (*int*)


**References**

L. Breiman, "Hinging hyperplanes for regression, classification, and
function approximation", IEEE Trans. Information Theory 39(3), 999-1013, 1993.

P. Pucar, J. Sjöberg, "Parameterization and conditioning of hinging
hyperplane models", Technical Report LiTH-ISY-R-1809, Linköping
University, 1995.


**Examples**

```pycon
>>> import numpy as np
>>> from hingekit import AdditiveHingeRegressor
>>> X = np.linspace(-2, 2, 200)[:, None]
>>> y = np.abs(X[:, 0])
>>> model = AdditiveHingeRegressor(n_hinges=1, random_state=0).fit(X, y)
>>> bool(model.score(X, y) > 0.999)
True
```

**Methods**

- `active(X: ArrayLike)`: Boolean matrix of shape `(n_samples, n_hinges)`: which hinges are active.
- `fit(X: ArrayLike, y: ArrayLike)`: Estimate the linear part and all hinges on `(X, y)`.
- `local_models(X: ArrayLike)`: Affine model that is active at each sample.
- `predict(X: ArrayLike)`: Piecewise-linear prediction, shape `(n_samples,)`.

## A single hinge

### `fit_hinge`

```python
fit_hinge(
    X: ArrayLike,
    y: ArrayLike,
    *,
    m: float = 2.0,
    max_iter: int = 50,
    tol: float = 1e-06,
    n_init: int = 3,
    init: str = 'gk',
    estimation: str = 'local',
    orientation: str = 'objective',
    refine_steps: int = 5,
    min_side: int | None = None,
    constraints: tuple[ArrayLike, ArrayLike] | None = None,
    equality_constraints: tuple[ArrayLike, ArrayLike] | None = None,
    random_state: int | RandomState | None = None,
) -> HingeFit
```

Identify one hinging hyperplane by constrained fuzzy c-regression.

The functional $\sum_{i=1}^{2}\sum_k \mu_{ik}^m (y_k - x_{e,k}^T\theta_i)^2$
is minimised by alternating between a quadratic programme for the plane
parameters and the membership update of fuzzy c-regression.  The programme
carries the *crossing constraint*: the membership-weighted centres of the
two clusters must lie on opposite sides of the hinge, which forces the
planes to intersect inside the data.


**Parameters**

- `X` (*array-like of shape (n_samples, n_features)*)
- `y` (*array-like of shape (n_samples,)*)
- `m` (*float, default=2.0*)
  Fuzziness exponent, `m > 1`.
- `max_iter` (*int, default=50*)
  Maximum number of alternating-optimisation steps per start.  The
  clustering can need more steps to settle; the crisp steps that follow
  (`refine_steps`) finish the work, so a higher limit costs time and
  was not found to give better or more reproducible trees.
- `tol` (*float, default=1e-6*)
  The iteration stops when no membership changes by more than `tol`.
- `n_init` (*int, default=3*)
  Number of starts; the hinge with the smallest squared error is kept.
- `init` (*{"gk", "random"}, default="gk"*)
  `"gk"` starts from a two-cluster Gustafson-Kessel partition of the
  joint input-output data; `"random"` from a random fuzzy partition.
- `estimation` (*{"local", "global", "tls"}, default="local"*)
  `"local"` fits each plane by membership-weighted least squares.
  `"global"` fits the membership-weighted blend of both planes to the
  data.  `"tls"` fits each plane by membership-weighted *total* least
  squares, which allows for errors in the regressors as well as in the
  output; it has no quadratic programme, so the crossing constraint is
  not imposed and neither kind of user constraint is available.
- `orientation` (*{"objective", "error"}, default="objective"*)
  The crossing constraint can hold in two orientations, and both are
  solved.  `"objective"` keeps the one with the smaller clustering
  objective, which cannot end in two coincident planes unless a single
  plane is optimal.  `"error"` keeps the one whose hinge has the smaller
  squared error; it can settle on two coincident planes.
- `refine_steps` (*int, default=5*)
  Number of additional hinge-finding steps on the *crisp* partition that
  the hinge induces (least squares on each side, as in Breiman's
  algorithm), applied after the fuzzy clustering and kept only while the
  squared error decreases.  The fuzzy clustering locates the hinge; these
  steps polish the planes for the hinge function that is finally used.
  `0` switches the polish off.
- `min_side` (*int, optional*)
  Smallest number of samples for which each plane of the hinge has to be
  the active one.  A plane that rests on one or two samples can point
  almost anywhere, so a hinge with fewer samples on one side is not
  accepted; if no start gives an accepted hinge, one plane is fitted to
  all samples and the result is a linear model.  Defaults to
  `2 * (n_features + 1)`, twice the number of parameters of a plane.
- `constraints` (*tuple (A, b), optional*)
  Additional linear inequality constraints `A @ theta <= b` on the
  stacked parameter vector `theta = [theta_1, theta_2]`, each block
  holding `n_features` coefficients followed by the intercept.  Use
  them to encode prior knowledge such as sign or gain bounds; the
  functions in `constraints` build them.  A constraint that
  is not the same for both planes holds for the planes in the order in
  which they are returned; the fit tries both ways of numbering them, so
  the result does not depend on how a start happened to number them.
  With constraints that are the same for both planes, and without
  constraints, the planes are numbered so that the first one is the
  active plane at the first sample.
- `equality_constraints` (*tuple (A, b), optional*)
  Linear equality constraints `A @ theta == b` on the same stacked
  vector.  Requiring some coefficients of the two planes to be equal
  gives both local models the same behaviour in those regressors; with
  the lagged outputs of a NARX model this yields a Hammerstein-type
  structure, in which only the input nonlinearity changes between the
  operating regions.
- `random_state` (*int, RandomState instance or None, default=None*)


**Returns**

- `HingeFit`

### `HingeFunction`

```python
HingeFunction(theta: FloatArray, kind: str = 'max')
```

A pair of hyperplanes joined along their intersection.


**Attributes**

- `theta` (*ndarray of shape (2, n_features + 1)*)
  Parameters of the two planes; the intercept is the last entry of a row.
- `kind` (*{"max", "min"}*)
  Whether the hinge is the upper (convex) or the lower (concave) envelope
  of the two planes.

**Methods**

- `active_parameters(X: ArrayLike)`: Parameters of the plane that is active at each sample, `(n_samples, n + 1)`.
- `first_plane_active(X: ArrayLike)`: Boolean mask of the samples on the side where plane 1 is the active one.
- `planes(X: ArrayLike)`: Value of both planes, shape `(n_samples, 2)`.

### `HingeFit`

```python
HingeFit(
    hinge: HingeFunction,
    membership: FloatArray,
    sse: float,
    condition: float,
    n_iter: int,
    converged: bool,
)
```

Result of `fit_hinge`.


**Attributes**

- `hinge` (*HingeFunction*)
- `membership` (*ndarray of shape (n_samples, 2)*)
  Fuzzy partition of the samples between the two local models.
- `sse` (*float*)
  Sum of squared errors of the hinge on the data.
- `condition` (*float*)
  Agreement between the crisp split made by the hinge and the fuzzy
  partition; 1 means the hinge does not override the memberships.
- `n_iter` (*int*)
- `converged` (*bool*)

### `HingeNode`

```python
HingeNode(
    node_id: int,
    depth: int,
    n_samples: int,
    hinge: HingeFunction,
    sse: float,
    rmse: float,
    condition: float,
    n_iter: int = 0,
    left: HingeNode | None = None,
    right: HingeNode | None = None,
)
```

One node of a `HingingHyperplaneTree`.

The node model is a hinge.  In an internal node the hinge also defines the
split: samples for which plane 1 is active go to `left`, the others to
`right`.

## Constraints (`hingekit.constraints`)

### `monotone`

```python
monotone(n_features: int, feature: int, *, increasing: bool = True) -> Constraint
```

Make the model non-decreasing (or non-increasing) in one feature.


**Returns**

- (A, b) for the `constraints` argument.

### `coefficient_bounds`

```python
coefficient_bounds(
    n_features: int,
    feature: int,
    *,
    lower: float | None = None,
    upper: float | None = None,
) -> Constraint
```

Keep the coefficient of one feature within `[lower, upper]` in both planes.


**Parameters**

- `n_features` (*int*)
  Number of features of the model.
- `feature` (*int*)
  Column index of the feature.
- `lower`, `upper` (*float, optional*)
  Bounds on the coefficient; at least one is required.


**Returns**

- (A, b) for the `constraints` argument.

### `gain_bounds`

```python
gain_bounds(
    n_y: int,
    n_u: int,
    *,
    lower: float | None = None,
    upper: float | None = None,
    margin: float = 0.001,
) -> Constraint
```

Bound the steady-state gain of every local model of a NARX model.

The regressors are laid out as by `narx_regressors`:
`n_y` past outputs followed by `n_u` past inputs.  A plane
$y(k) = \sum_i a_i y(k-i) + \sum_j b_j u(k-d-j+1) + c$ has the
steady-state gain $K = \sum_j b_j / (1 - \sum_i a_i)$.  For
$\sum_i a_i < 1$ the conditions $K \le K_{max}$ and
$K \ge K_{min}$ are linear in the parameters, which is how they are
imposed here; $\sum_i a_i \le 1 - \text{margin}$ is added so that the
assumption holds.


**Parameters**

- `n_y`, `n_u` (*int*)
  Numbers of past outputs and past inputs among the regressors.
- `lower`, `upper` (*float, optional*)
  Bounds on the gain; at least one is required.
- `margin` (*float, default=1e-3*)
  Distance kept between the sum of the output coefficients and 1.


**Returns**

- (A, b) for the `constraints` argument.

### `shared_coefficients`

```python
shared_coefficients(n_features: int, features: Iterable[int]) -> Constraint
```

Give both planes the same coefficients for the listed features.

The two local models of a hinge then differ only in the remaining
features and in the intercept.  With the lagged outputs of a NARX model
this gives every operating region the same dynamics, a Hammerstein-type
structure in which only the effect of the input changes.


**Returns**

- (A, b) for the `equality_constraints` argument.

### `combine`

```python
combine(*constraints: Constraint) -> Constraint
```

Stack several `(A, b)` pairs of the same kind into one.

## Neural networks as rule bases

### `NeuralRuleBase`

```python
NeuralRuleBase(network: SigmoidNetwork)
```

A sigmoid network read as a fuzzy rule base.

Neuron $j$ becomes the rule


$$ R_j:\ \text{if } x_1 \text{ is } A_j^1 \ast \dots \ast x_n \text{ is } A_j^n \text{ then } y = \delta_j, $$


with $A_j^i(x_i) = \sigma(w_{ji} x_i + \tau_j / n)$, the i-or operator
$\ast$, and $\delta_j$ the output weight.  The rule's firing
strength equals the neuron's output exactly, so the rule base and the
network compute the same function.


**Parameters**

- `network` (*SigmoidNetwork*)

**Methods**

- `firing_strengths(X: ArrayLike)`: Rule activations: the i-or of the univariate memberships of each rule.
- `memberships(X: ArrayLike)`: Univariate membership degrees, shape `(n_samples, n_rules, n_inputs)`.
- `neuron_map(similarity: ArrayLike | None = None, *, n_components: int = 2, return_share: bool = False, **similarity_kwargs: Any)`: Coordinates that place similar neurons close together.
- `predict(X: ArrayLike)`: Output of the rule base; identical to the network's output.
- `prune(X: ArrayLike, y: ArrayLike, *, n_remove: int | None = None, keep: ArrayLike | None = None, method: str = 'forward', center: bool = True)`: Remove the least important rules and re-estimate the consequents.
- `rank(X: ArrayLike, y: ArrayLike, *, method: str = 'forward', center: bool = True)`: Rank the rules (hidden neurons) by their error reduction ratio.
- `refit_output(X: ArrayLike, y: ArrayLike)`: Re-estimate the rule consequents and the bias by least squares.
- `rules(feature_names: list[str] | None = None, digits: int = 3)`: The rule base as readable text, one string per rule.
- `similarity(lower: ArrayLike = 0.0, upper: ArrayLike = 1.0, *, n_grid: int = 1001, aggregate: str = 'product', empty: float = 0.001)`: Pairwise similarity of the rules' antecedents, shape `(n_rules, n_rules)`.

### `SigmoidNetworkRegressor`

```python
SigmoidNetworkRegressor(
    n_hidden: int = 4,
    *,
    n_restarts: int = 5,
    max_nfev: int | None = None,
    init_scale: float = 0.5,
    random_state: int | RandomState | None = None,
)
```

scikit-learn estimator around `train_sigmoid_network`.

Inputs and target are standardised for training and the scaling is then
folded back into the weights, so `network_` works directly on the
original variables and can be handed to `NeuralRuleBase`.


**Parameters**

- `n_hidden` (*int, default=4*)
  Number of hidden neurons.
- `n_restarts` (*int, default=5*)
- `max_nfev` (*int, optional*)
  Evaluations per start; see `train_sigmoid_network`.
- `init_scale` (*float, default=0.5*)
- `random_state` (*int, RandomState instance or None, default=None*)


**Attributes**

- `network_` (*SigmoidNetwork*)
  The trained network, expressed in the original units.
- `converged_` (*bool*)
  Whether the search that gave the network met a convergence criterion.
  `False` means that it ended at `max_nfev`; see the notes of
  `train_sigmoid_network` for what that implies.
- `n_features_in_` (*int*)

**Methods**

- `fit(X: ArrayLike, y: ArrayLike)`: Train the network on `(X, y)`.
- `local_models(X: ArrayLike)`: Tangent model of the network at each sample; see `local_models`.
- `predict(X: ArrayLike)`: Network output, shape `(n_samples,)`.

### `SigmoidNetwork`

```python
SigmoidNetwork(
    hidden_weights: FloatArray,
    hidden_bias: FloatArray,
    output_weights: FloatArray,
    output_bias: float = 0.0,
)
```

Single-hidden-layer network $y = w_2^T \sigma(W_1 x + b_1) + b_2$.


**Attributes**

- `hidden_weights` (*ndarray of shape (n_hidden, n_inputs)*)
- `hidden_bias` (*ndarray of shape (n_hidden,)*)
- `output_weights` (*ndarray of shape (n_hidden,)*)
- `output_bias` (*float*)

**Methods**

- `hidden(X: ArrayLike)`: Outputs of the hidden neurons, shape `(n_samples, n_hidden)`.
- `local_models(X: ArrayLike)`: First-order (tangent) model of the network at each sample.
- `predict(X: ArrayLike)`: Network output, shape `(n_samples,)`.
- `subset(keep: ArrayLike)`: Network restricted to the hidden neurons `keep` (weights unchanged).

### `train_sigmoid_network`

```python
train_sigmoid_network(
    X: ArrayLike,
    y: ArrayLike,
    n_hidden: int,
    *,
    n_restarts: int = 5,
    max_nfev: int | None = None,
    init_scale: float = 0.5,
    random_state: int | RandomState | None = None,
    return_converged: bool = False,
) -> Any
```

Train a `SigmoidNetwork` by Levenberg-Marquardt least squares.

For the small networks used in process modelling, a second-order
least-squares method with an analytic Jacobian reaches far lower errors
than first-order training.  The best of `n_restarts` random starts is
returned.  Inputs and targets should be scaled to comparable ranges
(for example to `[0, 1]`) beforehand.


**Parameters**

- `X` (*array-like of shape (n_samples, n_inputs)*)
- `y` (*array-like of shape (n_samples,)*)
- `n_hidden` (*int*)
  Number of hidden neurons.
- `n_restarts` (*int, default=5*)
- `max_nfev` (*int, optional*)
  Maximum number of residual evaluations per start.  Defaults to SciPy's
  limit of 100 per parameter.
- `init_scale` (*float, default=0.5*)
  Initial parameters are drawn uniformly from `[-init_scale, init_scale]`.
- `random_state` (*int, RandomState instance or None, default=None*)
- `return_converged` (*bool, default=False*)
  Also return whether the start that gave the network met a convergence
  criterion of the search, as the second value.


**Notes**

A search that ends at the evaluation limit is common and need not be a bad
fit.  The error of a sigmoid network often stops falling long before the
weights stop moving: a neuron that wants to become a step keeps growing its
weights.  The predictions are then settled and the weights are not.  This
matters when the weights are read as rules: another budget, start or
machine gives a network with nearly the same error and different rules.

### `classical_mds`

```python
classical_mds(
    dissimilarity: ArrayLike,
    n_components: int = 2,
    *,
    return_share: bool = False,
) -> Any
```

Classical (Torgerson) multidimensional scaling of a dissimilarity matrix.

Returns coordinates of shape `(n_points, n_components)` whose Euclidean
distances approximate the given dissimilarities.  The solution is
deterministic up to the sign of each axis.

With `return_share=True` the result is `(coordinates, share)`.  `share`
is the part of the structure that the returned axes keep: the sum of their
eigenvalues over the sum of all positive eigenvalues.  A share well below
one means that the map leaves out distances; two points that are equally
far from all others can then fall on one spot although they are far apart.

## Support vector regression as a rule base

### `InterpretableSVR`

```python
InterpretableSVR(
    C: float = 1.0,
    epsilon: float = 0.1,
    sigma: float | str = 'scale',
    *,
    n_reduced: int | str | None = None,
    similarity_threshold: float | None = None,
    n_rules: int | None = None,
    refit_target: str = 'svr',
    tol: float = 1e-05,
    random_state: int | RandomState | None = None,
)
```

Support vector regression reduced to a compact fuzzy rule base.

An epsilon-SVR with a Gaussian kernel is trained and read as a fuzzy rule
base with one rule per support vector.  Up to three reduction steps follow,
each switched on by its parameter:

1. the reduced set method shrinks the model to `n_reduced` rules,
2. fuzzy sets more similar than `similarity_threshold` are merged,
3. forward OLS keeps the `n_rules` most important rules.

After every step the rule consequents are re-estimated by least squares.
With all three parameters left at `None` the rule base reproduces the
support vector model exactly.


**Parameters**

- `C` (*float, default=1.0*)
  Regularisation parameter of the SVR.
- `epsilon` (*float, default=0.1*)
  Width of the insensitive tube.
- `sigma` (*float or "scale", default="scale"*)
  Width of the Gaussian kernel, i.e. of every membership function.
  `"scale"` uses scikit-learn's default kernel coefficient.
- `n_reduced` (*int, "auto" or None, default=None*)
  Number of rules after the reduced set step; `"auto"` uses one tenth
  of the number of support vectors.
- `similarity_threshold` (*float in (0, 1] or None, default=None*)
  Threshold of the fuzzy set merging step.
- `n_rules` (*int or None, default=None*)
  Number of rules kept by the OLS step.
- `refit_target` (*{"svr", "data"}, default="svr"*)
  Whether consequents are re-estimated against the output of the support
  vector model (the published method) or against the training targets.
- `tol` (*float, default=1e-5*)
  Stopping tolerance of the support vector solver.  With scikit-learn's
  default of 1e-3 the solver stops before the set of support vectors has
  settled.  Every support vector is a rule, so the count then depends on
  the machine and is larger than it needs to be.
- `random_state` (*int, RandomState instance or None, default=None*)


**Attributes**

- `svr_` (*sklearn.svm.SVR*)
  The fitted support vector model.
- `sigma_` (*float*)
  The kernel width that was used.
- `rule_base_` (*GaussianRuleBase*)
  The final rule base, used by `predict`.
- `stages_` (*dict of str to GaussianRuleBase*)
  Rule base after each step: `"svr"`, `"reduced_set"`, `"merged"`, `"ols"`.
- `report_` (*list of dict*)
  Number of rules and fuzzy sets and the training RMSE after each step.
- `ranking_` (*OLSResult*)
  OLS ranking of the rules; only set when `n_rules` is given.


**References**

T. Kenesei, J. Abonyi, "Interpretable support vector regression",
Artificial Intelligence Research 1, 11-21, 2012.

**Methods**

- `fit(X: ArrayLike, y: ArrayLike)`: Train the support vector model and reduce it to the final rule base.
- `predict(X: ArrayLike)`: Prediction of the final rule base, shape `(n_samples,)`.
- `rules(feature_names: list[str] | None = None, digits: int = 3)`: The final rule base as readable text.

### `GaussianRuleBase`

```python
GaussianRuleBase(centers: FloatArray, sigma: float, consequents: FloatArray, bias: float = 0.0)
```

Zero-order Takagi-Sugeno model with Gaussian antecedents.


$$ y = \sum_{i=1}^{N_R} \delta_i \prod_{j=1}^{n} \exp\!\left(-\frac{(x_j - z_{ij})^2}{2\sigma^2}\right) + b $$



**Attributes**

- `centers` (*ndarray of shape (n_rules, n_inputs)*)
  Centres $z_{ij}$ of the membership functions of each rule.
- `sigma` (*float*)
  Common width of all membership functions.
- `consequents` (*ndarray of shape (n_rules,)*)
  Rule consequents $\delta_i$.
- `bias` (*float*)

**Methods**

- `firing_strengths(X: ArrayLike)`: Degree of activation of every rule, shape `(n_samples, n_rules)`.
- `fuzzy_sets(decimals: int = 10)`: Distinct membership-function centres of every input.
- `predict(X: ArrayLike)`
- `rules(feature_names: list[str] | None = None, digits: int = 3)`: The rule base as readable text, one string per rule.

### `reduced_set`

```python
reduced_set(
    rule_base: GaussianRuleBase,
    n_rules: int,
    *,
    max_iter: int = 500,
    tol: float = 1e-12,
    init: str = 'residual',
    min_separation: float = 0.5,
    random_state: int | RandomState | None = None,
) -> GaussianRuleBase
```

Approximate a kernel expansion by one with fewer, freely placed kernels.

The expansion $\Psi = \sum_i \gamma_i \phi(x_i)$ is replaced by
$\Psi' = \sum_{i=1}^{N_R} \delta_i \phi(z_i)$ such that
$\|\Psi - \Psi'\|^2$ is small.  The vectors $z_i$ are found
one at a time by a fixed-point iteration on the current residual, and after
each new vector all coefficients are recomputed as
$\delta = (K^z)^{-1} K^{zx} \gamma$.

The vectors stay inside the box of the original centres and keep a distance
from each other.  Without the second condition the iteration returns to the
same place again and again; kernels that almost coincide get huge
coefficients of opposite sign, which no one can read as rules.


**Parameters**

- `rule_base` (*GaussianRuleBase*)
- `n_rules` (*int*)
  Number of kernels (rules) of the reduced model.  Fewer are returned if
  no further vector with the required distance can be placed.
- `max_iter` (*int, default=500*)
  Maximum number of fixed-point steps per vector.
- `tol` (*float, default=1e-12*)
  The iteration for a vector stops when its squared step falls below `tol`.
- `init` (*{"residual", "mean", "random"}, default="residual"*)
  Starting point of each fixed-point iteration: the original centre where
  the residual function is largest in magnitude, the mean of the original
  centres, or a random original centre.  If the
  iteration lands on a vector that was already found, the centres with
  the next largest residuals are tried.
- `min_separation` (*float, default=0.5*)
  Smallest distance between two vectors of the reduced model, in units of
  the kernel width `sigma`.  Two Gaussian sets half a width apart are
  already hard to tell apart.
- `random_state` (*int, RandomState instance or None, default=None*)
  Only used by `init="random"`.

### `merge_fuzzy_sets`

```python
merge_fuzzy_sets(rule_base: GaussianRuleBase, similarity_threshold: float) -> GaussianRuleBase
```

Merge membership functions that are nearly indistinguishable.

Two Gaussian sets of equal width have similarity
$S = 1 / (1 + |z_a - z_b|)$.  Per input, sets whose similarity is at
least `similarity_threshold` are merged into one set at their weighted
mean.  Rules that become identical are combined by adding their
consequents.  Re-estimate the consequents afterwards with
`refit_consequents`.


**Parameters**

- `rule_base` (*GaussianRuleBase*)
- `similarity_threshold` (*float in (0, 1]*)
  Higher values merge less; `1` merges only identical sets.

### `refit_consequents`

```python
refit_consequents(
    rule_base: GaussianRuleBase,
    X: ArrayLike,
    target: ArrayLike,
) -> GaussianRuleBase
```

Re-estimate the rule consequents by least squares; the bias is kept.

`target` is usually the output of the original support vector model on
`X`, so that the reduced rule base tracks the model it approximates.

### `select_rules`

```python
select_rules(
    rule_base: GaussianRuleBase,
    X: ArrayLike,
    target: ArrayLike,
    n_rules: int,
) -> tuple[GaussianRuleBase, OLSResult]
```

Keep the `n_rules` most important rules according to forward OLS.

Returns the reduced rule base, with re-estimated consequents, and the full
ranking of the selected rules.

### `gaussian_kernel`

```python
gaussian_kernel(A: ArrayLike, B: ArrayLike, sigma: float) -> FloatArray
```

Gaussian kernel matrix $k(a, b) = \exp(-\|a - b\|^2 / (2\sigma^2))$.

## Orthogonal least squares and fuzzy sets (`hingekit.ols`, `hingekit.fuzzy`)

### `forward_selection`

```python
forward_selection(
    P: ArrayLike,
    y: ArrayLike,
    n_select: int | None = None,
    *,
    center: bool = False,
    tol: float = 1e-10,
) -> OLSResult
```

Rank regressors by greedy forward OLS.

At every step the column with the largest error reduction ratio, given the
columns already chosen, is selected and the remaining columns are
orthogonalised against it (modified Gram-Schmidt).


**Parameters**

- `P` (*array-like of shape (n_samples, n_regressors)*)
- `y` (*array-like of shape (n_samples,)*)
- `n_select` (*int, optional*)
  Number of regressors to select.  All of them by default; fewer are
  returned when the remaining columns are linearly dependent on the
  selected ones.
- `center` (*bool, default=False*)
  Remove the means first (see `error_reduction_ratios`).
- `tol` (*float, default=1e-10*)
  A column whose remaining squared norm falls below `tol` times its
  original squared norm is treated as dependent and skipped.

### `error_reduction_ratios`

```python
error_reduction_ratios(P: ArrayLike, y: ArrayLike, *, center: bool = False) -> FloatArray
```

Error reduction ratio of every column, orthogonalised in the given order.

With the decomposition $P = W A$ ($W$ orthogonal columns,
$A$ unit upper triangular) and $g = (W^T W)^{-1} W^T y$,


$$ \varrho_i = \frac{g_i^2\, w_i^T w_i}{y^T y}. $$


The values depend on the column order, because each column is credited only
with what the columns before it left unexplained.  Use
`forward_selection` for an order-independent ranking.


**Parameters**

- `P` (*array-like of shape (n_samples, n_regressors)*)
- `y` (*array-like of shape (n_samples,)*)
- `center` (*bool, default=False*)
  Remove the mean of `y` and of every column first, so that the ratios
  measure explained *variance* and a constant term is not rewarded.

### `OLSResult`

```python
OLSResult(order: np.ndarray, err: FloatArray)
```

Outcome of an OLS forward selection.


**Attributes**

- `order` (*ndarray of int*)
  Column indices of the regressor matrix, most important first.
- `err` (*ndarray of float*)
  Error reduction ratio of each selected column, aligned with `order`.

### `interactive_or`

```python
interactive_or(a: ArrayLike, b: ArrayLike) -> FloatArray
```

Interactive-or (i-or) of two membership degrees.


$$ a \ast b = \frac{ab}{(1-a)(1-b) + ab} $$


The operator is commutative and associative on the open unit interval and
satisfies $\sigma(u) \ast \sigma(v) = \sigma(u + v)$ for the logistic
function $\sigma$, which is what lets a multivariate sigmoid neuron be
written as a rule with univariate antecedents (Benítez et al., 1997).

The undefined corner cases `(0, 1)` and `(1, 0)` return `0.5`, the
neutral element of the operator.

### `sigmoid_membership`

```python
sigmoid_membership(x: ArrayLike, weight: ArrayLike, bias: ArrayLike) -> FloatArray
```

Logistic membership function $\mu(x) = 1 / (1 + e^{-(w x + b)})$.

### `gaussian_membership`

```python
gaussian_membership(x: ArrayLike, center: ArrayLike, sigma: ArrayLike) -> FloatArray
```

Gaussian membership function $\mu(x) = \exp(-(x-z)^2 / (2\sigma^2))$.

### `jaccard_similarity`

```python
jaccard_similarity(a: ArrayLike, b: ArrayLike) -> float
```

Set-theoretic similarity of two fuzzy sets sampled on a common grid.


$$ S(A, B) = \frac{|A \cap B|}{|A \cup B|} = \frac{\sum_k \min(a_k, b_k)}{\sum_k \max(a_k, b_k)} $$


Returns 1 for identical sets and 0 for sets with disjoint support.

### `gaussian_similarity`

```python
gaussian_similarity(
    center_a: ArrayLike,
    sigma_a: ArrayLike,
    center_b: ArrayLike,
    sigma_b: ArrayLike,
) -> FloatArray
```

Distance-based similarity of two Gaussian fuzzy sets (Jin, 2000).


$$ S(A, B) = \frac{1}{1 + \sqrt{(z_A - z_B)^2 + (\sigma_A - \sigma_B)^2}} $$


## Dynamic models

### `narx_regressors`

```python
narx_regressors(
    y: ArrayLike,
    u: ArrayLike | None = None,
    *,
    n_y: int = 1,
    n_u: int = 1,
    delay: int = 1,
) -> tuple[FloatArray, FloatArray]
```

Arrange a measured series into NARX regressors and targets.


**Parameters**

- `y` (*array-like of shape (n_samples,)*)
  Output series.
- `u` (*array-like of shape (n_samples,), optional*)
  Input series.  Without it the model is purely autoregressive.
- `n_y` (*int, default=1*)
  Number of past outputs used.
- `n_u` (*int, default=1*)
  Number of past inputs used.
- `delay` (*int, default=1*)
  Dead time of the input in samples: the newest input used to predict
  `y(k)` is `u(k - delay)`.


**Returns**

- `X` (*ndarray of shape (n_samples - lag, n_y + n_u)*)
  Columns `[y(k-1), ..., y(k-n_y), u(k-delay), ..., u(k-delay-n_u+1)]`.
- `target` (*ndarray of shape (n_samples - lag,)*)
  `y(k)`, where `lag = max(n_y, delay + n_u - 1)`.

### `free_run`

```python
free_run(
    predict: Callable[[FloatArray], ArrayLike],
    y_init: ArrayLike,
    u: ArrayLike | None = None,
    *,
    n_y: int = 1,
    n_u: int = 1,
    delay: int = 1,
    n_steps: int | None = None,
    clip: tuple[float, float] | None = None,
) -> FloatArray
```

Simulate a NARX model on its own predictions (free run, parallel model).

The model's past outputs are fed back in place of measurements, so errors
accumulate; this is the demanding test of a dynamic model.


**Parameters**

- `predict` (*callable*)
  Maps a regressor matrix of shape `(1, n_y + n_u)`, laid out as by
  `narx_regressors`, to a prediction.  Typically `model.predict`.
- `y_init` (*array-like*)
  Measured outputs used to start the simulation; at least
  `max(n_y, delay + n_u - 1)` values.
- `u` (*array-like, optional*)
  Input series aligned with the output series (same time index).
- `n_y`, `n_u`, `delay` (*int*)
  Model orders, as in `narx_regressors`.
- `n_steps` (*int, optional*)
  Total length of the returned series.  Defaults to `len(u)`.
- `clip` (*tuple (low, high), optional*)
  Bounds applied to every simulated output, to keep an unstable model
  from running away.


**Returns**

- *ndarray of shape (n_steps,)*
  The initial values followed by the simulated outputs.

## Predictive control

### `PredictiveController`

```python
PredictiveController(
    model: Any,
    *,
    n_y: int,
    n_u: int,
    delay: int,
    horizon: int = 9,
    control_horizon: int = 2,
    move_penalty: float = 1.0,
    error_filter: float = 0.95,
    u_bounds: tuple[float, float] = (0.0, 1.0),
    max_move: float | None = None,
)
```

Receding-horizon controller built on a NARX model and its local linearisation.

The cost minimised at every sampling instant is


$$ J = \sum_{j=1}^{H_p} \bigl(w(k+j) - \hat y(k+j)\bigr)^2 + \lambda \sum_{j=1}^{H_c} \Delta u(k+j-1)^2, $$


with the prediction $\hat{\mathbf y} = \mathbf S\,\Delta\mathbf u + \mathbf p$
split into the effect of the future moves (step-response matrix
$\mathbf S$ of the local linear model) and the free response
$\mathbf p$ of the nonlinear model.


**Parameters**

- `model` (*fitted regressor*)
  One-step-ahead NARX model with a `predict` method.  Its regressors
  must be laid out as by `narx_regressors`.
- `n_y`, `n_u`, `delay` (*int*)
  Orders and dead time of the model.
- `horizon` (*int, default=9*)
  Prediction horizon $H_p$.
- `control_horizon` (*int, default=2*)
  Number of free input moves $H_c$.
- `move_penalty` (*float, default=1.0*)
  Weight $\lambda$ on the squared input moves.
- `error_filter` (*float in (0, 1], default=0.95*)
  Coefficient $\alpha$ of the first-order filter
  $e_f(k) = \alpha\,e(k) + (1-\alpha)\,e_f(k-1)$ applied to the
  model error $e(k) = y(k) - y_m(k)$, where $y_m$ is the
  output of the model running in parallel with the process.  The
  filtered error shifts the setpoint; it is the only feedback path, and
  it removes the steady-state offset of an imperfect model.  Smaller
  values make the loop slower and more robust.
- `u_bounds` (*tuple (low, high), default=(0.0, 1.0)*)
  Limits of the manipulated variable.
- `max_move` (*float, optional*)
  Limit on the size of a single move.


**Notes**

Because the internal model is simulated on its own outputs, it has to be
stable in free run; check that with `free_run` before
closing the loop.


**Attributes**

- `error_` (*float*)
  Current filtered model error.
- `gain_` (*float*)
  Steady-state gain of the local linear model used at the last call.

**Methods**

- `control(y_history: Sequence[float], u_history: Sequence[float], setpoint: float | ArrayLike)`: Compute the input to apply now.
- `reset()`: Forget the internal model state and the filtered model error.

### `run_closed_loop`

```python
run_closed_loop(
    controller: PredictiveController,
    process: _Process,
    setpoint: ArrayLike,
    *,
    u_start: float,
    preview: bool = False,
) -> tuple[FloatArray, FloatArray]
```

Run `controller` against `process` along a setpoint sequence.

The process must offer an `output` attribute with the current
measurement and a `step(u)` method that applies an input for one
sampling period, as `WaterHeater` does.  The
process is taken as it is; put it in the desired initial state beforehand.
`u_start` is the input that was applied before the run and fills the
controller's input history.  With `preview=True` the controller is given
the coming setpoints over its prediction horizon instead of the current
one, as a controller with a known reference trajectory would be.


**Returns**

- `y`, `u` (*ndarray of shape (n_steps,)*)
  Measured output at every instant and the input applied at that instant.

### `local_linear_model`

```python
local_linear_model(
    model: Any,
    x: ArrayLike,
    *,
    step: float = 0.0001,
) -> tuple[FloatArray, float]
```

Affine model `y ~ coef @ x + intercept` of a regressor around the point `x`.

Models with a `local_models` method (the hinge models and the sigmoid
network of this package) and fitted linear models return their exact local
model.  For any other regressor with a `predict` method the gradient is
estimated by central differences with relative step `step`.

`coef_` and `intercept_` are taken as the model only if they reproduce
`predict`.  A generalised linear model with a link function, such as a
Poisson regressor, has both attributes but predicts something else; it is
linearised by differences like any other model.

### `arx_step_response`

```python
arx_step_response(a: ArrayLike, b: ArrayLike, delay: int, horizon: int) -> FloatArray
```

Step response of the linear difference equation behind a NARX regressor.

For $y(k) = \sum_{i=1}^{n_y} a_i\,y(k-i) + \sum_{j=0}^{n_u-1} b_j\,u(k-d-j)$
the function returns $s_1, \ldots, s_H$, where $s_i$ is the
change of $y(k+i)$ caused by a unit step of the input at time
$k$.  The first `delay - 1` coefficients are zero.


**Parameters**

- `a` (*array-like of shape (n_y,)*)
  Coefficients of the lagged outputs, newest first.
- `b` (*array-like of shape (n_u,)*)
  Coefficients of the lagged inputs, newest first.
- `delay` (*int*)
  Dead time `d` in samples, at least 1.
- `horizon` (*int*)
  Number of coefficients `H`.

## Processes and data (`hingekit.processes`, `hingekit.datasets`)

### `WaterHeater`

```python
WaterHeater(
    flow: float = 70.0,
    *,
    sample_time: float = 2.0,
    dead_time: float = 4.0,
    n_compartments: int = 8,
    max_power: float = 2017.0,
    inlet_temperature: float = 11.8,
    ambient_temperature: float = 21.6,
)
```

Simulation model of a laboratory electrical water heater.

Water flows through a pair of pipes that contain a cartridge heater.  The
manipulated variable is the heating signal $u \in [0, 1]$ and the
controlled variable is the outlet temperature.  The heater power is a
static nonlinear function of the signal,


$$ Q(u) = Q_M \left[u - \frac{\sin(2\pi u)}{2\pi}\right], $$


followed by linear heat-transfer dynamics, so the process is of Hammerstein
type: its gain is small near both ends of the input range and large in the
middle.

The model is the one described by Kenesei and Abonyi (2015): heat balances for
the cartridge, the water and the pipe wall, with the pipe divided into
compartments of equal volume.  Between two sampling instants the input is
constant and the balances are linear, so the state is advanced with the
exact matrix exponential rather than a numerical integrator.


**Parameters**

- `flow` (*float, default=70.0*)
  Water flow rate in litres per hour.
- `sample_time` (*float, default=2.0*)
  Sampling period in seconds.
- `dead_time` (*float, default=4.0*)
  Transport delay of the heating signal in seconds; a multiple of
  `sample_time`.
- `n_compartments` (*int, default=8*)
- `max_power` (*float, default=2017.0*)
  $Q_M$ in watts.
- `inlet_temperature`, `ambient_temperature` (*float, default=11.8, 21.6*)
  In degrees Celsius.


**Attributes**

- `state` (*ndarray of shape (3 \* n_compartments,)*)
  Temperatures of the cartridge, the water and the wall, compartment by
  compartment along the pipe.
- `output` (*float*)
  Current outlet temperature.


**Notes**

With the default settings the output at sample `k` responds to inputs up
to `u(k - 3)`: two samples of dead time plus the sampling delay.  A NARX
model of the heater therefore uses `delay=3`.


**References**

T. Kenesei, J. Abonyi, *Interpretability of Computational Intelligence-Based
Regression Models*, SpringerBriefs in Computer Science, Springer, 2015
(appendix: model of the electrical water heater).


**Examples**

```pycon
>>> from hingekit.processes import WaterHeater
>>> heater = WaterHeater()
>>> round(float(heater.static_output(0.5)), 1)
24.9
```

**Methods**

- `heating_power(u: ArrayLike)`: Power of the cartridge heater in watts for the heating signal `u`.
- `reset(u: float = 0.0)`: Put the process in the steady state of the heating signal `u`; return the output.
- `simulate(u: ArrayLike)`: Apply the input sequence `u` and return the outlet temperature series.
- `static_output(u: ArrayLike)`: Steady-state outlet temperature for the heating signal `u` (vectorised).
- `steady_state(u: float)`: State the process settles at when the heating signal is held at `u`.
- `step(u: float)`: Apply `u` for one sampling period and return the new outlet temperature.

### `make_water_heater`

```python
make_water_heater(
    n_samples: int = 1000,
    *,
    flow: float = 70.0,
    max_hold: int = 11,
    random_state: int | RandomState | None = None,
) -> Bunch
```

Identification record of the simulated electrical water heater.

The heating signal is a random staircase: every level is held for 1 to
`max_hold` samples and drawn so that a quarter of the levels sit at each
end of the range, which excites the low-gain regions as well as the middle
one.  The record starts from the steady state of the first level.  See
`WaterHeater` for the process.


**Returns**

- Bunch with the heating signal `u` and the outlet temperature `y` in degrees Celsius, both of shape (n_samples,), and `sample_time` in seconds.

### `make_hammerstein`

```python
make_hammerstein(
    n_samples: int = 500,
    *,
    hold: int = 5,
    amplitude: float = 2.0,
    random_state: int | RandomState | None = None,
) -> Bunch
```

Hammerstein system: a static nonlinearity followed by linear dynamics.

`v(k) = u(k)**2` feeds the first-order system
`y(k+1) = 0.9 y(k) + 0.1 v(k)`.  The input is a random signal, uniform on
`[-amplitude, amplitude]`, held for `hold` samples.


**Returns**

- Bunch with the series `u` and `y` of shape (n_samples,).

### `make_hinge`

```python
make_hinge(
    n_samples: int = 200,
    *,
    noise: float = 0.1,
    random_state: int | RandomState | None = None,
) -> tuple[FloatArray, FloatArray]
```

One-input data from a single hinge, `y = max(0.8 x, -1.2 x + 1)` plus noise.

The hinge is located at `x = 0.5`.

### `make_sinc_surface`

```python
make_sinc_surface(
    n_samples: int = 2000,
    *,
    limit: float = 8.0,
    noise: float = 0.0,
    random_state: int | RandomState | None = None,
) -> tuple[FloatArray, FloatArray]
```

Two-input radial sinc surface, $y = \sin(r)/r$ with $r = \sqrt{x_1^2 + x_2^2}$.

Inputs are drawn uniformly from `[-limit, limit]^2`.

## Utilities

### `rmse`

```python
rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float
```

Root mean squared error.

### `style`

```python
style() -> Any
```

Context manager with the chart settings used in the documentation.

Light horizontal grid, no top and right spines, grey axis text, lines two points
wide.  Fonts are left as they are.


**Returns**

- A `matplotlib.rc_context` object, for use in a `with` statement.

### `plot_hinge_tree_1d`

```python
plot_hinge_tree_1d(
    tree: HingingHyperplaneTree,
    X: ArrayLike,
    y: ArrayLike,
    ax: Any = None,
) -> Any
```

Data, model output and hinge positions of a tree with a single input.

### `plot_tree_1d`

```python
plot_tree_1d(
    tree: HingingHyperplaneTree,
    X: ArrayLike,
    y: ArrayLike,
    *,
    y_true: ArrayLike | None = None,
    feature_name: str = 'x',
) -> Any
```

A tree with one input, drawn as a tree: one small panel per node.

Every panel shows the samples that reach the node and the hinge fitted to them.
The two sides of the hinge are tinted.  In an internal node the left side is
passed on to the child drawn below on the left and the right side to the child on
the right; in a leaf the two sides are the two local models.  Panels of leaves
have a heavier frame.  The layout follows Figure 2.4 of Kenesei's thesis (2014).


**Parameters**

- `tree` (*fitted HingingHyperplaneTree with one input*)
- `X` (*array-like of shape (n_samples, 1)*)
- `y` (*array-like of shape (n_samples,)*)
- `y_true` (*array-like of shape (n_samples,), optional*)
  Noise-free values, drawn as a dashed line.
- `feature_name` (*str, default "x"*)
  Label of the horizontal axes.


**Returns**

- The matplotlib figure.

### `plot_regions_2d`

```python
plot_regions_2d(
    model: Any,
    lower: ArrayLike,
    upper: ArrayLike,
    *,
    X: ArrayLike | None = None,
    feature_names: Sequence[str] | None = None,
    annotate: bool = True,
    n_grid: int = 301,
    ax: Any = None,
) -> Any
```

Map of the regions in which a model with two inputs is linear.


**Parameters**

- `model` (*fitted estimator with a `local_models` method*)
  A `HingingHyperplaneTree` or an `AdditiveHingeRegressor` with two inputs.
- `lower`, `upper` (*array-like of shape (2,)*)
  Corners of the rectangle to draw.
- `X` (*array-like of shape (n_samples, 2), optional*)
  Data to show as dots.
- `feature_names` (*sequence of two str, optional*)
  Axis labels and names in the equations; `x1` and `x2` by default.
- `annotate` (*bool, default True*)
  Write the local model into each region when there are at most eight regions.
- `n_grid` (*int, default 301*)
  Points per axis at which the model is evaluated.
- `ax` (*matplotlib axes, optional*)


**Returns**

- The matplotlib axes.

### `plot_additive_units_1d`

```python
plot_additive_units_1d(
    model: AdditiveHingeRegressor,
    X: ArrayLike,
    y: ArrayLike | None = None,
) -> Any
```

An additive hinge model with one input, and the parts it is the sum of.

The upper panel shows the model (and the data, if `y` is given), the lower panel
the linear part and the contribution of every hinge unit.


**Returns**

- The matplotlib figure.

### `plot_simulation`

```python
plot_simulation(
    measured: ArrayLike,
    simulations: Mapping[str, ArrayLike],
    u: ArrayLike | None = None,
    *,
    window: slice | None = None,
    colors: Sequence[str] | None = None,
    y_label: str = 'output',
    u_label: str = 'input',
) -> Any
```

Measured output and the output of one or more models over time.


**Parameters**

- `measured` (*array-like of shape (n_samples,)*)
- `simulations` (*mapping from a label to an array of shape (n_samples,)*)
  For example the results of `free_run` for several models.
- `u` (*array-like of shape (n_samples,), optional*)
  Input signal, drawn in a second panel.
- `window` (*slice, optional*)
  Part of the record to draw.
- `colors` (*sequence of str, optional*)
  One colour per simulation; the palette `COLORS` in order by default.
- `y_label`, `u_label` (*str*)
  Axis labels.


**Returns**

- The matplotlib figure.

### `plot_closed_loop`

```python
plot_closed_loop(
    setpoint: ArrayLike,
    runs: Mapping[str, tuple[ArrayLike, ArrayLike]],
    *,
    colors: Sequence[str] | None = None,
    y_label: str = 'output',
    u_label: str = 'input',
) -> Any
```

Setpoint, controlled output and input of one or more closed-loop runs.


**Parameters**

- `setpoint` (*array-like of shape (n_steps,)*)
- `runs` (*mapping from a label to `(output, input)`*)
  For example the results of `run_closed_loop` for several controllers.
- `colors` (*sequence of str, optional*)
  One colour per run; the palette `COLORS` in order by default.
- `y_label`, `u_label` (*str*)
  Axis labels.


**Returns**

- The matplotlib figure.

### `plot_memberships`

```python
plot_memberships(
    model: NeuralRuleBase | GaussianRuleBase,
    lower: ArrayLike = 0.0,
    upper: ArrayLike = 1.0,
    *,
    feature_names: list[str] | None = None,
    n_grid: int = 400,
) -> Any
```

Plot the univariate membership functions of a rule base, one panel per input.

For a `NeuralRuleBase` every rule has its own colour in all panels; rules beyond
the sixth are grey.  The sets of a `GaussianRuleBase` share one colour.

Returns the matplotlib figure.

### `plot_error_reduction`

```python
plot_error_reduction(result: OLSResult, ax: Any = None) -> Any
```

Bar chart of error reduction ratios on a logarithmic axis, most important first.

The bars have the colours that `plot_memberships` and `plot_neuron_map` give
to the same rules.

### `plot_neuron_map`

```python
plot_neuron_map(
    coords: ArrayLike,
    labels: list[str] | None = None,
    ax: Any = None,
    *,
    share: float | None = None,
) -> Any
```

Scatter plot of the neuron map returned by `NeuralRuleBase.neuron_map`.

Neurons that fall on the same spot are drawn as rings around one another and their
labels are stacked.  `share`, the second value of
`neuron_map(return_share=True)`, is written under the map: it says how much of
the structure two axes keep, and so how far the map can be trusted.
