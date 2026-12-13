# Concepts

## The hinge function

A hinge function is made of two hyperplanes joined along their intersection:

$$
h(\mathbf{x}) = \max\left(\mathbf{x}_e^T\boldsymbol\theta_1,\ \mathbf{x}_e^T\boldsymbol\theta_2\right)
\quad\text{or}\quad
\min\left(\mathbf{x}_e^T\boldsymbol\theta_1,\ \mathbf{x}_e^T\boldsymbol\theta_2\right),
\qquad \mathbf{x}_e = [\mathbf{x}^T\ 1]^T .
$$

The set where the two planes are equal, $\mathbf{x}_e^T(\boldsymbol\theta_1-\boldsymbol\theta_2)=0$,
is the *hinge*. It divides the input space into two half-spaces, and in each of them one
linear model holds. A hinge is therefore the smallest possible nonlinear model that is
still made of linear models: two operating regions, one local model in each, continuous
where they meet.

Throughout the package a plane is stored as its coefficients followed by the intercept.

## Hinges and rectified linear units

The rectified linear unit of neural networks, $\max(0, \mathbf{w}^T\mathbf{x} + b)$, is
a hinge whose second plane is zero. Conversely, any hinge is a plane plus a rectified
linear unit:

$$
\max(a, b) = b + \max(0,\ a - b), \qquad \min(a, b) = b - \max(0,\ b - a).
$$

Hinging hyperplanes were introduced for regression by Breiman in 1993; the rectified
linear unit became the standard activation of deep networks about twenty years later.
The two literatures describe the same function. hingekit uses the older vocabulary
because it puts the local linear models, which are what an engineer reads and a
controller uses, at the centre.

## Two ways to build a model from hinges

**A sum of hinges.** Every hinge extends over the whole input space and the model is

$$
f(\mathbf x) = \mathbf x_e^T\boldsymbol\theta_0
  + \sum_{k=1}^{K} s_k \max\bigl(0,\; s_k\,\mathbf x_e^T\mathbf w_k\bigr),
  \qquad s_k \in \{+1, -1\}.
$$

This is `AdditiveHingeRegressor`. Read as a network it has one hidden layer of $K$
rectified linear units, output weights $\pm 1$ and a linear skip connection
$\boldsymbol\theta_0$. All parameters are estimated together.

**A tree of hinges.** The hinge of the root splits the data into the regions of its two
planes; each region gets a hinge of its own, and so on. This is
`HingingHyperplaneTree`. Every hinge is confined to the region its parent assigned to
it, and the hinges are estimated one node at a time.

| | Sum of hinges | Tree of hinges |
|---|---|---|
| Parameters for $n$ inputs | $(K+1)(n+1)$ | $2(n+1)$ per leaf |
| Estimation | One non-convex problem in all parameters, from several starts | One small problem per node |
| Regions with one linear model | Intersections of $K$ half-spaces, up to $2^K$, not listed | The leaves: listed, counted, two per leaf |
| Continuity | Continuous everywhere | Continuous within a leaf; may jump across a split made higher up |
| Typical strength | Accuracy per parameter, smooth simulation of dynamic systems | A model that can be read rule by rule; constraints on every local model |

Neither dominates. On the [benchmarks](benchmarks.md) the tree is more accurate on some
sets and the sum on others.

## How one hinge is found

Fitting a hinge is a non-smooth least-squares problem with local minima. hingekit finds
it in two stages.

1. **Fuzzy c-regression with two clusters.** The clustering alternates between
   estimating the two planes by membership-weighted least squares and updating the
   memberships from the prediction errors. Two regression planes found this way need
   not form a hinge, so a linear *crossing constraint* keeps the two cluster centres on
   opposite sides of the line where the planes meet. With the constraint, the
   estimation step is a small quadratic programme, which is also what makes further
   [constraints](guide/constraints.md) possible.
2. **Least-squares steps on the crisp partition.** The clustering minimises a fuzzy
   objective, but the model that is used is the crisp hinge. A few alternating steps
   (assign every sample to its plane, refit each plane on its samples) polish the
   planes for the function that will make the predictions. This alternation is the
   classical hinge-finding algorithm, which Pucar and Sjöberg (1998) showed to be a
   Newton method on the squared error.

The clustering supplies what the alternating algorithm lacks, a good starting
partition; the alternating steps supply what the clustering lacks, the exact objective.

### The estimation step in formulas

The derivation is Section 2.1 of Kenesei's thesis (2014); the numbers in brackets are
the equations of the thesis. Let $\mu_{i,k}$ be the membership of sample $k$ in cluster
$i \in \{1, 2\}$, $m$ the fuzziness exponent, $\mathbf X_e$ the matrix of the samples
$\mathbf x_{e,k}^T$ and $\boldsymbol\Phi_i =
\operatorname{diag}(\mu_{i,1}^m, \dots, \mu_{i,N}^m)$ the weights of cluster $i$.
Without constraints each plane is a weighted least-squares estimate of its own (2.11):

$$
\boldsymbol\theta_i = \left[\mathbf X_e^T\boldsymbol\Phi_i\mathbf X_e\right]^{-1}
\mathbf X_e^T\boldsymbol\Phi_i\,\mathbf y .
$$

Two planes estimated like this need not meet where the data are. The centre of
cluster $i$ (2.12),

$$
\mathbf v_i = \frac{\sum_k \mu_{i,k}^m\,\mathbf x_{e,k}}{\sum_k \mu_{i,k}^m},
$$

lies in the middle of the samples that plane $i$ describes. The planes meet between
the two centres when their difference has one sign at $\mathbf v_1$ and the other
at $\mathbf v_2$ (2.13):

$$
\mathbf v_1^T(\boldsymbol\theta_1 - \boldsymbol\theta_2) \le 0
\ \text{ and }\
\mathbf v_2^T(\boldsymbol\theta_1 - \boldsymbol\theta_2) \ge 0,
\qquad\text{or both signs reversed.}
$$

Either alternative is linear in the parameters. It is the *crossing constraint*, and
because it relates the two planes to each other it is a relative constraint (2.14):

$$
\boldsymbol\Lambda_{rel}
\begin{bmatrix}\boldsymbol\theta_1\\ \boldsymbol\theta_2\end{bmatrix} \le \mathbf 0,
\qquad
\boldsymbol\Lambda_{rel} = \pm\begin{bmatrix}\mathbf v_1^T & -\mathbf v_1^T\\
-\mathbf v_2^T & \mathbf v_2^T\end{bmatrix}.
$$

The two planes can then no longer be estimated one by one. With the stacked parameter
vector $\boldsymbol\theta = [\boldsymbol\theta_1^T\ \boldsymbol\theta_2^T]^T$ the
estimation step is the quadratic programme (2.16)-(2.19)

$$
\min_{\boldsymbol\theta}\ \tfrac12\,\boldsymbol\theta^T\mathbf H\,\boldsymbol\theta
 - \mathbf c^T\boldsymbol\theta
\quad\text{subject to}\quad \boldsymbol\Lambda\,\boldsymbol\theta \le \boldsymbol\omega,
$$

$$
\mathbf H = \begin{bmatrix}\mathbf X_e^T\boldsymbol\Phi_1\mathbf X_e & \mathbf 0\\
\mathbf 0 & \mathbf X_e^T\boldsymbol\Phi_2\mathbf X_e\end{bmatrix},
\qquad
\mathbf c = \begin{bmatrix}\mathbf X_e^T\boldsymbol\Phi_1\,\mathbf y\\
\mathbf X_e^T\boldsymbol\Phi_2\,\mathbf y\end{bmatrix},
$$

where $\boldsymbol\Lambda$ and $\boldsymbol\omega$ hold the crossing constraint and,
stacked above it, every inequality [constraint from prior knowledge](guide/constraints.md).
Equality constraints are removed beforehand by a change of variables.

The package follows these formulas with five details of its own.

- **Both alternatives of the crossing constraint are solved** in every step and one is
  kept: the one with the smaller clustering objective, or with `orientation="error"`
  the one whose hinge has the smaller squared error.
- **The inequalities are not strict**, so two coincident planes, that is a single linear
  model, are admissible.
- **The centres carry the weights $\mu^m$**, the same as the planes. The thesis prints
  (2.12) with $\mu$.
- **$\mathbf H$ and $\mathbf c$ are scaled differently.** The thesis writes
  $\mathbf H = 2\mathbf X'^T\boldsymbol\Phi\mathbf X'$ and
  $\mathbf c = -2\mathbf X'^T\boldsymbol\Phi\mathbf y'$ with a plus sign in the
  objective; the minimiser is the same.
- **The programme is solved in standardised inputs.** Constraints are given in the
  units of the data and converted.

With `estimation="global"` the same programme is solved for the membership-weighted
blend of the two planes, so $\mathbf H$ is no longer block-diagonal. With
`estimation="tls"` there is no quadratic programme and no constraint of any kind.

## Local linear models

Both estimators implement `local_models(X)`, which returns for every sample the
coefficients and the intercept of the linear model that produces the prediction there.
Three uses follow.

- **Reading.** A coefficient is a local sensitivity in the units of the data.
- **Checking.** Signs and magnitudes can be compared with what is known about the
  process, region by region.
- **Control.** A model-based controller needs a linear model at the current operating
  point. Here it is read off, not obtained by numerical differentiation; see
  [predictive control](guide/predictive-control.md).

## Rule bases from trained models

Two further methods start from a model that already exists and rewrite it.

- A **sigmoid neural network** with one hidden layer is, exactly, a fuzzy rule base:
  every hidden neuron is a rule whose membership functions are sigmoids. Written this
  way, its neurons can be ranked by what they contribute, removed, and compared with
  each other. See [neural networks as rule bases](guide/neural-network-rules.md).
- A **support vector regressor** with a Gaussian kernel is a fuzzy rule base with one
  rule per support vector, usually far too many to read. Three reduction steps bring it
  down to a handful. See
  [support vector regression as a rule base](guide/support-vector-rules.md).

The hinge models are interpretable by construction: they are built from pieces that can
be read. The rule-base methods make a black box readable after the fact. Both end at
the same kind of object, a short list of rules, each a simple model with a region
where it applies.

## Which model to choose

- Choose the **tree** when the model has to be read, documented or constrained, or when
  the number of regions should be explicit and small.
- Choose the **sum of hinges** when accuracy per parameter matters most, when the model
  will be simulated over long horizons, or as the reference a tree should be compared
  with.
- Fit **both**. They share an interface, and a large gap between them is itself
  information about the data.
- Use the **rule-base methods** when a neural network or a support vector model
  already exists and has to be explained or simplified, or when smooth local behaviour
  matters more than explicit linear pieces.
