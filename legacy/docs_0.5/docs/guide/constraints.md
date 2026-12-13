# Constraints from prior knowledge

What is known about a process is often a statement about its local linear models: more
heating cannot lower the temperature; the gain lies in a known range; the dynamics are
the same in every operating region. Each of these is a linear condition on the
parameters of a plane. Because a hinge is estimated by quadratic programming, such
conditions can be imposed exactly while the model is identified, at every node of a
tree, so that **every local model of the fitted tree satisfies them**. This is a
guarantee about the model, not a penalty that is traded against the fit. Constraints
that contradict each other, so that no model can satisfy them, raise a `ValueError`.

## Builders

The functions in `hingekit.constraints` return ready-made constraints.

| Function | Meaning | Pass as |
|---|---|---|
| `monotone(n_features, feature, increasing=True)` | No local model decreases (or increases) in one input | `constraints` |
| `coefficient_bounds(n_features, feature, lower=..., upper=...)` | The local sensitivity to one input stays in a range | `constraints` |
| `gain_bounds(n_y, n_u, lower=..., upper=...)` | The steady-state gain of every local model of a NARX model stays in a range | `constraints` |
| `shared_coefficients(n_features, features)` | Both planes of every hinge have the same coefficients for the listed inputs | `equality_constraints` |
| `combine(c1, c2, ...)` | Several constraints of the same kind at once | either |

```python
import numpy as np
from hingekit import HingingHyperplaneTree, constraints

rng = np.random.default_rng(0)
X = rng.uniform(0.0, 4.0, size=(60, 1))
y = 1.0 - np.exp(-1.5 * X[:, 0]) + 0.15 * rng.standard_normal(60)  # can only rise

free = HingingHyperplaneTree(max_depth=2, min_samples_leaf=6, random_state=0).fit(X, y)
bound = HingingHyperplaneTree(
    max_depth=2, min_samples_leaf=6, constraints=constraints.monotone(1, 0), random_state=0
).fit(X, y)

grid = np.linspace(0.0, 4.0, 400)[:, None]
free.local_models(grid)[0].min()  # negative: the unconstrained tree follows the noise
bound.local_models(grid)[0].min()  # zero or above, everywhere
```

<!-- numbers: 03_constraints -->
On this example the unconstrained tree has a smallest local slope of -3.07 and an RMSE
of 0.095 to the true curve; the monotone tree has a smallest slope of 0.000 and an RMSE
of 0.053 (`examples/03_constraints.py`).

The constraint is a statement about the local models: no plane of the tree falls. It is
not a statement about the tree as a whole. A tree is continuous inside a leaf and steps
from one leaf to the next, and the step is free. In the figure the monotone tree steps
up near x = 1.5 and falls nowhere.

<!-- numbers: 03_constraints -->
That is not the rule: on 40 other samples of the same curve, 27 of the monotone trees
fall somewhere, each time at a split. Where the model as a whole must not fall, check
the fitted tree on a grid of inputs:

```python
bool(np.all(np.diff(bound.predict(grid)) >= 0.0))  # True for this tree
```

![Sixty noisy samples of a saturating curve with two tree fits, one erratic and one that never falls](../img/constraints_monotone.png)

*The two trees and the curve the data came from. The step in the constrained tree is a property of the tree, which is continuous inside a leaf and not across a split.*

## Gain bounds for dynamic models

For a NARX plane $y(k) = \sum_i a_i\,y(k-i) + \sum_j b_j\,u(k-d-j+1) + c$ the
steady-state gain is

$$
K = \frac{\sum_j b_j}{1 - \sum_i a_i}.
$$

It is a ratio of parameters, but for $\sum_i a_i < 1$ the conditions $K \le K_{max}$
and $K \ge K_{min}$ are linear:

$$
\sum_j b_j + K_{max}\sum_i a_i \le K_{max}, \qquad
-\sum_j b_j - K_{min}\sum_i a_i \le -K_{min}.
$$

`gain_bounds` builds these rows and adds $\sum_i a_i \le 1 - \text{margin}$ so that the
assumption holds.

```python
from hingekit import narx_regressors
from hingekit.datasets import make_water_heater

record = make_water_heater(300, random_state=100)
noisy = record.y + 0.1 * np.random.default_rng(0).standard_normal(300)
Xd, yd = narx_regressors(noisy, record.u, n_y=2, n_u=2, delay=3)

tree = HingingHyperplaneTree(
    max_depth=1, constraints=constraints.gain_bounds(2, 2, lower=0.0, upper=42.0), random_state=0
).fit(Xd, yd)
```

<!-- numbers: 03_constraints; also 41.5 -->
Heating can only raise the outlet temperature of the simulated water heater, and the
steepest part of its static characteristic has a slope of about 41.5 degrees per unit
of heating signal. Over 20 short, noisy records, 15 unconstrained trees contain a local
model with a gain outside the range from 0 to 42, some of them by orders of magnitude;
none of the constrained trees does. The median free-run error is nearly the same with
and without the bounds, 0.726 and 0.720 degrees; record by record it is lower with the
bounds on 12, higher on 5 and the same on 3. The constraint guarantees plausible local
models. It does not promise a better simulation.

![Dot plot of the local gains for 20 records: without bounds many dots lie far outside the band from 0 to 42, with bounds all lie inside](../img/constraints_gains.png)

<!-- numbers: 03_constraints; also -60 60 -->
*Steady-state gains of the local models for the 20 records. Without bounds they reach from -627 to 2197; with bounds all lie between 0 and 42. The vertical axis is linear between -60 and 60 and logarithmic beyond.*

## Shared dynamics

```python
shared = constraints.shared_coefficients(4, [0, 1])  # the two lagged outputs
tree = HingingHyperplaneTree(max_depth=1, equality_constraints=shared, random_state=0).fit(Xd, yd)
```

Both planes of every hinge then have the same coefficients for $y(k-1)$ and $y(k-2)$.
The local models differ only in how they respond to the input, which is the structure
of a Hammerstein system: a static nonlinearity followed by linear dynamics.

## Three kinds of constraints

Kenesei's thesis (2014, Section 2.1) sorts linear constraints on local models by the
part of the model they hold for. With $\boldsymbol\theta_i$ the parameters of local
model $i$ of $c$:

| Kind | Form | Holds for |
|---|---|---|
| Local | $\boldsymbol\Lambda_i\boldsymbol\theta_i \le \boldsymbol\omega_i$ | one local model |
| Global | $\boldsymbol\Lambda_{gl}\boldsymbol\theta_i \le \boldsymbol\omega_{gl},\ i = 1, \dots, c$ | every local model |
| Relative | $\boldsymbol\Lambda_{rel,i,j}\,[\boldsymbol\theta_i^T\ \boldsymbol\theta_j^T]^T \le \boldsymbol\omega_{rel,i,j}$ | the parameters of two local models compared with each other |

All of them are rows of one system
$\boldsymbol\Lambda\boldsymbol\theta \le \boldsymbol\omega$ on the stacked
parameters, which is the constraint of the quadratic programme that estimates the
planes (see [the estimation step in formulas](../concepts.md#the-estimation-step-in-formulas)
in *Concepts*). A hinge has
$c = 2$ local models, its two planes, so the system has three groups of rows:

$$
\boldsymbol\Lambda =
\begin{bmatrix}
\begin{matrix}\boldsymbol\Lambda_1 & \mathbf 0\\ \mathbf 0 & \boldsymbol\Lambda_2\end{matrix}\\
\begin{matrix}\boldsymbol\Lambda_{gl} & \mathbf 0\\ \mathbf 0 & \boldsymbol\Lambda_{gl}\end{matrix}\\
\boldsymbol\Lambda_{rel}
\end{bmatrix},
\qquad
\boldsymbol\omega =
\begin{bmatrix}
\boldsymbol\omega_1\\ \boldsymbol\omega_2\\ \boldsymbol\omega_{gl}\\
\boldsymbol\omega_{gl}\\ \boldsymbol\omega_{rel}
\end{bmatrix}.
$$

In the package the three kinds look like this.

| Kind | In hingekit |
|---|---|
| Global | `monotone`, `coefficient_bounds` and `gain_bounds` write every row twice, once for each plane. A tree applies the constraints at every node, so they hold for every local model of the tree, not only for the two planes of one hinge. |
| Relative | `shared_coefficients` (an equality between the two planes), any row written by hand that touches both blocks, and the crossing constraint, which the package adds itself. |
| Local | A row written by hand that touches one block. It holds for one of the two planes; see below. |

Rows that treat the two planes differently need a word of care. Which of the two
planes of a hinge is the first is not a property of the model: the clustering numbers
its two clusters as the start happens to fall. Whenever a constraint tells the planes
apart, the fit therefore tries both numberings and keeps the better hinge, so the
result does not depend on the start, and the planes are returned in the order in which
the constraint holds as written:

<!-- numbers: page -->
```python
import numpy as np
from hingekit import fit_hinge

rng = np.random.default_rng(0)
x = rng.uniform(-1.0, 1.0, size=(200, 1))
y = np.abs(x[:, 0]) + 0.02 * rng.standard_normal(200)  # a V: slopes -1 and +1

local = np.zeros((1, 4))
local[0, 0] = -1.0  # slope of the first plane not negative
fit = fit_hinge(x, y, constraints=(local, np.zeros(1)), random_state=0)
fit.hinge.theta[:, 0]  # 0.99 and -1.01: the first plane is the rising branch
```

What such a row cannot do is name a region. "The slope of the first plane is not
negative" says that one of the two planes rises, wherever it lies; in a tree it says so
at every node. Knowledge about one region has to be expressed through the regressors.

For a model with one input a local model is a point in the plane of slope and
intercept, and a global constraint is a region of that plane in which every point has
to lie:

![Slope and intercept of the local models of two trees; the models of the constrained tree all lie in the half-plane of slopes that are not negative](../img/constraints_parameter_plane.png)

*The local models of the two trees of the first example in the plane of their
parameters, after Figure 2.3 of the thesis. The shaded half-plane is the global
constraint "the slope is not negative".*

<!-- numbers: 03_constraints -->
*Without the constraint 3 of the 7 local models have a negative slope. The constrained
tree has 3 different local models, two of them on the boundary, and none falls.*

## Writing constraints by hand

A constraint is a pair `(A, b)` on the stacked parameters of the two planes,

$$
\boldsymbol\theta = [\,a_1, \dots, a_n, c,\ \ a'_1, \dots, a'_n, c'\,],
$$

meaning $A\boldsymbol\theta \le b$ for `constraints` and $A\boldsymbol\theta = b$ for
`equality_constraints`, in the units of the data. A row that touches one block
constrains one plane; the same row on both blocks constrains both; a row that touches
both blocks relates the two planes to each other.

```python
A = np.zeros((1, 10))  # four inputs: five entries per plane
A[0, 2], A[0, 7] = 1.0, -1.0
relative = (A, np.zeros(1))  # coefficient of input 2: plane 1 <= plane 2
```

## Limits

- Constraints are not available with `estimation="tls"`.
- Constraints that cannot all be satisfied raise a `ValueError` when the model is fitted.
- A monotone constraint makes every local model monotone, not the tree across its splits.
- The same constraints apply at every node. Region-specific knowledge has to be
  expressed through the regressors.
- A constraint on one plane only does not single out a region; see
  [three kinds of constraints](#three-kinds-of-constraints).
- `AdditiveHingeRegressor` does not take constraints yet.
