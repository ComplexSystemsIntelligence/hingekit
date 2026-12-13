# Getting started

## Installation

hingekit needs Python 3.10 or newer, NumPy, SciPy and scikit-learn 1.6 or newer.

```bash
pip install .            # from a copy of the project folder
pip install ".[plot]"    # adds matplotlib for the plotting helper
pip install ".[dev]"     # adds the test and lint tools
```

## Fit a hinge

The smallest model is one hinge: two planes and the line along which they meet.

```python
from hingekit import fit_hinge
from hingekit.datasets import make_hinge

X, y = make_hinge(300, noise=0.1, random_state=0)  # y = max(0.8 x, -1.2 x + 1) + noise
fit = fit_hinge(X, y, random_state=0)

print(fit.hinge.kind)  # "max"
print(fit.hinge.theta)  # one row per plane: slope, intercept
print(fit.rmse)  # close to the noise level
```

![Noisy samples of a V-shaped function with the fitted hinge drawn through them](img/hinge_quickstart.png)

<!-- numbers: 01_quickstart -->
*The fitted hinge. The kink is found at x = 0.495; the data were generated with it at 0.5. Drawn by `plotting.plot_hinge_tree_1d`.*

## Grow a tree

One hinge is a coarse model. A tree applies the idea again inside each of the two
regions.

```python
import numpy as np
from hingekit import HingingHyperplaneTree, rmse

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, size=(600, 2))
y = np.maximum(X[:, 0] + X[:, 1], 0.5 - X[:, 0] + 0.5 * X[:, 1])
y = y + np.maximum(0.0, X[:, 1] - 0.5 * X[:, 0] - 0.5)

tree = HingingHyperplaneTree(max_depth=2, random_state=0).fit(X, y)
print(tree.n_leaves_, rmse(y, tree.predict(X)))
```

## Read the model

```python
print(tree.describe(["x1", "x2"]))  # the tree as text
for row in tree.node_table():  # one dictionary per node
    print(row["node"], row["rmse"], row["condition"])
coef, intercept = tree.local_models(X[:3])  # the linear model valid at each sample
leaf = tree.apply(X[:3])  # the leaf each sample falls into
```

`local_models` returns the coefficients and the intercept of the plane that produces the
prediction at each sample, so `(coef * X).sum(axis=1) + intercept` equals
`tree.predict(X)`.

## Use it like any scikit-learn estimator

```python
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

scores = cross_val_score(HingingHyperplaneTree(max_depth=2, random_state=0), X, y, cv=5)
search = GridSearchCV(HingingHyperplaneTree(random_state=0), {"max_depth": [0, 1, 2, 3]}, cv=5).fit(
    X, y
)
pipe = make_pipeline(StandardScaler(), HingingHyperplaneTree(max_depth=2, random_state=0))
```

Inputs are standardised inside the estimators, so a scaler is not required; the reported
parameters are always in the units of the data. Data frames are accepted and their
column names are recorded in `feature_names_in_`.

## The other model: a sum of hinges

```python
from hingekit import AdditiveHingeRegressor

net = AdditiveHingeRegressor(n_hinges=3, random_state=0).fit(X, y)
print(rmse(y, net.predict(X)))
print(net.active(X[:3]))  # which hinges are switched on at each sample
```

The [concepts page](concepts.md) explains when to prefer which.

## Save and load

Fitted estimators are plain Python objects and can be stored with `pickle` or `joblib`,
as with scikit-learn.

```python
import pickle

restored = pickle.loads(pickle.dumps(tree))
assert np.array_equal(restored.predict(X), tree.predict(X))
```
