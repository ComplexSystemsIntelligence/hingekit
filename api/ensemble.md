> A sum of piecewise-linear functions is piecewise linear. Gradient boosting with small hinge trees as base learners therefore gives a model that is more accurate than one tree and still has an exact local linear model at every…

Source: https://complexsystemsintelligence.github.io/hingekit/api/ensemble.html

# Boosting

Boosted hinge trees.

A sum of piecewise-linear functions is piecewise linear. Gradient boosting with small hinge trees as base learners therefore gives a model that is more accurate than one tree and still has an exact local linear model at every point: the sum of the local models of its trees. What is lost is the short list of regions; the number of linear pieces grows with every stage.

Boosting oblique hinge trees was proposed as HRT-Boost by Li, Xu and Yan (2026); the base learner here is the tree of this package.

Boosted ensembles of shallow hinge trees.

## Classes

| [`HingeBoostingRegressor`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ensemble.HingeBoostingRegressor.html#hingekit.ensemble.HingeBoostingRegressor)([n_estimators, ...]) | Gradient boosting of hinging hyperplane trees for the squared error. |
|---|---|
