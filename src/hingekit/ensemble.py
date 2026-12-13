"""Boosted hinge trees.

A sum of piecewise-linear functions is piecewise linear.  Gradient boosting
with small hinge trees as base learners therefore gives a model that is more
accurate than one tree and still has an exact local linear model at every
point: the sum of the local models of its trees.  What is lost is the short
list of regions; the number of linear pieces grows with every stage.

Boosting oblique hinge trees was proposed as HRT-Boost by Li, Xu and Yan
(2026); the base learner here is the tree of this package.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data

from ._utils import FloatArray, check_integer
from .hinge import HingingHyperplaneTree

__all__ = ["HingeBoostingRegressor"]


class HingeBoostingRegressor(RegressorMixin, BaseEstimator):
    """Gradient boosting of hinging hyperplane trees for the squared error.

    Parameters
    ----------
    n_estimators : int, default=50
    learning_rate : float, default=0.1
    max_depth : int, default=1
        Depth of every tree; 0 boosts single hinges.
    subsample : float, default=1.0
        Fraction of the samples, drawn without replacement, each tree sees.
    n_iter_no_change : int, optional
        Stop when the error on a held-out tenth of the data has not improved
        for this many stages.
    method : {"newton", "fcrm", "hfa"}, default="newton"
        How the hinges are found; the damped Newton search is the fastest.
    tree_params : dict, optional
        Further parameters for :class:`HingingHyperplaneTree`.
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    init_ : float
        The mean of the target, the model before the first stage.
    estimators_ : list of HingingHyperplaneTree
    train_score_ : ndarray
        Mean squared error on the training samples after each stage.
    """

    def __init__(
        self,
        n_estimators: int = 50,
        *,
        learning_rate: float = 0.1,
        max_depth: int = 1,
        subsample: float = 1.0,
        n_iter_no_change: int | None = None,
        method: str = "newton",
        tree_params: dict[str, Any] | None = None,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.n_iter_no_change = n_iter_no_change
        self.method = method
        self.tree_params = tree_params
        self.random_state = random_state

    def fit(self, X: ArrayLike, y: ArrayLike) -> HingeBoostingRegressor:
        """Fit the stages on ``(X, y)``."""
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=True)
        y = np.asarray(y, dtype=float)
        check_integer(self.n_estimators, "n_estimators")
        if self.n_estimators < 1:
            raise ValueError(f"n_estimators must be at least 1, got {self.n_estimators}.")
        if not 0.0 < self.learning_rate <= 1.0:
            raise ValueError(f"learning_rate must lie in (0, 1], got {self.learning_rate}.")
        if not 0.0 < self.subsample <= 1.0:
            raise ValueError(f"subsample must lie in (0, 1], got {self.subsample}.")
        rng = check_random_state(self.random_state)
        n_samples = X.shape[0]
        train = np.arange(n_samples)
        held: np.ndarray | None = None
        if self.n_iter_no_change is not None and n_samples >= 20:
            order = rng.permutation(n_samples)
            held, train = order[: n_samples // 10], order[n_samples // 10 :]
        self.init_ = float(y[train].mean())
        current = np.full(n_samples, self.init_)
        self.estimators_: list[HingingHyperplaneTree] = []
        scores = []
        best_held, since = np.inf, 0
        size = max(1, round(self.subsample * train.size))
        for _ in range(self.n_estimators):
            idx = train if size == train.size else rng.choice(train, size=size, replace=False)
            tree = HingingHyperplaneTree(
                max_depth=self.max_depth,
                method=self.method,
                random_state=rng,
                **(self.tree_params or {}),
            ).fit(X[idx], y[idx] - current[idx])
            current += self.learning_rate * tree.predict(X)
            self.estimators_.append(tree)
            scores.append(float(np.mean((y[train] - current[train]) ** 2)))
            if held is not None:
                held_error = float(np.mean((y[held] - current[held]) ** 2))
                if held_error < best_held * (1 - 1e-6):
                    best_held, since = held_error, 0
                else:
                    since += 1
                    if since >= int(self.n_iter_no_change or 0):
                        break
        self.train_score_ = np.asarray(scores)
        return self

    def staged_predict(self, X: ArrayLike) -> Iterator[FloatArray]:
        """Yield the prediction after each stage."""
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        current = np.full(X.shape[0], self.init_)
        for tree in self.estimators_:
            current = current + self.learning_rate * tree.predict(X)
            yield current.copy()

    def predict(self, X: ArrayLike) -> FloatArray:
        """Piecewise-linear prediction, shape ``(n_samples,)``."""
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        out = np.full(X.shape[0], self.init_)
        for tree in self.estimators_:
            out += self.learning_rate * tree.predict(X)
        return out

    def local_models(self, X: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Affine model that is active at each sample: the sum over the stages."""
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        coef = np.zeros_like(X)
        intercept = np.full(X.shape[0], self.init_)
        for tree in self.estimators_:
            c, i = tree.local_models(X)
            coef += self.learning_rate * c
            intercept += self.learning_rate * i
        return coef, intercept
