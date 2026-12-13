"""Classification with hinge models.

Breiman (1993) already used hinging hyperplanes for classification by
regressing on class indicators.  Two estimators here follow that idea with a
proper probability model on top.

* :class:`AdditiveHingeClassifier`: the class scores are sums of hinges over
  the whole input space, turned into probabilities by the softmax.  The
  decision boundaries are piecewise linear, and inside a region the model is
  an ordinary multinomial logistic regression that can be read as such.
* :class:`HingeTreeClassifier`: a hinge splits the data where the class
  indicator bends, and every leaf holds a logistic regression of its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.utils import check_random_state
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from ._utils import (
    FloatArray,
    add_intercept,
    check_integer,
    planes_to_original,
    standardise,
)
from .hinge import HingeFunction, fit_hinge

__all__ = ["AdditiveHingeClassifier", "HingeTreeClassifier"]


class AdditiveHingeClassifier(ClassifierMixin, BaseEstimator):
    """Softmax classifier whose scores are sums of hinges.

    The score of class ``c`` is

    .. math::

        g_c(x) = x_e^T l_c + \\sum_{k=1}^{K} v_{ck} \\max(0, x_e^T w_k),

    a one-hidden-layer network of rectified linear units with a linear skip
    connection, trained by L-BFGS on the cross-entropy with an analytic
    gradient.  Inside a region in which the same hinges are active, the
    scores are linear and the model is a multinomial logistic regression.

    Parameters
    ----------
    n_hinges : int, default=4
    alpha : float, default=1e-3
        L2 penalty on the slopes and output weights, in standardised inputs.
    n_restarts : int, default=3
    max_iter : int, default=500
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    classes_ : ndarray
    hinges_ : ndarray of shape (n_hinges, n_features + 1)
        The hidden units ``w_k``, intercept last, in the units of the data.
    signs_ : ndarray of shape (n_hinges,)
        All +1; present so that the analysis tools treat the hidden layer like
        that of :class:`AdditiveHingeRegressor`.
    output_weights_ : ndarray of shape (n_classes, n_hinges)
    linear_ : ndarray of shape (n_classes, n_features + 1)
    loss_ : float
        Mean cross-entropy on the training data, without the penalty.
    """

    def __init__(
        self,
        n_hinges: int = 4,
        *,
        alpha: float = 1e-3,
        n_restarts: int = 3,
        max_iter: int = 500,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.n_hinges = n_hinges
        self.alpha = alpha
        self.n_restarts = n_restarts
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X: ArrayLike, y: ArrayLike) -> AdditiveHingeClassifier:
        """Train on ``(X, y)``."""
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        for name in ("n_hinges", "n_restarts", "max_iter"):
            check_integer(getattr(self, name), name)
        if self.n_hinges < 0 or self.n_restarts < 1:
            raise ValueError("n_hinges must be non-negative and n_restarts at least 1.")
        if self.alpha < 0:
            raise ValueError(f"alpha must be non-negative, got {self.alpha}.")
        self.classes_, y_index = np.unique(y, return_inverse=True)
        n_classes = len(self.classes_)
        rng = check_random_state(self.random_state)
        n_samples, n_features = X.shape
        n1, K = n_features + 1, int(self.n_hinges)
        Xs, mean, scale = standardise(X)
        Xe = add_intercept(Xs)
        if n_classes < 2:
            self.hinges_ = np.zeros((K, n1))
            self.signs_ = np.ones(K)
            self.output_weights_ = np.zeros((1, K))
            self.linear_ = np.zeros((1, n1))
            self.loss_ = 0.0
            self.n_iter_ = 0
            return self
        Y = np.eye(n_classes)[y_index]
        sizes = (K * n1, n_classes * K, n_classes * n1)
        slope_mask = np.ones(n1)
        slope_mask[-1] = 0.0

        def unpack(p: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
            a, b = sizes[0], sizes[0] + sizes[1]
            return p[:a].reshape(K, n1), p[a:b].reshape(n_classes, K), p[b:].reshape(n_classes, n1)

        def objective(p: FloatArray) -> tuple[float, FloatArray]:
            W, V, L = unpack(p)
            Z = Xe @ W.T
            H = np.maximum(Z, 0.0)
            scores = H @ V.T + Xe @ L.T
            logp = log_softmax(scores, axis=1)
            loss = -float(np.sum(Y * logp)) / n_samples
            G = (np.exp(logp) - Y) / n_samples
            gV = G.T @ H
            gL = G.T @ Xe
            gW = ((G @ V) * (Z > 0)).T @ Xe
            penalty = (
                0.5
                * self.alpha
                * (np.sum((W * slope_mask) ** 2) + np.sum(V**2) + np.sum((L * slope_mask) ** 2))
            )
            gW += self.alpha * W * slope_mask
            gV += self.alpha * V
            gL += self.alpha * L * slope_mask
            return loss + penalty, np.concatenate([gW.ravel(), gV.ravel(), gL.ravel()])

        best: tuple[float, FloatArray, int] | None = None
        for _ in range(self.n_restarts if K else 1):
            W0 = np.empty((K, n1))
            for k in range(K):
                direction = rng.normal(size=n_features)
                direction /= np.linalg.norm(direction) or 1.0
                level = np.quantile(Xs @ direction, rng.uniform(0.2, 0.8))
                W0[k] = np.append(direction, -level)
            start = np.concatenate(
                [W0.ravel(), 0.1 * rng.normal(size=sizes[1]), np.zeros(sizes[2])]
            )
            result = minimize(
                objective, start, jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter}
            )
            if best is None or result.fun < best[0]:
                best = (float(result.fun), result.x, int(result.nit))
        assert best is not None
        W, V, L = unpack(best[1])
        self.n_iter_ = best[2]
        scores = np.maximum(Xe @ W.T, 0.0) @ V.T + Xe @ L.T
        self.loss_ = -float(np.sum(Y * log_softmax(scores, axis=1))) / n_samples
        self.hinges_ = planes_to_original(W, mean, scale)
        self.signs_ = np.ones(K)
        self.output_weights_ = V
        self.linear_ = planes_to_original(L, mean, scale)
        return self

    def active(self, X: ArrayLike) -> np.ndarray:
        """Boolean matrix ``(n_samples, n_hinges)``: which hinges are active."""
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        return add_intercept(X) @ self.hinges_.T > 0

    def decision_function(self, X: ArrayLike) -> FloatArray:
        """Class scores, shape ``(n_samples, n_classes)``; for two classes the
        difference of the scores, shape ``(n_samples,)``."""
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        Xe = add_intercept(X)
        scores = np.maximum(Xe @ self.hinges_.T, 0.0) @ self.output_weights_.T + Xe @ self.linear_.T
        if len(self.classes_) == 2:
            return scores[:, 1] - scores[:, 0]
        return scores

    def predict_proba(self, X: ArrayLike) -> FloatArray:
        """Class probabilities, shape ``(n_samples, n_classes)``."""
        scores = self.decision_function(X)
        if len(self.classes_) == 1:
            return np.ones((scores.shape[0], 1))
        if scores.ndim == 1:
            scores = np.column_stack([np.zeros_like(scores), scores])
        return softmax(scores, axis=1)

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Most probable class of every sample."""
        check_is_fitted(self)
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def local_models(self, X: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """The linear scores that hold at each sample.

        Returns ``(coef, intercept)`` of shapes ``(n_samples, n_classes,
        n_features)`` and ``(n_samples, n_classes)``: the logistic regression
        that the model is in the region of the sample.
        """
        act = self.active(X).astype(float)
        params = self.linear_[None, :, :] + np.einsum(
            "nk,ck,kj->ncj", act, self.output_weights_, self.hinges_
        )
        return params[:, :, :-1], params[:, :, -1]


@dataclass
class _ClassNode:
    node_id: int
    depth: int
    n_samples: int
    counts: FloatArray
    hinge: HingeFunction | None = None
    model: Any = None
    present: np.ndarray | None = None
    left: _ClassNode | None = field(default=None, repr=False)
    right: _ClassNode | None = field(default=None, repr=False)

    @property
    def is_leaf(self) -> bool:
        return self.left is None


class HingeTreeClassifier(ClassifierMixin, BaseEstimator):
    """Tree with hinge splits and a logistic regression in every leaf.

    At a node the indicator of the node's most frequent class is modelled by
    a hinge (:func:`hingekit.fit_hinge`).  The hinge lies where the share of
    that class changes its trend, and it splits the node into two regions.  A
    split is kept if it lowers the weighted Gini impurity or the children can
    be told apart better by their own logistic models.  Every leaf then gets
    a multinomial logistic regression on its samples.

    Parameters
    ----------
    max_depth : int, default=2
    min_samples_leaf : int, optional
        Defaults to ``5 * (n_features + 1)``.
    C : float, default=1.0
        Inverse regularisation strength of the leaf models.
    n_init : int, default=3
        Starts of the hinge identification at each node.
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    classes_ : ndarray
    nodes_ : list
        All nodes in breadth-first order.
    n_leaves_, depth_ : int
    """

    def __init__(
        self,
        max_depth: int = 2,
        *,
        min_samples_leaf: int | None = None,
        C: float = 1.0,
        n_init: int = 3,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.C = C
        self.n_init = n_init
        self.random_state = random_state

    def _leaf_model(self, node: _ClassNode, X: FloatArray, y: np.ndarray) -> None:
        present = np.unique(y)
        node.present = present
        if len(present) > 1 and X.shape[0] > X.shape[1] + 1:
            node.model = LogisticRegression(C=self.C, max_iter=500).fit(X, y)

    def fit(self, X: ArrayLike, y: ArrayLike) -> HingeTreeClassifier:
        """Grow the tree on ``(X, y)``."""
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        check_integer(self.max_depth, "max_depth")
        if self.max_depth < 0:
            raise ValueError(f"max_depth must be non-negative, got {self.max_depth}.")
        self.classes_, y_index = np.unique(y, return_inverse=True)
        n_classes = len(self.classes_)
        n_features = X.shape[1]
        min_leaf = (
            5 * (n_features + 1) if self.min_samples_leaf is None else int(self.min_samples_leaf)
        )
        rng = check_random_state(self.random_state)

        def gini(counts: FloatArray) -> float:
            total = counts.sum()
            return float(total - (counts**2).sum() / total) if total > 0 else 0.0

        def make(idx: np.ndarray, depth: int) -> _ClassNode:
            counts = np.bincount(y_index[idx], minlength=n_classes).astype(float)
            return _ClassNode(-1, depth, idx.size, counts)

        root = make(np.arange(X.shape[0]), 0)
        queue = [(root, np.arange(X.shape[0]))]
        nodes: list[_ClassNode] = []
        while queue:
            node, idx = queue.pop(0)
            node.node_id = len(nodes)
            nodes.append(node)
            pure = np.count_nonzero(node.counts) < 2
            if node.depth < self.max_depth and not pure and idx.size >= 2 * min_leaf:
                indicator = (y_index[idx] == int(node.counts.argmax())).astype(float)
                fit = fit_hinge(
                    X[idx], indicator, n_init=self.n_init, min_side=min_leaf, random_state=rng
                )
                if not fit.hinge.is_linear:
                    mask = fit.hinge.first_plane_active(X[idx])
                    if min(int(mask.sum()), int((~mask).sum())) >= min_leaf:
                        left, right = (
                            make(idx[mask], node.depth + 1),
                            make(idx[~mask], node.depth + 1),
                        )
                        if gini(left.counts) + gini(right.counts) < gini(node.counts) - 1e-12:
                            node.hinge, node.left, node.right = fit.hinge, left, right
                            queue.extend([(left, idx[mask]), (right, idx[~mask])])
                            continue
            self._leaf_model(node, X[idx], y_index[idx])
        self.tree_ = root
        self.nodes_ = nodes
        self.n_leaves_ = sum(node.is_leaf for node in nodes)
        self.depth_ = max(node.depth for node in nodes)
        return self

    def apply(self, X: ArrayLike) -> np.ndarray:
        """Node id of the leaf every sample falls into."""
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        leaf_of = np.zeros(X.shape[0], dtype=int)
        stack = [(self.tree_, np.arange(X.shape[0]))]
        while stack:
            node, idx = stack.pop()
            if node.left is None or node.right is None or node.hinge is None or idx.size == 0:
                leaf_of[idx] = node.node_id
                continue
            mask = node.hinge.first_plane_active(X[idx])
            stack.append((node.left, idx[mask]))
            stack.append((node.right, idx[~mask]))
        return leaf_of

    def predict_proba(self, X: ArrayLike) -> FloatArray:
        """Class probabilities, shape ``(n_samples, n_classes)``."""
        leaf_of = self.apply(X)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        proba = np.zeros((X.shape[0], len(self.classes_)))
        for node_id in np.unique(leaf_of):
            node = self.nodes_[node_id]
            idx = leaf_of == node_id
            if node.model is None:
                proba[idx] = node.counts / node.counts.sum()
            else:
                proba[np.ix_(idx, node.present)] = node.model.predict_proba(X[idx])
        return proba

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Most probable class of every sample."""
        check_is_fitted(self)
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def local_models(self, X: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """The linear class scores that hold at each sample.

        Returns ``(coef, intercept)`` of shapes ``(n_samples, n_classes,
        n_features)`` and ``(n_samples, n_classes)``: the logistic model of
        the leaf of the sample.  A leaf without a model has zero coefficients
        and the logarithms of its class shares as intercepts; a class that is
        absent from a leaf has the intercept ``-30``.
        """
        leaf_of = self.apply(X)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        n_classes = len(self.classes_)
        coef = np.zeros((X.shape[0], n_classes, X.shape[1]))
        intercept = np.full((X.shape[0], n_classes), -30.0)
        for node_id in np.unique(leaf_of):
            node = self.nodes_[node_id]
            rows = leaf_of == node_id
            if node.model is None:
                share = node.counts / node.counts.sum()
                intercept[rows] = np.log(np.maximum(share, np.exp(-30.0)))
                continue
            w, b = node.model.coef_, node.model.intercept_
            if w.shape[0] == 1:  # two classes: scores -z/2 and +z/2
                w, b = np.vstack([-w[0], w[0]]) / 2.0, np.array([-b[0], b[0]]) / 2.0
            for k, cls in enumerate(node.present):
                coef[rows, cls] = w[k]
                intercept[rows, cls] = b[k]
        return coef, intercept

    def describe(self, feature_names: list[str] | None = None, digits: int = 3) -> str:
        """The splits of the tree and the class counts of its leaves, as text."""
        check_is_fitted(self)
        names = feature_names or [f"x{j + 1}" for j in range(self.n_features_in_)]

        def side(node: _ClassNode) -> str:
            assert node.hinge is not None
            d = node.hinge.theta[0] - node.hinge.theta[1]
            if node.hinge.kind == "min":
                d = -d
            terms = " ".join(f"{c:+.{digits}g}*{n}" for c, n in zip(d[:-1], names, strict=True))
            return f"{terms} {d[-1]:+.{digits}g} >= 0"

        lines: list[str] = []

        def walk(node: _ClassNode, indent: str) -> None:
            counts = ", ".join(
                f"{c}: {int(k)}" for c, k in zip(self.classes_, node.counts, strict=True)
            )
            if node.left is None or node.right is None:
                kind = "logistic model" if node.model is not None else "class shares"
                lines.append(f"{indent}leaf {node.node_id} [{counts}] -> {kind}")
                return
            lines.append(f"{indent}node {node.node_id} [{counts}]: if {side(node)}")
            walk(node.left, indent + "    ")
            lines.append(f"{indent}else")
            walk(node.right, indent + "    ")

        walk(self.tree_, "")
        return "\n".join(lines)
