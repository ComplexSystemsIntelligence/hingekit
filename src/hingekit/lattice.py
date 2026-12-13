"""Hinge models that divide the work: EHH networks, PARC and shared hinges.

* :class:`EHHRegressor`: the efficient hinging hyperplanes network of Xu, Tao,
  Li, Xi, Suykens and Wang (2020).  One-input hinges are the source nodes,
  minima of source nodes of different inputs are the intermediate nodes, and
  the output is a sparse linear combination chosen by the Lasso.
* :class:`PARCRegressor`: piecewise affine regression and classification of
  Bemporad (2023).  Samples are clustered, a linear model is fitted in every
  cluster, and the clusters are separated by a piecewise-linear function, the
  maximum of as many planes as there are clusters.
* :class:`MultiOutputHingeRegressor`: a sum of hinges whose hinges are shared
  by several outputs.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares
from sklearn.base import BaseEstimator, MultiOutputMixin, RegressorMixin
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LogisticRegression, lasso_path
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data

from ._utils import FloatArray, add_intercept

__all__ = ["EHHRegressor", "MultiOutputHingeRegressor", "PARCRegressor"]


# ----------------------------------------------------------------------------- EHH
class EHHRegressor(RegressorMixin, BaseEstimator):
    """Efficient hinging hyperplanes network with Lasso selection of its nodes.

    A *source node* is a one-input hinge ``max(0, x_j - beta)`` with a knot
    ``beta`` at a quantile of input ``j``.  An *intermediate node* is the
    minimum of two or more source nodes of different inputs, and expresses an
    interaction of those inputs.  The output is a linear combination of the
    nodes.  The structure is found in two stages: a first selection among the
    source nodes and a thin sample of interactions shows the inputs that
    matter; intermediate nodes are then drawn among those inputs, and a second
    selection keeps a sparse subset of all nodes, whose weights are
    re-estimated by least squares.  Each selection is a Lasso path followed by
    a backward pass, both scored by generalised cross-validation.

    The model is continuous and piecewise linear, and it decomposes like an
    analysis of variance: nodes on one input form a curve, nodes on two inputs
    an interaction surface.

    Parameters
    ----------
    n_knots : int, default=8
        Knots, and therefore source nodes, per input.
    n_intermediate : int, default=400
        Number of randomly drawn candidate intermediate nodes.
    max_degree : int, default=2
        Largest number of inputs in one intermediate node.
    alpha : float, optional
        Lasso penalty.  By default the whole Lasso path is computed and the
        support with the best generalised cross-validation score is kept.
    penalty : float, default=3.0
        Charge per node in the generalised cross-validation score.
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    nodes_ : list of tuple
        The selected nodes; each is a tuple of ``(feature, knot)`` pairs.
    coef_ : ndarray
    intercept_ : float
    alpha_ : float
    feature_importances_ : ndarray
    selected_features_ : ndarray
    """

    def __init__(
        self,
        n_knots: int = 8,
        *,
        n_intermediate: int = 400,
        max_degree: int = 2,
        alpha: float | None = None,
        penalty: float = 3.0,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.penalty = penalty
        self.n_knots = n_knots
        self.n_intermediate = n_intermediate
        self.max_degree = max_degree
        self.alpha = alpha
        self.random_state = random_state

    @staticmethod
    def _column(X: FloatArray, node: tuple[tuple[int, float], ...]) -> FloatArray:
        out = np.maximum(0.0, X[:, node[0][0]] - node[0][1])
        for feature, knot in node[1:]:
            out = np.minimum(out, np.maximum(0.0, X[:, feature] - knot))
        return out

    def _design(self, X: FloatArray, nodes: list[tuple[tuple[int, float], ...]]) -> FloatArray:
        if not nodes:
            return np.empty((X.shape[0], 0))
        return np.column_stack([self._column(X, node) for node in nodes])

    def _select(
        self, X: FloatArray, y: FloatArray, candidates: list[tuple[tuple[int, float], ...]]
    ) -> tuple[list[tuple[tuple[int, float], ...]], float]:
        """Lasso selection among candidate nodes; returns the kept nodes and the penalty."""
        n = X.shape[0]
        B = self._design(X, candidates)
        keep = B.std(axis=0) > 1e-12
        candidates = [c for c, k in zip(candidates, keep, strict=True) if k]
        B = B[:, keep]
        if B.shape[1] == 0:
            return [], 0.0
        Z = (B - B.mean(axis=0)) / B.std(axis=0)
        if self.alpha is not None:
            lasso = Lasso(alpha=self.alpha, max_iter=5000).fit(Z, y)
            support = np.flatnonzero(np.abs(lasso.coef_) > 1e-10)
            return [candidates[i] for i in support], float(self.alpha)
        # one Lasso path; every support is refitted by least squares and scored by
        # generalised cross-validation, which charges `penalty` per node
        yc = y - y.mean()
        top = float(np.abs(Z.T @ yc).max()) / n
        grid = top * np.logspace(0.0, -3.0, 40)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            _, path, _ = lasso_path(Z, yc, alphas=grid, max_iter=5000)
        best_score, support, alpha = np.inf, np.empty(0, dtype=int), float(grid[0])
        for a, column in zip(grid, path.T, strict=True):
            idx = np.flatnonzero(np.abs(column) > 1e-10)
            effective = 1 + idx.size * (1 + self.penalty) / 2
            if effective >= n:
                break
            design = np.column_stack([B[:, idx], np.ones(n)])
            solution, *_ = np.linalg.lstsq(design, y, rcond=None)
            sse = float(np.sum((y - design @ solution) ** 2))
            score = (sse / n) / (1.0 - effective / n) ** 2
            if score < best_score:
                best_score, support, alpha = score, idx, float(a)
        # backward pass: drop the node whose removal costs the least error for as
        # long as the score improves (the Lasso admits noise nodes next to true ones)
        idx = list(support)
        best_idx = list(idx)
        while idx:
            design = np.column_stack([B[:, idx], np.ones(n)])
            gram = np.linalg.pinv(design.T @ design)
            beta = gram @ (design.T @ y)
            sse = float(np.sum((y - design @ beta) ** 2))
            effective = 1 + len(idx) * (1 + self.penalty) / 2
            score = (sse / n) / (1.0 - effective / n) ** 2
            if score <= best_score:
                best_score, best_idx = score, list(idx)
            increase = beta[:-1] ** 2 / np.maximum(np.diag(gram)[:-1], 1e-300)
            idx.pop(int(np.argmin(increase)))
        return [candidates[i] for i in best_idx], alpha

    def fit(self, X: ArrayLike, y: ArrayLike) -> EHHRegressor:
        """Build the network on ``(X, y)``."""
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=True)
        y = np.asarray(y, dtype=float)
        if self.n_knots < 1 or self.max_degree < 1 or self.n_intermediate < 0:
            raise ValueError(
                "n_knots and max_degree must be at least 1, n_intermediate at least 0."
            )
        rng = check_random_state(self.random_state)
        n, d = X.shape
        levels = np.linspace(0.0, 1.0, self.n_knots + 2)[:-1]  # the minimum is a knot: a line
        sources: list[tuple[tuple[int, float], ...]] = []
        for j in range(d):
            for knot in np.unique(np.quantile(X[:, j], levels)):
                sources.append(((j, float(knot)),))
        if np.ptp(y) == 0:
            self.nodes_: list[tuple[tuple[int, float], ...]] = []
            self.coef_ = np.empty(0)
            self.intercept_, self.alpha_ = float(y.mean()), 0.0
        else:

            def draw(inputs: list[int], count: int) -> list[tuple[tuple[int, float], ...]]:
                by_feature = {f: [s for s in sources if s[0][0] == f] for f in inputs}
                drawn: dict[tuple[tuple[int, float], ...], None] = {}
                if len(inputs) >= 2 and self.max_degree >= 2:
                    for _ in range(count):
                        degree = int(rng.randint(2, min(self.max_degree, len(inputs)) + 1))
                        features = np.sort(rng.choice(inputs, size=degree, replace=False))
                        node = tuple(
                            by_feature[f][int(rng.randint(len(by_feature[f])))][0] for f in features
                        )
                        drawn[node] = None
                return list(drawn)

            # Stage 1: which inputs matter?  Select among the source nodes and a first,
            # thin sample of interactions of all inputs (an input may act only through
            # an interaction and would be missed by the source nodes alone).
            probe = sources + draw(list(range(d)), self.n_intermediate // 4)
            first, _ = self._select(X, y, probe)
            relevant = sorted({f for node in first for f, _ in node})
            # Stage 2: the interactions are drawn among the relevant inputs only.
            candidates = list(dict.fromkeys(sources + first + draw(relevant, self.n_intermediate)))
            self.nodes_, self.alpha_ = self._select(X, y, candidates)
            design = np.column_stack([self._design(X, self.nodes_), np.ones(n)])
            solution, *_ = np.linalg.lstsq(design, y, rcond=None)
            self.coef_, self.intercept_ = solution[:-1], float(solution[-1])
        importance = np.zeros(d)
        for node, weight in zip(self.nodes_, self.coef_, strict=True):
            spread = float(np.var(weight * self._column(X, node)))
            for feature, _ in node:
                importance[feature] += spread
        total = importance.sum()
        self.feature_importances_ = importance / total if total > 0 else importance
        self.selected_features_ = np.flatnonzero(importance > 0)
        return self

    def predict(self, X: ArrayLike) -> FloatArray:
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        return self._design(X, self.nodes_) @ self.coef_ + self.intercept_

    def local_models(self, X: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Affine model that is active at each sample: ``(coef, intercept)``."""
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        coef = np.zeros_like(X)
        intercept = np.full(X.shape[0], self.intercept_)
        rows = np.arange(X.shape[0])
        for node, weight in zip(self.nodes_, self.coef_, strict=True):
            parts = np.column_stack([X[:, f] - k for f, k in node])
            smallest = parts.argmin(axis=1)
            active = parts[rows, smallest] > 0
            features = np.array([f for f, _ in node])[smallest]
            knots = np.array([k for _, k in node])[smallest]
            np.add.at(coef, (rows[active], features[active]), weight)
            intercept[active] -= weight * knots[active]
        return coef, intercept

    def anova_table(self, feature_names: list[str] | None = None) -> list[dict[str, Any]]:
        """Nodes grouped by the inputs they use, with the number of nodes of each group."""
        check_is_fitted(self)
        names = feature_names or [f"x{j + 1}" for j in range(self.n_features_in_)]
        groups: dict[tuple[int, ...], int] = {}
        for node in self.nodes_:
            key = tuple(f for f, _ in node)
            groups[key] = groups.get(key, 0) + 1
        return [
            {"inputs": " * ".join(names[f] for f in key), "degree": len(key), "n_nodes": count}
            for key, count in sorted(groups.items(), key=lambda item: (len(item[0]), item[0]))
        ]


# ---------------------------------------------------------------------------- PARC
class PARCRegressor(RegressorMixin, BaseEstimator):
    """Piecewise affine regression with a piecewise-linear partition (PARC).

    The input space is divided into ``n_regions`` polyhedra by a piecewise-
    linear separator: region ``j`` is where ``omega_j^T x + gamma_j`` is the
    largest of the ``n_regions`` scores.  A linear model holds in every region.
    The algorithm alternates three steps until the assignment of the samples
    stops changing: ridge regression in every cluster, a multinomial logistic
    fit of the separator to the cluster labels, and re-assignment of each
    sample to the cluster ``j`` that minimises

    ``(y - a_j^T x - b_j)^2 / s^2 + sigma * (max_h score_h(x) - score_j(x))``,

    the fit error plus the cost of lying on the wrong side of the separator.

    The model is piecewise linear but, unlike a sum of hinges, it need not be
    continuous across the region boundaries.

    Parameters
    ----------
    n_regions : int, default=4
    sigma : float, default=1.0
        Weight of the separation term; ``0`` clusters on the fit error alone.
    alpha : float, default=1e-3
        Ridge penalty of the local models.
    max_iter : int, default=30
    n_init : int, default=3
        Number of starts; the partition with the smallest training error is
        kept.  The first start clusters local planes fitted through every
        sample and its neighbours, the second clusters the inputs, the others
        cluster inputs and output together.
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    planes_ : ndarray of shape (n_regions, n_features + 1)
        Local models, intercept last.
    separator_ : ndarray of shape (n_regions, n_features + 1)
        The scores ``[omega_j, gamma_j]``.
    n_regions_ : int
        Regions left after empty clusters were removed.
    n_iter_ : int
    """

    def __init__(
        self,
        n_regions: int = 4,
        *,
        sigma: float = 1.0,
        alpha: float = 1e-3,
        max_iter: int = 30,
        n_init: int = 3,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.n_regions = n_regions
        self.sigma = sigma
        self.alpha = alpha
        self.max_iter = max_iter
        self.n_init = n_init
        self.random_state = random_state

    def _run(
        self, Xs: FloatArray, y: FloatArray, seed: int, start: int
    ) -> tuple[float, FloatArray, FloatArray, int]:
        n, d = Xs.shape
        Xe = add_intercept(Xs)
        K = min(self.n_regions, n)
        ys = (y - y.mean()) / (y.std() + 1e-12)
        if start == 0:
            # local models: a plane through every sample and its neighbours; samples
            # whose planes agree belong together (Ferrari-Trecate et al., 2003)
            k = min(n, max(3 * (d + 1), 12))
            _, neighbours = NearestNeighbors(n_neighbors=k).fit(Xs).kneighbors(Xs)
            local = np.empty((n, d + 1))
            for i in range(n):
                local[i] = np.linalg.lstsq(Xe[neighbours[i]], ys[neighbours[i]], rcond=None)[0]
            spread = local.std(axis=0)
            features = local / np.where(spread > 0, spread, 1.0)
        elif start == 1:
            features = Xs
        else:
            features = np.column_stack([Xs, ys])
        labels = KMeans(K, n_init=1, random_state=seed).fit_predict(features)
        minimum = d + 2
        planes = np.zeros((K, d + 1))
        separator = np.zeros((K, d + 1))
        iteration = 0
        for iteration in range(1, self.max_iter + 1):  # noqa: B007
            alive = [j for j in range(K) if (labels == j).sum() >= minimum]
            if not alive:
                alive, labels = [0], np.zeros(n, dtype=int)
            labels = np.array([alive.index(j) if j in alive else -1 for j in labels])
            K = len(alive)
            planes = np.zeros((K, d + 1))
            for j in range(K):
                A = Xe[labels == j]
                reg = self.alpha * np.eye(d + 1)
                reg[-1, -1] = 0.0
                planes[j] = np.linalg.solve(A.T @ A + reg, A.T @ y[labels == j])
            errors = (y[:, None] - Xe @ planes.T) ** 2
            orphan = labels < 0
            labels[orphan] = errors[orphan].argmin(axis=1)
            if K == 1:
                separator = np.zeros((1, d + 1))
                break
            logistic = LogisticRegression(C=10.0, max_iter=300).fit(Xs, labels)
            if K == 2:
                w = np.vstack([-logistic.coef_[0], logistic.coef_[0]]) / 2
                g = np.array([-logistic.intercept_[0], logistic.intercept_[0]]) / 2
            else:
                w, g = logistic.coef_, logistic.intercept_
            separator = np.column_stack([w, g])
            scores = Xe @ separator.T
            s2 = float(np.mean(errors[np.arange(n), labels])) + 1e-12
            cost = errors / s2 + self.sigma * (scores.max(axis=1, keepdims=True) - scores)
            new = cost.argmin(axis=1)
            if np.array_equal(new, labels):
                break
            labels = new
        region = (Xe @ separator.T).argmax(axis=1)
        sse = float(np.sum((y - np.einsum("ij,ij->i", Xe, planes[region])) ** 2))
        return sse, planes, separator, iteration

    def fit(self, X: ArrayLike, y: ArrayLike) -> PARCRegressor:
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=True)
        y = np.asarray(y, dtype=float)
        if self.n_regions < 1 or self.sigma < 0 or self.n_init < 1:
            raise ValueError("n_regions and n_init must be at least 1, sigma non-negative.")
        mean, scale = X.mean(axis=0), X.std(axis=0)
        scale = np.where(scale > 0, scale, 1.0)
        Xs = (X - mean) / scale
        rng = check_random_state(self.random_state)
        best: tuple[float, FloatArray, FloatArray, int] | None = None
        for start in range(self.n_init):
            run = self._run(Xs, y, int(rng.randint(0, 2**31 - 1)), start)
            if best is None or run[0] < best[0]:
                best = run
        assert best is not None
        _, planes, separator, self.n_iter_ = best

        def to_original(theta: FloatArray) -> FloatArray:
            w = theta[:, :-1] / scale
            return np.column_stack([w, theta[:, -1] - w @ mean])

        self.planes_, self.separator_ = to_original(planes), to_original(separator)
        self.n_regions_ = int(self.planes_.shape[0])
        return self

    def apply(self, X: ArrayLike) -> np.ndarray:
        """Index of the region of every sample."""
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        return np.asarray((add_intercept(X) @ self.separator_.T).argmax(axis=1))

    def predict(self, X: ArrayLike) -> FloatArray:
        region = self.apply(X)
        X = np.asarray(X, dtype=float)
        return np.einsum("ij,ij->i", add_intercept(X), self.planes_[region])

    def local_models(self, X: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Affine model that is active at each sample: ``(coef, intercept)``."""
        params = self.planes_[self.apply(X)]
        return params[:, :-1], params[:, -1]


# -------------------------------------------------------------------- shared hinges
class MultiOutputHingeRegressor(MultiOutputMixin, RegressorMixin, BaseEstimator):
    """A sum of hinges for several outputs that share the hinges.

    ``y_o(x) = x_e^T theta_o + sum_k c_ok max(0, x_e^T w_k)`` for every output
    ``o``.  The hinges ``w_k`` are common, so all outputs change their local
    model at the same boundaries and the model has one set of linear regions;
    only the weights ``c_ok`` and the linear parts differ.  For fixed hinges
    the weights follow from least squares, so only the hinges are searched
    (variable projection).

    Parameters
    ----------
    n_hinges : int, default=4
    n_restarts : int, default=3
    max_nfev : int, default=200
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    hinges_ : ndarray of shape (n_hinges, n_features + 1)
    coef_ : ndarray of shape (n_outputs, n_features + 1 + n_hinges)
        Per output: the linear part (intercept last), then the hinge weights.
    cost_ : float
    """

    def __init__(
        self,
        n_hinges: int = 4,
        *,
        n_restarts: int = 3,
        max_nfev: int = 200,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.n_hinges = n_hinges
        self.n_restarts = n_restarts
        self.max_nfev = max_nfev
        self.random_state = random_state

    @staticmethod
    def _features(Xe: FloatArray, W: FloatArray) -> FloatArray:
        return np.column_stack([Xe, np.maximum(0.0, Xe @ W.T)])

    def fit(self, X: ArrayLike, y: ArrayLike) -> MultiOutputHingeRegressor:
        X, y = validate_data(self, X, y, dtype=np.float64, multi_output=True, y_numeric=True)
        Y = np.asarray(y, dtype=float)
        self._single = Y.ndim == 1
        Y = Y.reshape(X.shape[0], -1)
        if self.n_hinges < 1 or self.n_restarts < 1:
            raise ValueError("n_hinges and n_restarts must be at least 1.")
        mean, scale = X.mean(axis=0), X.std(axis=0)
        scale = np.where(scale > 0, scale, 1.0)
        Xe = add_intercept((X - mean) / scale)
        y_scale = np.where(Y.std(axis=0) > 0, Y.std(axis=0), 1.0)
        Ys = Y / y_scale
        n, d1 = Xe.shape
        K = self.n_hinges
        rng = check_random_state(self.random_state)

        def residual(w: FloatArray) -> FloatArray:
            F = self._features(Xe, w.reshape(K, d1))
            C, *_ = np.linalg.lstsq(F, Ys, rcond=None)
            return (F @ C - Ys).ravel()

        best_cost, best_w = np.inf, np.zeros(K * d1)
        for _ in range(self.n_restarts):
            start = rng.normal(size=(K, d1))
            anchors = Xe[rng.randint(0, n, size=K)]
            start[:, -1] = -np.einsum("ij,ij->i", start[:, :-1], anchors[:, :-1])
            result = least_squares(residual, start.ravel(), max_nfev=self.max_nfev)
            if result.cost < best_cost:
                best_cost, best_w = float(result.cost), result.x
        W = best_w.reshape(K, d1)
        C, *_ = np.linalg.lstsq(self._features(Xe, W), Ys, rcond=None)
        C = (C * y_scale).T  # (n_outputs, d1 + K)

        def to_original(theta: FloatArray) -> FloatArray:
            w = theta[:, :-1] / scale
            return np.column_stack([w, theta[:, -1] - w @ mean])

        self.hinges_ = to_original(W)
        self.coef_ = np.column_stack([to_original(C[:, :d1]), C[:, d1:]])
        self.cost_ = best_cost
        return self

    def active(self, X: ArrayLike) -> np.ndarray:
        """Boolean matrix of shape ``(n_samples, n_hinges)``: which hinges are active."""
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        return np.asarray(add_intercept(X) @ self.hinges_.T > 0)

    def predict(self, X: ArrayLike) -> FloatArray:
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        out = self._features(add_intercept(X), self.hinges_) @ self.coef_.T
        return out[:, 0] if self._single else out

    def local_models(self, X: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Local models of all outputs.

        Returns ``(coef, intercept)`` with shapes ``(n_samples, n_outputs,
        n_features)`` and ``(n_samples, n_outputs)``.
        """
        d1 = self.n_features_in_ + 1
        active = self.active(X).astype(float)
        params = self.coef_[None, :, :d1] + np.einsum(
            "nk,ok,kj->noj", active, self.coef_[:, d1:], self.hinges_
        )
        return params[:, :, :-1], params[:, :, -1]
