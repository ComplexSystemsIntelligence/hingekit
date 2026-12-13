"""Adaptive hinging hyperplanes: hinges on single inputs, combined by ``min``.

Xu, Huang and Wang (2009) took the forward-backward search of multivariate
adaptive regression splines (MARS, Friedman 1991) and replaced the product of
one-dimensional hinges by their minimum.  A basis function is then

.. math::

    B(x) = \\min\\{\\max(0, d_1 (x_{v_1} - k_1)), \\dots, \\max(0, d_q (x_{v_q} - k_q))\\},

which, unlike a product, is still piecewise linear.  The model is a weighted
sum of such functions.  Three properties make it a tool of its own:

* the search *selects inputs*: an input no basis function uses has no effect;
* the model splits into an ANOVA decomposition: terms of one input, of two
  inputs, and so on, each of which can be drawn and read separately;
* every knot lies on a coordinate axis, so a region reads "x1 above 0.3 and x2
  below 1.2", not as an oblique inequality.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.validation import check_is_fitted, validate_data

from ._utils import FloatArray, check_integer

__all__ = ["AdaptiveHingeRegressor", "BasisFunction"]


@dataclass(frozen=True)
class BasisFunction:
    """``min`` of one-dimensional hinges ``max(0, direction * (x[feature] - knot))``.

    The empty basis function is the constant 1.
    """

    features: tuple[int, ...] = ()
    knots: tuple[float, ...] = ()
    directions: tuple[int, ...] = ()

    @property
    def degree(self) -> int:
        return len(self.features)

    def factors(self, X: FloatArray) -> FloatArray:
        """Value of every one-dimensional hinge, shape ``(n_samples, degree)``."""
        cols = X[:, list(self.features)]
        return np.maximum(0.0, np.asarray(self.directions) * (cols - np.asarray(self.knots)))

    def __call__(self, X: FloatArray) -> FloatArray:
        if not self.features:
            return np.ones(X.shape[0])
        return self.factors(X).min(axis=1)

    def extended(self, feature: int, knot: float, direction: int) -> BasisFunction:
        return BasisFunction(
            (*self.features, feature), (*self.knots, float(knot)), (*self.directions, direction)
        )

    def describe(self, names: list[str], digits: int = 3) -> str:
        if not self.features:
            return "1"
        parts = []
        for f, k, d in zip(self.features, self.knots, self.directions, strict=True):
            parts.append(
                f"({names[f]} - {k:.{digits}g})+" if d > 0 else f"({k:.{digits}g} - {names[f]})+"
            )
        return parts[0] if len(parts) == 1 else "min(" + ", ".join(parts) + ")"


def _gcv(sse: float, n_samples: int, n_terms: int, penalty: float) -> float:
    effective = n_terms + penalty * max(n_terms - 1, 0) / 2.0
    if effective >= n_samples:
        return np.inf
    return sse / n_samples / (1.0 - effective / n_samples) ** 2


class AdaptiveHingeRegressor(RegressorMixin, BaseEstimator):
    """Adaptive hinging hyperplanes (AHH): forward selection and backward deletion.

    Parameters
    ----------
    max_terms : int, default=21
        Largest number of basis functions (with the constant) after the
        forward pass.
    max_degree : int, default=2
        Largest number of inputs one basis function may combine.  1 gives an
        additive model, a sum of curves of single inputs.
    n_knots : int, default=10
        Candidate knots per input, placed at quantiles of the data.
    penalty : float, default=3.0
        Cost of a knot in the generalised cross-validation score that the
        backward pass minimises; larger values give smaller models.
    pruning : {"gcv", "lasso"}, default="gcv"
        How the forward model is cut back: stepwise deletion scored by GCV, or
        one Lasso path over the terms scored by GCV (faster with many terms).
    min_span : float, default=0.05
        A candidate hinge is tried only if it is non-zero for at least this
        fraction of the samples and zero for at least the same fraction.

    Attributes
    ----------
    basis_ : list of BasisFunction
        The basis functions that were kept; the first is the constant.
    coef_ : ndarray of shape (n_basis,)
    gcv_ : float
        Generalised cross-validation score of the final model.
    feature_importances_ : ndarray of shape (n_features,)
        Share of the variance of the output that the terms using each input
        account for (a term of two inputs counts for both); they sum to 1
        when any input is used.
    selected_features_ : ndarray of int
        Inputs that at least one basis function uses.

    References
    ----------
    J. Xu, X. Huang, S. Wang, "Adaptive hinging hyperplanes and its
    applications in dynamic system identification", Automatica 45(10),
    2325-2332, 2009.

    J. H. Friedman, "Multivariate adaptive regression splines", The Annals of
    Statistics 19(1), 1-67, 1991.
    """

    def __init__(
        self,
        max_terms: int = 21,
        *,
        max_degree: int = 2,
        n_knots: int = 10,
        penalty: float = 3.0,
        min_span: float = 0.05,
        pruning: str = "gcv",
    ) -> None:
        self.pruning = pruning
        self.max_terms = max_terms
        self.max_degree = max_degree
        self.n_knots = n_knots
        self.penalty = penalty
        self.min_span = min_span

    # ------------------------------------------------------------------ fitting
    def fit(self, X: ArrayLike, y: ArrayLike) -> AdaptiveHingeRegressor:
        """Build the model on ``(X, y)``."""
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=True)
        y = np.asarray(y, dtype=float)
        for name in ("max_terms", "max_degree", "n_knots"):
            check_integer(getattr(self, name), name)
        if self.max_terms < 1 or self.max_degree < 1 or self.n_knots < 1:
            raise ValueError("max_terms, max_degree and n_knots must be at least 1.")
        if not 0.0 <= self.min_span < 0.5:
            raise ValueError(f"min_span must lie in [0, 0.5), got {self.min_span}.")
        n_samples, n_features = X.shape
        levels = np.linspace(0.0, 1.0, self.n_knots + 2)[1:-1]
        knots = [np.unique(np.quantile(X[:, j], levels)) for j in range(n_features)]
        low = max(1, int(np.ceil(self.min_span * n_samples)))

        basis: list[BasisFunction] = [BasisFunction()]
        columns = [np.ones(n_samples)]
        # Orthonormal basis of the span of the chosen columns, and the residual.
        Q = np.ones((n_samples, 1)) / np.sqrt(n_samples)
        residual = y - y.mean()
        y_var = float(residual @ residual)
        while len(basis) + 2 <= self.max_terms and y_var > 0:
            best_gain, best = 0.0, None
            for parent_index, parent in enumerate(basis):
                if parent.degree >= self.max_degree:
                    continue
                parent_col = columns[parent_index]
                for feature in range(n_features):
                    if feature in parent.features:
                        continue
                    xk = X[:, feature][:, None] - knots[feature][None, :]
                    up = np.minimum(parent_col[:, None], np.maximum(0.0, xk))
                    down = np.minimum(parent_col[:, None], np.maximum(0.0, -xk))
                    for cand, direction in ((up, 1), (down, -1)):
                        nonzero = (cand > 0).sum(axis=0)
                        ok = (nonzero >= low) & (nonzero <= n_samples - low)
                        r = cand - Q @ (Q.T @ cand)
                        norm = np.einsum("ij,ij->j", r, r)
                        ok &= norm > 1e-10 * np.einsum("ij,ij->j", cand, cand).clip(1e-300)
                        gain = np.where(ok, (residual @ r) ** 2 / np.where(ok, norm, 1.0), 0.0)
                        j = int(np.argmax(gain))
                        if gain[j] > best_gain:
                            best_gain = float(gain[j])
                            best = (parent_index, feature, float(knots[feature][j]), direction)
            if best is None or best_gain <= 1e-12 * y_var:
                break
            parent_index, feature, knot, direction = best
            # A hinge enters with its mirror image, as in MARS.
            before = len(basis)
            for d in (direction, -direction):
                new = basis[parent_index].extended(feature, knot, d)
                col = new(X)
                r = col - Q @ (Q.T @ col)
                norm = float(r @ r)
                if norm <= 1e-10 * max(float(col @ col), 1e-300):
                    continue
                q = r / np.sqrt(norm)
                Q = np.column_stack([Q, q])
                residual = residual - q * float(q @ residual)
                basis.append(new)
                columns.append(col)
            if len(basis) == before:
                break

        # Backward pass: drop, one at a time, the term whose removal hurts least, and
        # keep the model with the best generalised cross-validation score.
        B = np.column_stack(columns)
        keep = list(range(len(basis)))

        def fit_subset(idx: list[int]) -> tuple[FloatArray, float]:
            coef, *_ = np.linalg.lstsq(B[:, idx], y, rcond=None)
            return coef, float(np.sum((y - B[:, idx] @ coef) ** 2))

        coef, sse = fit_subset(keep)
        best_keep, best_coef = list(keep), coef
        best_gcv = _gcv(sse, n_samples, len(keep), self.penalty)
        if self.pruning not in ("gcv", "lasso"):
            raise ValueError(f"pruning must be 'gcv' or 'lasso', got {self.pruning!r}.")
        if self.pruning == "lasso" and len(keep) > 1 and np.ptp(y) > 0:
            # Fast variant: one Lasso path over the candidate terms replaces the
            # stepwise deletion; the penalty is chosen by the same GCV score.
            from sklearn.linear_model import lasso_path

            spread = B[:, 1:].std(axis=0)
            usable = np.flatnonzero(spread > 0)
            Z = (B[:, 1:][:, usable] - B[:, 1:][:, usable].mean(axis=0)) / spread[usable]
            yc = y - y.mean()
            top = float(np.abs(Z.T @ yc).max()) / n_samples
            grid = top * np.logspace(0.0, -3.0, 40)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                _, path, _ = lasso_path(Z, yc, alphas=grid, max_iter=5000)
            tried = set()
            for column in path.T:
                idx = [0, *(1 + usable[np.flatnonzero(np.abs(column) > 1e-10)]).tolist()]
                if tuple(idx) in tried:
                    continue
                tried.add(tuple(idx))
                c, s_ = fit_subset(idx)
                score = _gcv(s_, n_samples, len(idx), self.penalty)
                if score <= best_gcv:
                    best_gcv, best_keep, best_coef = score, list(idx), c
            keep = [0]
        while len(keep) > 1:
            trials = []
            for position in range(1, len(keep)):
                idx = keep[:position] + keep[position + 1 :]
                c, s = fit_subset(idx)
                trials.append((s, idx, c))
            sse, keep, coef = min(trials, key=lambda t: t[0])
            score = _gcv(sse, n_samples, len(keep), self.penalty)
            if score <= best_gcv:
                best_gcv, best_keep, best_coef = score, list(keep), coef
        self.basis_ = [basis[i] for i in best_keep]
        self.coef_ = np.asarray(best_coef, dtype=float)
        self.gcv_ = float(best_gcv)

        contributions = B[:, best_keep] * self.coef_
        importance = np.zeros(n_features)
        for b, column in zip(self.basis_, contributions.T, strict=True):
            for f in set(b.features):
                importance[f] += float(np.var(column))
        total = importance.sum()
        self.feature_importances_ = importance / total if total > 0 else importance
        self.selected_features_ = np.flatnonzero(importance > 0)
        return self

    # --------------------------------------------------------------- prediction
    def basis_matrix(self, X: ArrayLike) -> FloatArray:
        """Values of the basis functions, shape ``(n_samples, n_terms)``."""
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        return np.column_stack([b(X) for b in self.basis_])

    def predict(self, X: ArrayLike) -> FloatArray:
        """Piecewise-linear prediction, shape ``(n_samples,)``."""
        return self.basis_matrix(X) @ self.coef_

    def local_models(self, X: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Affine model that is active at each sample.

        Inside a basis function the smallest of its hinges is the active one;
        if it is positive, the function is linear in that input there.
        """
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        coef = np.zeros_like(X)
        intercept = np.zeros(X.shape[0])
        rows = np.arange(X.shape[0])
        for b, weight in zip(self.basis_, self.coef_, strict=True):
            if not b.features:
                intercept += weight
                continue
            factors = b.factors(X)
            pick = factors.argmin(axis=1)
            on = factors[rows, pick] > 0
            feature = np.asarray(b.features)[pick]
            direction = np.asarray(b.directions)[pick]
            knot = np.asarray(b.knots)[pick]
            np.add.at(coef, (rows[on], feature[on]), weight * direction[on])
            intercept[on] -= weight * direction[on] * knot[on]
        return coef, intercept

    # --------------------------------------------------------------- inspection
    def anova_table(self, X: ArrayLike) -> list[dict[str, Any]]:
        """The model split by the inputs its terms use.

        One record per group of inputs, with the number of basis functions
        and the standard deviation of the group's contribution on ``X``, the
        largest first.
        """
        B = self.basis_matrix(X) * self.coef_
        groups: dict[tuple[int, ...], list[int]] = {}
        for i, b in enumerate(self.basis_):
            if b.features:
                groups.setdefault(tuple(sorted(set(b.features))), []).append(i)
        table = [
            {"features": key, "n_terms": len(idx), "std": float(np.std(B[:, idx].sum(axis=1)))}
            for key, idx in groups.items()
        ]
        return sorted(table, key=lambda row: -row["std"])

    def component(self, X: ArrayLike, features: tuple[int, ...]) -> FloatArray:
        """Contribution of the terms that use exactly the inputs ``features``."""
        B = self.basis_matrix(X) * self.coef_
        key = tuple(sorted(features))
        idx = [i for i, b in enumerate(self.basis_) if tuple(sorted(set(b.features))) == key]
        return B[:, idx].sum(axis=1) if idx else np.zeros(B.shape[0])

    def describe(self, feature_names: list[str] | None = None, digits: int = 3) -> str:
        """The model as a formula; ``(a)+`` stands for ``max(0, a)``."""
        check_is_fitted(self)
        names = feature_names or [f"x{j + 1}" for j in range(self.n_features_in_)]
        lines = []
        for b, weight in zip(self.basis_, self.coef_, strict=True):
            term = b.describe(names, digits)
            lines.append(f"{weight:+.{digits}g}" + ("" if term == "1" else f" * {term}"))
        return "y = " + "\n    ".join(lines)
