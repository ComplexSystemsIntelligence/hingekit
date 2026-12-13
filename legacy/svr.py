"""Fuzzy rule bases from support vector regression, and their reduction.

A support vector regressor with a Gaussian kernel is structurally a zero-order
Takagi-Sugeno fuzzy model: every support vector is a rule whose antecedent is
a product of univariate Gaussian membership functions centred on the vector's
coordinates, and whose consequent is its dual coefficient.  The rule base is
usually far too large to read, so Kenesei and Abonyi (2012) reduce it in three
steps: the reduced set method, merging of similar fuzzy sets, and rule
selection by orthogonal least squares.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.svm import SVR
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data

from ._utils import FloatArray, as_2d, rmse
from .fuzzy import merge_similar_values
from .ols import OLSResult, forward_selection

__all__ = [
    "GaussianRuleBase",
    "InterpretableSVR",
    "gaussian_kernel",
    "merge_fuzzy_sets",
    "reduced_set",
    "refit_consequents",
    "select_rules",
]


def gaussian_kernel(A: ArrayLike, B: ArrayLike, sigma: float) -> FloatArray:
    r"""Gaussian kernel matrix :math:`k(a, b) = \exp(-\|a - b\|^2 / (2\sigma^2))`."""
    A, B = as_2d(A, name="A"), as_2d(B, name="B")
    if A.shape[0] == 0 or B.shape[0] == 0:
        return np.zeros((A.shape[0], B.shape[0]))
    return np.exp(-cdist(A, B, "sqeuclidean") / (2.0 * sigma**2))


@dataclass(frozen=True)
class GaussianRuleBase:
    r"""Zero-order Takagi-Sugeno model with Gaussian antecedents.

    .. math:: y = \sum_{i=1}^{N_R} \delta_i \prod_{j=1}^{n}
              \exp\!\left(-\frac{(x_j - z_{ij})^2}{2\sigma^2}\right) + b

    Attributes
    ----------
    centers : ndarray of shape (n_rules, n_inputs)
        Centres :math:`z_{ij}` of the membership functions of each rule.
    sigma : float
        Common width of all membership functions.
    consequents : ndarray of shape (n_rules,)
        Rule consequents :math:`\delta_i`.
    bias : float
    """

    centers: FloatArray
    sigma: float
    consequents: FloatArray
    bias: float = 0.0

    def __post_init__(self) -> None:
        centers = np.asarray(self.centers, dtype=float)
        if centers.ndim != 2:
            raise ValueError(f"centers must be 2-dimensional, got shape {centers.shape}.")
        consequents = np.asarray(self.consequents, dtype=float).ravel()
        if centers.shape[0] != consequents.shape[0]:
            raise ValueError(
                f"{centers.shape[0]} centres but {consequents.shape[0]} consequents were given."
            )
        if not self.sigma > 0:
            raise ValueError(f"sigma must be positive, got {self.sigma}.")
        object.__setattr__(self, "centers", centers)
        object.__setattr__(self, "consequents", consequents)
        object.__setattr__(self, "sigma", float(self.sigma))
        object.__setattr__(self, "bias", float(self.bias))

    @property
    def n_rules(self) -> int:
        return self.centers.shape[0]

    @property
    def n_inputs(self) -> int:
        return self.centers.shape[1]

    def fuzzy_sets(self, decimals: int = 10) -> list[FloatArray]:
        """Distinct membership-function centres of every input."""
        return [np.unique(np.round(self.centers[:, j], decimals)) for j in range(self.n_inputs)]

    @property
    def n_fuzzy_sets(self) -> int:
        """Total number of distinct fuzzy sets over all inputs."""
        return int(sum(len(sets) for sets in self.fuzzy_sets()))

    def firing_strengths(self, X: ArrayLike) -> FloatArray:
        """Degree of activation of every rule, shape ``(n_samples, n_rules)``."""
        return gaussian_kernel(X, self.centers, self.sigma)

    def predict(self, X: ArrayLike) -> FloatArray:
        return self.firing_strengths(X) @ self.consequents + self.bias

    @classmethod
    def from_svr(cls, svr: Any) -> GaussianRuleBase:
        """Read a fitted :class:`sklearn.svm.SVR` with ``kernel="rbf"`` as a rule base."""
        if not hasattr(svr, "support_vectors_"):
            raise ValueError("The estimator is not fitted.")
        if getattr(svr, "kernel", None) != "rbf":
            raise ValueError("Only kernel='rbf' corresponds to Gaussian membership functions.")
        gamma = svr.gamma if isinstance(svr.gamma, (int, float)) else getattr(svr, "_gamma", None)
        if gamma is None or not gamma > 0:
            raise ValueError("Could not determine the kernel coefficient gamma of the estimator.")
        return cls(
            svr.support_vectors_,
            1.0 / math.sqrt(2.0 * float(gamma)),
            svr.dual_coef_.ravel(),
            float(np.ravel(svr.intercept_)[0]),
        )

    def rules(self, feature_names: list[str] | None = None, digits: int = 3) -> list[str]:
        """The rule base as readable text, one string per rule."""
        if feature_names is None:
            feature_names = [f"x{j + 1}" for j in range(self.n_inputs)]
        if len(feature_names) != self.n_inputs:
            raise ValueError(f"Expected {self.n_inputs} feature names, got {len(feature_names)}.")
        return [
            f"R{i + 1}: IF "
            + " AND ".join(
                f"{name} is about {self.centers[i, j]:.{digits}g}"
                for j, name in enumerate(feature_names)
            )
            + f" THEN y += {self.consequents[i]:+.{digits}g}"
            for i in range(self.n_rules)
        ]


# --------------------------------------------------------------------------------------
# Step 1: reduced set method
# --------------------------------------------------------------------------------------
def _fixed_point(
    V: FloatArray,
    eps: FloatArray,
    start: FloatArray,
    sigma: float,
    max_iter: int,
    tol: float,
    lo: FloatArray,
    hi: FloatArray,
) -> FloatArray:
    """Fixed-point iteration for one reduced-set vector (Schölkopf et al., 1999).

    ``lo`` and ``hi`` are the box of the original centres; the vector stays inside it.
    """
    z = start.copy()
    for _ in range(max_iter):
        k = eps * np.exp(-((V - z) ** 2).sum(axis=1) / (2.0 * sigma**2))
        den = k.sum()
        if abs(den) <= 1e-12 * max(np.abs(k).sum(), 1e-300):
            break
        z_new = (k @ V) / den
        # With coefficients of mixed sign the update is not a convex combination and
        # can leave the data; such a step is rejected and the current point kept.
        if not np.all(np.isfinite(z_new)) or np.any(z_new < lo) or np.any(z_new > hi):
            break
        step = float(((z_new - z) ** 2).sum())
        z = z_new
        if step < tol:
            break
    return z


def reduced_set(
    rule_base: GaussianRuleBase,
    n_rules: int,
    *,
    max_iter: int = 500,
    tol: float = 1e-12,
    init: str = "residual",
    min_separation: float = 0.5,
    random_state: int | np.random.RandomState | None = None,
) -> GaussianRuleBase:
    r"""Approximate a kernel expansion by one with fewer, freely placed kernels.

    The expansion :math:`\Psi = \sum_i \gamma_i \phi(x_i)` is replaced by
    :math:`\Psi' = \sum_{i=1}^{N_R} \delta_i \phi(z_i)` such that
    :math:`\|\Psi - \Psi'\|^2` is small.  The vectors :math:`z_i` are found
    one at a time by a fixed-point iteration on the current residual, and after
    each new vector all coefficients are recomputed as
    :math:`\delta = (K^z)^{-1} K^{zx} \gamma`.

    The vectors stay inside the box of the original centres and keep a distance
    from each other.  Without the second condition the iteration returns to the
    same place again and again; kernels that almost coincide get huge
    coefficients of opposite sign, which no one can read as rules.

    Parameters
    ----------
    rule_base : GaussianRuleBase
    n_rules : int
        Number of kernels (rules) of the reduced model.  Fewer are returned if
        no further vector with the required distance can be placed.
    max_iter : int, default=500
        Maximum number of fixed-point steps per vector.
    tol : float, default=1e-12
        The iteration for a vector stops when its squared step falls below ``tol``.
    init : {"residual", "mean", "random"}, default="residual"
        Starting point of each fixed-point iteration: the original centre where
        the residual function is largest in magnitude, the mean of the original
        centres, or a random original centre.  If the
        iteration lands on a vector that was already found, the centres with
        the next largest residuals are tried.
    min_separation : float, default=0.5
        Smallest distance between two vectors of the reduced model, in units of
        the kernel width ``sigma``.  Two Gaussian sets half a width apart are
        already hard to tell apart.
    random_state : int, RandomState instance or None, default=None
        Only used by ``init="random"``.
    """
    if init not in ("residual", "mean", "random"):
        raise ValueError(f"init must be 'residual', 'mean' or 'random', got {init!r}.")
    if not min_separation > 0.0:
        raise ValueError(f"min_separation must be positive, got {min_separation}.")
    if n_rules < 1:
        raise ValueError(f"n_rules must be at least 1, got {n_rules}.")
    if n_rules >= rule_base.n_rules:
        return rule_base
    rng = check_random_state(random_state)
    X, gamma, sigma = rule_base.centers, rule_base.consequents, rule_base.sigma
    lo, hi = X.min(axis=0), X.max(axis=0)
    Z = np.empty((0, rule_base.n_inputs))
    delta = np.empty(0)

    def is_new(z: FloatArray) -> bool:
        distance = np.sqrt(((Z - z) ** 2).sum(axis=1))
        return bool(np.all(distance >= min_separation * sigma))

    for _ in range(n_rules):
        V = np.vstack([X, Z])
        eps = np.concatenate([gamma, -delta])
        residual = gaussian_kernel(X, V, sigma) @ eps
        by_residual = X[np.argsort(-np.abs(residual))]
        if init == "mean":
            starts = [X.mean(axis=0), *by_residual[:5]]
        elif init == "random":
            starts = [X[rng.randint(X.shape[0])], *by_residual[:5]]
        else:
            starts = list(by_residual[:5])
        # The iteration can return to a vector that was found before, or next to one.
        # Such a vector adds nothing, so the next starting point is tried instead, and
        # after the starting points the original centres, largest residual first.
        z = None
        for start in starts:
            candidate = _fixed_point(V, eps, start, sigma, max_iter, tol, lo, hi)
            if is_new(candidate):
                z = candidate
                break
        if z is None:
            z = next((x for x in by_residual if is_new(x)), None)
        if z is None:  # no room left for another vector
            break
        Z = np.vstack([Z, z])
        delta, *_ = np.linalg.lstsq(
            gaussian_kernel(Z, Z, sigma), gaussian_kernel(Z, X, sigma) @ gamma, rcond=None
        )
    return GaussianRuleBase(Z, sigma, delta, rule_base.bias)


# --------------------------------------------------------------------------------------
# Step 2: merging similar fuzzy sets
# --------------------------------------------------------------------------------------
def merge_fuzzy_sets(rule_base: GaussianRuleBase, similarity_threshold: float) -> GaussianRuleBase:
    r"""Merge membership functions that are nearly indistinguishable.

    Two Gaussian sets of equal width have similarity
    :math:`S = 1 / (1 + |z_a - z_b|)`.  Per input, sets whose similarity is at
    least ``similarity_threshold`` are merged into one set at their weighted
    mean.  Rules that become identical are combined by adding their
    consequents.  Re-estimate the consequents afterwards with
    :func:`refit_consequents`.

    Parameters
    ----------
    rule_base : GaussianRuleBase
    similarity_threshold : float in (0, 1]
        Higher values merge less; ``1`` merges only identical sets.
    """
    if not 0.0 < similarity_threshold <= 1.0:
        raise ValueError(f"similarity_threshold must be in (0, 1], got {similarity_threshold}.")
    if rule_base.n_rules == 0:
        return rule_base
    max_distance = 1.0 / similarity_threshold - 1.0
    centers = np.column_stack(
        [
            merge_similar_values(rule_base.centers[:, j], max_distance)
            for j in range(rule_base.n_inputs)
        ]
    )
    unique, inverse = np.unique(centers, axis=0, return_inverse=True)
    consequents = np.bincount(
        np.ravel(inverse), weights=rule_base.consequents, minlength=unique.shape[0]
    )
    return GaussianRuleBase(unique, rule_base.sigma, consequents, rule_base.bias)


# --------------------------------------------------------------------------------------
# Step 3: consequent re-estimation and rule selection
# --------------------------------------------------------------------------------------
def refit_consequents(
    rule_base: GaussianRuleBase, X: ArrayLike, target: ArrayLike
) -> GaussianRuleBase:
    """Re-estimate the rule consequents by least squares; the bias is kept.

    ``target`` is usually the output of the original support vector model on
    ``X``, so that the reduced rule base tracks the model it approximates.
    """
    target = np.asarray(target, dtype=float).ravel()
    if rule_base.n_rules == 0:
        return rule_base
    consequents, *_ = np.linalg.lstsq(
        rule_base.firing_strengths(X), target - rule_base.bias, rcond=None
    )
    return replace(rule_base, consequents=consequents)


def select_rules(
    rule_base: GaussianRuleBase, X: ArrayLike, target: ArrayLike, n_rules: int
) -> tuple[GaussianRuleBase, OLSResult]:
    """Keep the ``n_rules`` most important rules according to forward OLS.

    Returns the reduced rule base, with re-estimated consequents, and the full
    ranking of the selected rules.
    """
    target = np.asarray(target, dtype=float).ravel()
    if n_rules < 1:
        raise ValueError(f"n_rules must be at least 1, got {n_rules}.")
    n_rules = min(n_rules, rule_base.n_rules)
    ranking = forward_selection(rule_base.firing_strengths(X), target - rule_base.bias, n_rules)
    keep = np.sort(ranking.order)
    reduced = GaussianRuleBase(
        rule_base.centers[keep], rule_base.sigma, rule_base.consequents[keep], rule_base.bias
    )
    return refit_consequents(reduced, X, target), ranking


# --------------------------------------------------------------------------------------
# Estimator
# --------------------------------------------------------------------------------------
class InterpretableSVR(RegressorMixin, BaseEstimator):
    """Support vector regression reduced to a compact fuzzy rule base.

    An epsilon-SVR with a Gaussian kernel is trained and read as a fuzzy rule
    base with one rule per support vector.  Up to three reduction steps follow,
    each switched on by its parameter:

    1. the reduced set method shrinks the model to ``n_reduced`` rules,
    2. fuzzy sets more similar than ``similarity_threshold`` are merged,
    3. forward OLS keeps the ``n_rules`` most important rules.

    After every step the rule consequents are re-estimated by least squares.
    With all three parameters left at ``None`` the rule base reproduces the
    support vector model exactly.

    Parameters
    ----------
    C : float, default=1.0
        Regularisation parameter of the SVR.
    epsilon : float, default=0.1
        Width of the insensitive tube.
    sigma : float or "scale", default="scale"
        Width of the Gaussian kernel, i.e. of every membership function.
        ``"scale"`` uses scikit-learn's default kernel coefficient.
    n_reduced : int, "auto" or None, default=None
        Number of rules after the reduced set step; ``"auto"`` uses one tenth
        of the number of support vectors.
    similarity_threshold : float in (0, 1] or None, default=None
        Threshold of the fuzzy set merging step.
    n_rules : int or None, default=None
        Number of rules kept by the OLS step.
    refit_target : {"svr", "data"}, default="svr"
        Whether consequents are re-estimated against the output of the support
        vector model (the published method) or against the training targets.
    tol : float, default=1e-5
        Stopping tolerance of the support vector solver.  With scikit-learn's
        default of 1e-3 the solver stops before the set of support vectors has
        settled.  Every support vector is a rule, so the count then depends on
        the machine and is larger than it needs to be.
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    svr_ : sklearn.svm.SVR
        The fitted support vector model.
    sigma_ : float
        The kernel width that was used.
    rule_base_ : GaussianRuleBase
        The final rule base, used by :meth:`predict`.
    stages_ : dict of str to GaussianRuleBase
        Rule base after each step: ``"svr"``, ``"reduced_set"``, ``"merged"``, ``"ols"``.
    report_ : list of dict
        Number of rules and fuzzy sets and the training RMSE after each step.
    ranking_ : OLSResult
        OLS ranking of the rules; only set when ``n_rules`` is given.

    References
    ----------
    T. Kenesei, J. Abonyi, "Interpretable support vector regression",
    Artificial Intelligence Research 1, 11-21, 2012.
    """

    def __init__(
        self,
        C: float = 1.0,
        epsilon: float = 0.1,
        sigma: float | str = "scale",
        *,
        n_reduced: int | str | None = None,
        similarity_threshold: float | None = None,
        n_rules: int | None = None,
        refit_target: str = "svr",
        tol: float = 1e-5,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.C = C
        self.epsilon = epsilon
        self.sigma = sigma
        self.n_reduced = n_reduced
        self.similarity_threshold = similarity_threshold
        self.n_rules = n_rules
        self.refit_target = refit_target
        self.tol = tol
        self.random_state = random_state

    def fit(self, X: ArrayLike, y: ArrayLike) -> InterpretableSVR:
        """Train the support vector model and reduce it to the final rule base."""
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=True)
        y = np.asarray(y, dtype=float)
        if self.refit_target not in ("svr", "data"):
            raise ValueError(f"refit_target must be 'svr' or 'data', got {self.refit_target!r}.")
        if isinstance(self.sigma, str):
            if self.sigma != "scale":
                raise ValueError(f"sigma must be a positive number or 'scale', got {self.sigma!r}.")
            variance = float(X.var())
            gamma = 1.0 / (X.shape[1] * variance) if variance > 0 else 1.0
        else:
            if not self.sigma > 0:
                raise ValueError(f"sigma must be positive, got {self.sigma}.")
            gamma = 1.0 / (2.0 * float(self.sigma) ** 2)

        if hasattr(self, "ranking_"):  # of an earlier fit with rule selection
            delattr(self, "ranking_")
        svr = SVR(kernel="rbf", C=self.C, epsilon=self.epsilon, gamma=gamma, tol=self.tol)
        svr.fit(X, y)
        rule_base = GaussianRuleBase.from_svr(svr)
        target = svr.predict(X) if self.refit_target == "svr" else y
        stages = {"svr": rule_base}

        if self.n_reduced is not None:
            if isinstance(self.n_reduced, str):
                if self.n_reduced != "auto":
                    raise ValueError(f"n_reduced must be an int or 'auto', got {self.n_reduced!r}.")
                n_reduced = max(1, math.ceil(rule_base.n_rules / 10))
            else:
                n_reduced = int(self.n_reduced)
            if n_reduced < rule_base.n_rules:
                rule_base = refit_consequents(
                    reduced_set(rule_base, n_reduced, random_state=self.random_state), X, target
                )
            stages["reduced_set"] = rule_base
        if self.similarity_threshold is not None:
            rule_base = refit_consequents(
                merge_fuzzy_sets(rule_base, self.similarity_threshold), X, target
            )
            stages["merged"] = rule_base
        if self.n_rules is not None:
            if rule_base.n_rules > 0:
                rule_base, self.ranking_ = select_rules(rule_base, X, target, int(self.n_rules))
            stages["ols"] = rule_base

        self.svr_ = svr
        self.sigma_ = 1.0 / math.sqrt(2.0 * gamma)
        self.rule_base_ = rule_base
        self.stages_ = stages
        self.report_ = [
            {
                "stage": name,
                "n_rules": stage.n_rules,
                "n_fuzzy_sets": stage.n_fuzzy_sets,
                "rmse": rmse(y, stage.predict(X)),
            }
            for name, stage in stages.items()
        ]
        return self

    def predict(self, X: ArrayLike) -> FloatArray:
        """Prediction of the final rule base, shape ``(n_samples,)``."""
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        return self.rule_base_.predict(X)

    def rules(self, feature_names: list[str] | None = None, digits: int = 3) -> list[str]:
        """The final rule base as readable text."""
        check_is_fitted(self)
        if feature_names is None and hasattr(self, "feature_names_in_"):
            feature_names = list(self.feature_names_in_)
        return self.rule_base_.rules(feature_names, digits)
