"""Generalised hinge models: maxima of several planes and their sums.

A hinge is the maximum (or minimum) of *two* planes.  Sums of such hinges
cannot represent every continuous piecewise-linear function of more than one
input.  Wang and Sun (2005) showed that allowing up to ``n + 1`` planes inside
each maximum removes the limit: the generalised hinging hyperplane (GHH)
model

.. math::

    f(x) = \\sum_{m=1}^{M} s_m \\max_{j = 1..r_m} x_e^T \\theta_{m,j},
    \\qquad s_m \\in \\{+1, -1\\},

represents all of them.  Two special cases have names of their own:

* one unit with ``s = +1`` is *max-affine* (convex) regression,
* one convex and one concave unit is a *difference of convex* (DC) model,
  which already represents every continuous piecewise-linear function.

All three estimators here share one fitting engine: alternating least squares
on the partition that the maxima induce (the hinge-finding algorithm for
several planes) to get close, then Levenberg-Marquardt on all parameters.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data

from ._utils import (
    FloatArray,
    add_intercept,
    check_integer,
    planes_to_original,
    standardise,
)

__all__ = ["DCHingeRegressor", "GeneralizedHingeRegressor", "MaxAffineRegressor"]


def _evaluate(Xe: FloatArray, pieces: list[FloatArray], signs: FloatArray) -> FloatArray:
    out = np.zeros(Xe.shape[0])
    for W, s in zip(pieces, signs, strict=True):
        out += s * (s * (Xe @ W.T)).max(axis=1)
    return out


def _active(Xe: FloatArray, pieces: list[FloatArray], signs: FloatArray) -> np.ndarray:
    return np.column_stack(
        [(s * (Xe @ W.T)).argmax(axis=1) for W, s in zip(pieces, signs, strict=True)]
    )


def _fit_units(
    Xe: FloatArray,
    y: FloatArray,
    orders: list[int],
    signs: FloatArray,
    rng: np.random.RandomState,
    *,
    alternations: int,
    max_nfev: int,
    ridge: float,
) -> tuple[list[FloatArray], float]:
    """One start: alternating least squares, then Levenberg-Marquardt."""
    n_samples, n1 = Xe.shape
    plane, *_ = np.linalg.lstsq(Xe, y, rcond=None)
    # Start: the least-squares plane shared out between the units, plus small
    # random tilts so that the maxima have something to choose between.
    pieces = []
    for order, s in zip(orders, signs, strict=True):
        W = np.tile(s * plane / len(orders), (order, 1))
        W = W + 0.3 * rng.normal(size=W.shape) * (y.std() or 1.0)
        pieces.append(s * W)  # stored so that the unit is s * max(s * Xe @ W.T)
    # Alternation: with the active piece of every unit fixed, the model is linear in
    # all parameters at once.
    offsets = np.concatenate([[0], np.cumsum(orders)])
    n_planes = int(offsets[-1])
    for _ in range(alternations):
        act = _active(Xe, pieces, signs)
        design = np.zeros((n_samples, n_planes * n1))
        for m in range(len(orders)):
            cols = (offsets[m] + act[:, m])[:, None] * n1 + np.arange(n1)[None, :]
            np.put_along_axis(design, cols, Xe, axis=1)
        gram = design.T @ design + (ridge + 1e-8) * np.eye(design.shape[1])
        solution = np.linalg.solve(gram, design.T @ y)
        new = [
            solution[offsets[m] * n1 : offsets[m + 1] * n1].reshape(orders[m], n1)
            for m in range(len(orders))
        ]
        # A plane that is in force for no sample is left at zero by the ridge term and
        # would then cut into the fit.  Restart it as a perturbed copy of the busiest
        # plane of its unit, so that the next pass can split that plane's samples.
        revived = False
        for m in range(len(orders)):
            counts = np.bincount(act[:, m], minlength=orders[m])
            for dead in np.flatnonzero(counts == 0):
                new[m][dead] = new[m][int(np.argmax(counts))] + 0.05 * rng.normal(size=n1)
                revived = True
        if not revived and all(
            np.array_equal(_active(Xe, new, signs)[:, m], act[:, m]) for m in range(len(orders))
        ):
            pieces = new
            break
        pieces = new

    def unpack(params: FloatArray) -> list[FloatArray]:
        return [
            params[offsets[m] * n1 : offsets[m + 1] * n1].reshape(orders[m], n1)
            for m in range(len(orders))
        ]

    root_ridge = np.sqrt(ridge + 1e-8)

    def residuals(params: FloatArray) -> FloatArray:
        return np.concatenate([_evaluate(Xe, unpack(params), signs) - y, root_ridge * params])

    def jacobian(params: FloatArray) -> FloatArray:
        act = _active(Xe, unpack(params), signs)
        J = np.zeros((n_samples, n_planes * n1))
        for m in range(len(orders)):
            cols = (offsets[m] + act[:, m])[:, None] * n1 + np.arange(n1)[None, :]
            np.put_along_axis(J, cols, Xe, axis=1)
        return np.vstack([J, root_ridge * np.eye(n_planes * n1)])

    start = np.concatenate([W.ravel() for W in pieces])
    result = least_squares(residuals, start, jac=jacobian, method="trf", max_nfev=max_nfev)
    pieces = unpack(result.x)
    return pieces, float(np.sum((_evaluate(Xe, pieces, signs) - y) ** 2))


class _GHHBase(RegressorMixin, BaseEstimator):
    """Shared fitting and inspection of the generalised hinge estimators."""

    n_restarts: int
    alternations: int
    max_nfev: int
    ridge: float
    random_state: int | np.random.RandomState | None

    def _layout(self, rng: np.random.RandomState) -> tuple[list[int], FloatArray | None]:
        raise NotImplementedError

    def fit(self, X: ArrayLike, y: ArrayLike) -> _GHHBase:
        """Estimate all planes on ``(X, y)``."""
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=True)
        y = np.asarray(y, dtype=float)
        check_integer(self.n_restarts, "n_restarts")
        if self.n_restarts < 1:
            raise ValueError(f"n_restarts must be at least 1, got {self.n_restarts}.")
        if self.ridge < 0:
            raise ValueError(f"ridge must be non-negative, got {self.ridge}.")
        rng = check_random_state(self.random_state)
        Xs, mean, scale = standardise(X)
        Xe = add_intercept(Xs)
        y_mean, y_scale = float(y.mean()), float(y.std()) or 1.0
        target = (y - y_mean) / y_scale
        best: tuple[float, list[FloatArray], FloatArray] | None = None
        for _ in range(self.n_restarts):
            orders, signs = self._layout(rng)
            if signs is None:
                signs = rng.choice([-1.0, 1.0], size=len(orders))
            pieces, cost = _fit_units(
                Xe,
                target,
                orders,
                signs,
                rng,
                alternations=self.alternations,
                max_nfev=self.max_nfev,
                ridge=self.ridge,
            )
            if best is None or cost < best[0]:
                best = (cost, pieces, signs)
        assert best is not None
        cost, pieces, signs = best
        out = []
        for m, W in enumerate(pieces):
            W_orig = planes_to_original(W, mean, scale) * y_scale
            if m == 0:
                # The offset of the target goes to the first unit: s * max(s * (W + c)) = . + c.
                W_orig[:, -1] += y_mean
            out.append(W_orig)
        self.pieces_ = out
        self.signs_ = np.asarray(signs, dtype=float)
        self.cost_ = cost * y_scale**2
        return self

    def active(self, X: ArrayLike) -> np.ndarray:
        """Index of the active plane of every unit, shape ``(n_samples, n_units)``."""
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        return _active(add_intercept(X), self.pieces_, self.signs_)

    def predict(self, X: ArrayLike) -> FloatArray:
        """Piecewise-linear prediction, shape ``(n_samples,)``."""
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        return _evaluate(add_intercept(X), self.pieces_, self.signs_)

    def local_models(self, X: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Affine model that is active at each sample: the sum of the active planes."""
        act = self.active(X)
        params = np.zeros((act.shape[0], self.n_features_in_ + 1))
        for m, W in enumerate(self.pieces_):
            params += W[act[:, m]]
        return params[:, :-1], params[:, -1]


class GeneralizedHingeRegressor(_GHHBase):
    """Sum of generalised hinges: every unit is the max or min of several planes.

    Parameters
    ----------
    n_units : int, default=2
        Number of units ``M``.
    order : int, default=3
        Planes per unit.  ``order=2`` gives ordinary hinges; ``n_features + 1``
        is enough to represent every continuous piecewise-linear function.
    signs : {"auto", "alternate"} or sequence of +1/-1, default="alternate"
        ``"alternate"`` makes the units convex, concave, convex, ...;
        ``"auto"`` draws the signs anew at every start.
    n_restarts : int, default=5
    alternations : int, default=30
        Alternating least-squares steps before the joint refinement.
    max_nfev : int, default=300
        Residual evaluations of the joint refinement per start.
    ridge : float, default=0.0
        Ridge penalty on all parameters, in standardised variables.  A tiny
        value is always added: planes can be shifted between units without
        changing the function, and the penalty picks one of the equal fits.
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    pieces_ : list of ndarray of shape (order, n_features + 1)
        The planes of every unit, intercept last.
    signs_ : ndarray of shape (n_units,)
        +1 for a unit that is a maximum, -1 for a minimum.
    cost_ : float
        Sum of squared errors of the fit that was kept.

    References
    ----------
    S. Wang, X. Sun, "Generalization of hinging hyperplanes", IEEE Trans.
    Information Theory 51(12), 4425-4431, 2005.
    """

    def __init__(
        self,
        n_units: int = 2,
        *,
        order: int = 3,
        signs: str | ArrayLike = "alternate",
        n_restarts: int = 5,
        alternations: int = 30,
        max_nfev: int = 300,
        ridge: float = 0.0,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.n_units = n_units
        self.order = order
        self.signs = signs
        self.n_restarts = n_restarts
        self.alternations = alternations
        self.max_nfev = max_nfev
        self.ridge = ridge
        self.random_state = random_state

    def _layout(self, rng: np.random.RandomState) -> tuple[list[int], FloatArray | None]:
        check_integer(self.n_units, "n_units")
        check_integer(self.order, "order")
        if self.n_units < 1 or self.order < 1:
            raise ValueError("n_units and order must be at least 1.")
        orders = [int(self.order)] * int(self.n_units)
        if isinstance(self.signs, str):
            if self.signs == "auto":
                return orders, None
            if self.signs == "alternate":
                return orders, np.where(np.arange(self.n_units) % 2 == 0, 1.0, -1.0)
            raise ValueError(
                f"signs must be 'auto', 'alternate' or a sequence, got {self.signs!r}."
            )
        signs = np.asarray(self.signs, dtype=float)
        if signs.shape != (self.n_units,) or not np.all(np.abs(signs) == 1.0):
            raise ValueError("signs must hold one +1 or -1 per unit.")
        return orders, signs


class MaxAffineRegressor(_GHHBase):
    """Convex (or concave) piecewise-linear regression: the maximum of ``n_pieces`` planes.

    Use it when the relation is known to be convex, such as a cost curve, or
    concave, such as a saturating yield.  The shape then holds everywhere, by
    construction, also outside the data.

    Parameters
    ----------
    n_pieces : int, default=4
    convex : bool, default=True
        ``False`` fits the minimum of the planes, a concave function.
    n_restarts, alternations, max_nfev, ridge, random_state
        As in :class:`GeneralizedHingeRegressor`.

    Attributes
    ----------
    planes_ : ndarray of shape (n_pieces, n_features + 1)
    """

    def __init__(
        self,
        n_pieces: int = 4,
        *,
        convex: bool = True,
        n_restarts: int = 5,
        alternations: int = 50,
        max_nfev: int = 300,
        ridge: float = 0.0,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.n_pieces = n_pieces
        self.convex = convex
        self.n_restarts = n_restarts
        self.alternations = alternations
        self.max_nfev = max_nfev
        self.ridge = ridge
        self.random_state = random_state

    def _layout(self, rng: np.random.RandomState) -> tuple[list[int], FloatArray | None]:
        check_integer(self.n_pieces, "n_pieces")
        if self.n_pieces < 1:
            raise ValueError(f"n_pieces must be at least 1, got {self.n_pieces}.")
        return [int(self.n_pieces)], np.array([1.0 if self.convex else -1.0])

    @property
    def planes_(self) -> FloatArray:
        check_is_fitted(self)
        return self.pieces_[0]


class DCHingeRegressor(_GHHBase):
    """Difference of two convex piecewise-linear functions.

    ``f(x) = max_j (plane_j) - max_l (plane_l)``.  Every continuous
    piecewise-linear function can be written this way, and the two parts can be
    read separately: what pushes the output up, and what holds it back.

    Parameters
    ----------
    n_convex, n_concave : int, default=3
        Planes in the convex part and in the part that is subtracted.
    n_restarts, alternations, max_nfev, ridge, random_state
        As in :class:`GeneralizedHingeRegressor`.

    Attributes
    ----------
    convex_, concave_ : ndarray
        Planes of the two parts.  The model is
        ``max(convex_ @ x_e) + min(concave_ @ x_e)``.
    """

    def __init__(
        self,
        n_convex: int = 3,
        n_concave: int = 3,
        *,
        n_restarts: int = 5,
        alternations: int = 30,
        max_nfev: int = 300,
        ridge: float = 0.0,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.n_convex = n_convex
        self.n_concave = n_concave
        self.n_restarts = n_restarts
        self.alternations = alternations
        self.max_nfev = max_nfev
        self.ridge = ridge
        self.random_state = random_state

    def _layout(self, rng: np.random.RandomState) -> tuple[list[int], FloatArray | None]:
        check_integer(self.n_convex, "n_convex")
        check_integer(self.n_concave, "n_concave")
        if min(self.n_convex, self.n_concave) < 1:
            raise ValueError("n_convex and n_concave must be at least 1.")
        return [int(self.n_convex), int(self.n_concave)], np.array([1.0, -1.0])

    @property
    def convex_(self) -> FloatArray:
        check_is_fitted(self)
        return self.pieces_[0]

    @property
    def concave_(self) -> FloatArray:
        check_is_fitted(self)
        return self.pieces_[1]
