"""The additive hinging hyperplane model: one plane plus a sum of hinges.

Breiman (1993) approximates a function by a sum of hinge functions.  In the
parameterisation of Pucar and Sjöberg (1995) every hinge contributes one
half-plane on top of a common linear part,

    f(x) = x_e' theta_0 + sum_k s_k max(0, s_k x_e' w_k),      s_k in {+1, -1},

so each hinge has a single parameter vector and the model is linear in the
region where no hinge is active.  Written this way the model is a neural
network with one hidden layer of rectified linear units, output weights fixed
to +1 or -1 and a linear skip connection.  All parameters are estimated
together by nonlinear least squares.  Every hinge extends over the whole input
space, whereas :class:`~hingekit.HingingHyperplaneTree` confines each hinge to
the region its parent assigned to it.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data

from ._utils import FloatArray, add_intercept, check_integer
from .hinge import HingingHyperplaneTree

__all__ = ["AdditiveHingeRegressor"]


class AdditiveHingeRegressor(RegressorMixin, BaseEstimator):
    """Sum of hinge functions fitted by nonlinear least squares.

    Parameters
    ----------
    n_hinges : int, default=4
        Number of hinges added to the linear part.
    n_restarts : int, default=5
        Number of starts; the fit with the smallest squared error is kept.
        The problem is not convex, and the sign of every hinge is fixed
        within a start, so several starts are worth their cost.
    init : {"random", "tree"}, default="random"
        ``"random"`` draws every start at random.  ``"tree"`` takes the first
        start from a :class:`~hingekit.HingingHyperplaneTree` grown on the same
        data: the positions of its hinges become the positions of the units
        and their amplitudes are set by linear least squares.  The remaining
        ``n_restarts - 1`` starts are random, so ``n_restarts=1`` gives a
        single, structured start.
    max_nfev : int, default=2000
        Maximum number of residual evaluations per start.
    min_active : float, default=0.1
        Every randomly placed hinge starts so that it is active for at least
        this fraction of the samples and inactive for at least the same
        fraction, which keeps units from starting outside the data.
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    linear_ : ndarray of shape (n_features + 1,)
        Parameters of the linear part; the intercept is the last entry.
    hinges_ : ndarray of shape (n_hinges, n_features + 1)
        Parameter vector of every hinge, intercept last.
    signs_ : ndarray of shape (n_hinges,)
        ``+1`` for a hinge that adds ``max(0, .)`` and ``-1`` for one that
        adds ``min(0, .)``.
    cost_ : float
        Sum of squared errors of the fit that was kept.
    n_iter_ : int
        Residual evaluations used by that fit.
    n_features_in_ : int

    References
    ----------
    L. Breiman, "Hinging hyperplanes for regression, classification, and
    function approximation", IEEE Trans. Information Theory 39(3), 999-1013, 1993.

    P. Pucar, J. Sjöberg, "Parameterization and conditioning of hinging
    hyperplane models", Technical Report LiTH-ISY-R-1809, Linköping
    University, 1995.

    Examples
    --------
    >>> import numpy as np
    >>> from hingekit import AdditiveHingeRegressor
    >>> X = np.linspace(-2, 2, 200)[:, None]
    >>> y = np.abs(X[:, 0])
    >>> model = AdditiveHingeRegressor(n_hinges=1, random_state=0).fit(X, y)
    >>> bool(model.score(X, y) > 0.999)
    True
    """

    def __init__(
        self,
        n_hinges: int = 4,
        *,
        n_restarts: int = 5,
        init: str = "random",
        max_nfev: int = 2000,
        min_active: float = 0.1,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.n_hinges = n_hinges
        self.n_restarts = n_restarts
        self.init = init
        self.max_nfev = max_nfev
        self.min_active = min_active
        self.random_state = random_state

    def fit(self, X: ArrayLike, y: ArrayLike) -> AdditiveHingeRegressor:
        """Estimate the linear part and all hinges on ``(X, y)``."""
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=True)
        y = np.asarray(y, dtype=float)
        for name in ("n_hinges", "n_restarts", "max_nfev"):
            if getattr(self, name) is not None:
                check_integer(getattr(self, name), name)
        if self.n_hinges < 0:
            raise ValueError(f"n_hinges must be non-negative, got {self.n_hinges}.")
        if self.n_restarts < 1:
            raise ValueError(f"n_restarts must be at least 1, got {self.n_restarts}.")
        if not 0.0 <= self.min_active < 0.5:
            raise ValueError(f"min_active must lie in [0, 0.5), got {self.min_active}.")
        if self.init not in ("random", "tree"):
            raise ValueError(f"init must be 'random' or 'tree', got {self.init!r}.")
        rng = check_random_state(self.random_state)
        n_samples, n_features = X.shape
        n1, K = n_features + 1, int(self.n_hinges)

        mean, scale = X.mean(axis=0), X.std(axis=0)
        scale = np.where(scale > 1e-12 * np.maximum(np.abs(mean), 1.0), scale, 1.0)
        Xs = (X - mean) / scale
        Xe = add_intercept(Xs)
        y_mean = float(y.mean())
        y_scale = float(y.std()) or 1.0
        target = (y - y_mean) / y_scale
        theta0, *_ = np.linalg.lstsq(Xe, target, rcond=None)

        best_params = np.concatenate([theta0, np.zeros(K * n1)])
        best_signs = np.ones(K)
        best_cost = float(np.sum((Xe @ theta0 - target) ** 2))
        best_nfev = 0
        n_params = n1 * (K + 1)
        method = "lm" if n_samples >= n_params else "trf"
        for restart in range(self.n_restarts if K else 0):
            signs, W0 = self._random_start(Xs, K, rng)
            linear0 = theta0
            if restart == 0 and self.init == "tree":
                linear0, signs, W0 = self._tree_start(Xs, target, signs, W0, rng)

            def unpack(params: FloatArray) -> tuple[FloatArray, FloatArray]:
                return params[:n1], params[n1:].reshape(K, n1)

            def residuals(params: FloatArray, signs: FloatArray = signs) -> FloatArray:
                linear, W = unpack(params)
                Z = Xe @ W.T
                return Xe @ linear + np.where(Z * signs > 0, Z, 0.0).sum(axis=1) - target

            def jacobian(params: FloatArray, signs: FloatArray = signs) -> FloatArray:
                _, W = unpack(params)
                active = ((Xe @ W.T) * signs > 0).astype(float)
                return np.hstack([Xe, (active[:, :, None] * Xe[:, None, :]).reshape(n_samples, -1)])

            start = np.concatenate([linear0, W0.ravel()])
            result = least_squares(
                residuals, start, jac=jacobian, method=method, max_nfev=self.max_nfev
            )
            cost = float(2.0 * result.cost)
            if cost < best_cost:
                best_params, best_signs = result.x, signs
                best_cost, best_nfev = cost, int(result.nfev)

        def to_original(theta: FloatArray) -> FloatArray:
            out = np.empty_like(theta)
            out[..., :-1] = theta[..., :-1] / scale
            out[..., -1] = theta[..., -1] - theta[..., :-1] @ (mean / scale)
            return out * y_scale

        linear = to_original(best_params[:n1])
        linear[-1] += y_mean
        self.linear_ = linear
        self.hinges_ = to_original(best_params[n1:].reshape(K, n1))
        self.signs_ = best_signs
        self.cost_ = best_cost * y_scale**2
        self.n_iter_ = best_nfev
        return self

    def _random_start(
        self, Xs: FloatArray, K: int, rng: np.random.RandomState
    ) -> tuple[FloatArray, FloatArray]:
        """Random signs and almost flat hinges placed inside the data."""
        n_features = Xs.shape[1]
        signs = rng.choice([-1.0, 1.0], size=K)
        W0 = np.empty((K, n_features + 1))
        for k in range(K):
            direction = rng.normal(size=n_features)
            direction /= np.linalg.norm(direction) or 1.0
            level = np.quantile(Xs @ direction, rng.uniform(self.min_active, 1.0 - self.min_active))
            # A small slope: the hinge starts almost flat and grows during the fit.
            W0[k] = 1e-2 * signs[k] * np.append(direction, -level)
        return signs, W0

    @staticmethod
    def _tree_start(
        Xs: FloatArray,
        target: FloatArray,
        signs: FloatArray,
        W0: FloatArray,
        rng: np.random.RandomState,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Start from the hinges of a hinging hyperplane tree.

        The tree places hinges one region at a time.  Here its first ``K``
        hinges (breadth first) are extended over the whole input space: their
        positions are kept and their amplitudes, together with the linear
        part, are re-estimated by linear least squares.  Units the tree cannot
        supply keep their random start.
        """
        K = W0.shape[0]
        tree = HingingHyperplaneTree(
            max_depth=K, growth="greedy", max_leaves=(K + 2) // 2, random_state=rng
        ).fit(Xs, target)
        signs, W0 = signs.copy(), W0.copy()
        for k, node in enumerate(tree.nodes_[:K]):
            if not node.hinge.is_linear:
                W0[k] = node.hinge.theta[0] - node.hinge.theta[1]
                signs[k] = 1.0 if node.hinge.kind == "max" else -1.0
        Xe = add_intercept(Xs)
        Z = Xe @ W0.T
        features = np.where(Z * signs > 0, Z, 0.0)
        solution, *_ = np.linalg.lstsq(np.hstack([Xe, features]), target, rcond=None)
        amplitude = solution[Xe.shape[1] :]
        # A negative amplitude turns a convex unit into a concave one and back.
        signs = np.where(amplitude < 0, -signs, signs)
        amplitude = np.where(amplitude == 0, 1e-2, amplitude)
        return solution[: Xe.shape[1]], signs, amplitude[:, None] * W0

    def active(self, X: ArrayLike) -> np.ndarray:
        """Boolean matrix of shape ``(n_samples, n_hinges)``: which hinges are active."""
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        return (add_intercept(X) @ self.hinges_.T) * self.signs_ > 0

    def predict(self, X: ArrayLike) -> FloatArray:
        """Piecewise-linear prediction, shape ``(n_samples,)``."""
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        Xe = add_intercept(X)
        Z = Xe @ self.hinges_.T
        return Xe @ self.linear_ + np.where(Z * self.signs_ > 0, Z, 0.0).sum(axis=1)

    def local_models(self, X: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Affine model that is active at each sample.

        Returns ``(coef, intercept)`` with shapes ``(n_samples, n_features)``
        and ``(n_samples,)`` such that ``predict(X) == (coef * X).sum(1) +
        intercept``: the linear part plus the parameter vectors of the hinges
        that are active at the sample.
        """
        params = self.linear_ + self.active(X).astype(float) @ self.hinges_
        return params[:, :-1], params[:, -1]
