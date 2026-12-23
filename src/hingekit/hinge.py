"""Hinging hyperplane models identified by constrained fuzzy c-regression.

A hinging hyperplane (Breiman, 1993) is the continuous piecewise-linear
function formed by taking the maximum or the minimum of two hyperplanes.
Kenesei and Abonyi (2013) showed that fuzzy c-regression with two clusters
identifies exactly such a pair of local linear models, provided the two planes
are constrained to cross inside the data, and that applying the idea
recursively yields a binary regression tree with oblique, hinge-shaped splits.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import block_diag
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data

from ._qp import InfeasibleConstraintsError, solve_qp
from ._utils import FloatArray, add_intercept, check_integer

__all__ = ["HingeFit", "HingeFunction", "HingeNode", "HingingHyperplaneTree", "fit_hinge"]

_GROWTH = ("balanced", "greedy")
_ESTIMATION = ("local", "global", "tls")
_ORIENTATION = ("objective", "error")
_INIT = ("gk", "random")
_SPLIT_CRITERIA = ("sse", "rmse")


# --------------------------------------------------------------------------------------
# The hinge function
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class HingeFunction:
    """A pair of hyperplanes joined along their intersection.

    Attributes
    ----------
    theta : ndarray of shape (2, n_features + 1)
        Parameters of the two planes; the intercept is the last entry of a row.
    kind : {"max", "min"}
        Whether the hinge is the upper (convex) or the lower (concave) envelope
        of the two planes.
    """

    theta: FloatArray
    kind: str = "max"

    def __post_init__(self) -> None:
        theta = np.asarray(self.theta, dtype=float)
        if theta.ndim != 2 or theta.shape[0] != 2:
            raise ValueError(f"theta must have shape (2, n_features + 1), got {theta.shape}.")
        if self.kind not in ("max", "min"):
            raise ValueError(f"kind must be 'max' or 'min', got {self.kind!r}.")
        object.__setattr__(self, "theta", theta)

    @property
    def n_features(self) -> int:
        return self.theta.shape[1] - 1

    @property
    def is_linear(self) -> bool:
        """True when both planes coincide, i.e. the model is a single plane."""
        return bool(np.allclose(self.theta[0], self.theta[1]))

    def planes(self, X: ArrayLike) -> FloatArray:
        """Value of both planes, shape ``(n_samples, 2)``."""
        return add_intercept(X) @ self.theta.T

    def __call__(self, X: ArrayLike) -> FloatArray:
        planes = self.planes(X)
        return planes.max(axis=1) if self.kind == "max" else planes.min(axis=1)

    def first_plane_active(self, X: ArrayLike) -> np.ndarray:
        """Boolean mask of the samples on the side where plane 1 is the active one."""
        h = add_intercept(X) @ (self.theta[0] - self.theta[1])
        return h >= 0 if self.kind == "max" else h <= 0

    def active_parameters(self, X: ArrayLike) -> FloatArray:
        """Parameters of the plane that is active at each sample, ``(n_samples, n + 1)``."""
        return np.where(self.first_plane_active(X)[:, None], self.theta[0], self.theta[1])


@dataclass(frozen=True)
class HingeFit:
    """Result of :func:`fit_hinge`.

    Attributes
    ----------
    hinge : HingeFunction
    membership : ndarray of shape (n_samples, 2)
        Fuzzy partition of the samples between the two local models.
    sse : float
        Sum of squared errors of the hinge on the data.
    condition : float
        Agreement between the crisp split made by the hinge and the fuzzy
        partition; 1 means the hinge does not override the memberships.
    n_iter : int
    converged : bool
    """

    hinge: HingeFunction
    membership: FloatArray
    sse: float
    condition: float
    n_iter: int
    converged: bool

    @property
    def rmse(self) -> float:
        return float(np.sqrt(self.sse / max(self.membership.shape[0], 1)))


# --------------------------------------------------------------------------------------
# Numerical building blocks
# --------------------------------------------------------------------------------------
def _memberships_from_errors(E: FloatArray, power: float) -> FloatArray:
    """Row-normalised ``E ** (-power)``, evaluated in log space to avoid overflow."""
    scale = max(float(E.max(initial=0.0)), 1.0)
    L = -power * np.log(E + 1e-30 * scale)
    L -= L.max(axis=1, keepdims=True)
    U = np.exp(L)
    return U / U.sum(axis=1, keepdims=True)


def _gk_memberships(
    Z: FloatArray,
    rng: np.random.RandomState,
    *,
    m: float = 2.0,
    tol: float = 1e-2,
    max_iter: int = 100,
) -> FloatArray:
    """Two-cluster Gustafson-Kessel partition of ``Z``, used to start the regression clustering."""
    n_samples, dim = Z.shape
    mean = Z.mean(axis=0)
    spread = np.abs(Z - mean).max(axis=0)
    V = mean + 2.0 * spread * (rng.random_sample((2, dim)) - 0.5)
    D = ((Z[:, None, :] - V[None, :, :]) ** 2).sum(axis=-1)
    U = _memberships_from_errors(D, 1.0 / (m - 1.0))
    for _ in range(max_iter):
        Um = U**m
        mass = np.maximum(Um.sum(axis=0), 1e-12)
        V = (Um.T @ Z) / mass[:, None]
        D = np.empty((n_samples, 2))
        for j in range(2):
            R = Z - V[j]
            P = (Um[:, j, None] * R).T @ R / mass[j]
            P += (1e-9 * max(np.trace(P) / dim, 1e-12)) * np.eye(dim)
            _, logdet = np.linalg.slogdet(P)
            norm_matrix = np.exp(logdet / dim) * np.linalg.inv(P)
            D[:, j] = np.einsum("ij,jk,ik->i", R, norm_matrix, R)
        U_new = _memberships_from_errors(np.maximum(D, 0.0), 1.0 / (m - 1.0))
        done = np.abs(U_new - U).max() <= tol
        U = U_new
        if done:
            break
    return U


def _quadratic_form(
    Xe: FloatArray, y: FloatArray, W: FloatArray, estimation: str
) -> tuple[FloatArray, FloatArray]:
    """Hessian and linear term of the weighted least-squares problem for both planes."""
    if estimation == "local":
        blocks = [Xe.T @ (W[:, i, None] * Xe) for i in range(2)]
        linear = [Xe.T @ (W[:, i] * y) for i in range(2)]
        return block_diag(*blocks), np.concatenate(linear)
    F = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-300)
    Xd = np.hstack([F[:, [0]] * Xe, F[:, [1]] * Xe])
    return Xd.T @ Xd, Xd.T @ y


def _tls_planes(Xe: FloatArray, y: FloatArray, W: FloatArray, y_scale: float) -> FloatArray:
    """Weighted total-least-squares plane of each cluster.

    Total least squares minimises the *orthogonal* distances to the plane, so
    errors in the regressors are treated like errors in the output.  The plane
    passes through the weighted centre of the cluster and its normal is the
    right singular vector of the smallest singular value of the centred data.
    The output is divided by ``y_scale`` so that distances are measured in
    comparable units (the inputs are already standardised).
    """
    Xs = Xe[:, :-1]
    theta = np.empty((2, Xe.shape[1]))
    for i in range(2):
        w = W[:, i]
        mass = max(float(w.sum()), 1e-300)
        cx = (w @ Xs) / mass
        cy = float(w @ y) / mass
        root = np.sqrt(w)[:, None]
        Z = root * np.column_stack([Xs - cx, (y - cy) / y_scale])
        normal = np.linalg.svd(Z, full_matrices=False)[2][-1]
        if abs(normal[-1]) > 1e-8 * float(np.abs(normal).max()):
            coef = -normal[:-1] / normal[-1] * y_scale
        else:  # the best-fitting plane is vertical: fall back to ordinary least squares
            coef = np.linalg.lstsq(root * (Xs - cx), root[:, 0] * (y - cy), rcond=None)[0]
        theta[i, :-1] = coef
        theta[i, -1] = cy - cx @ coef
    return theta


def _hinge_kind(Xe: FloatArray, y: FloatArray, theta: FloatArray) -> tuple[str, float]:
    """The envelope (max or min) of the two planes that describes the data better."""
    planes = Xe @ theta.T
    sse_max = float(np.sum((y - planes.max(axis=1)) ** 2))
    sse_min = float(np.sum((y - planes.min(axis=1)) ** 2))
    return ("max", sse_max) if sse_max <= sse_min else ("min", sse_min)


@dataclass(frozen=True)
class _Problem:
    """Everything a plane step needs besides the data and the weights."""

    estimation: str
    orientation: str
    y_scale: float = 1.0
    A_user: FloatArray | None = None
    b_user: FloatArray | None = None
    A_eq: FloatArray | None = None
    b_eq: FloatArray | None = None


def _plane_step(
    Xe: FloatArray, y: FloatArray, W: FloatArray, problem: _Problem
) -> tuple[FloatArray, str, float]:
    """Best pair of planes for the sample weights ``W``; returns (theta, kind, sse)."""
    estimation, orientation = problem.estimation, problem.orientation
    A_user, b_user = problem.A_user, problem.b_user
    if estimation == "tls":
        candidate = _tls_planes(Xe, y, W, problem.y_scale)
        kind, sse = _hinge_kind(Xe, y, candidate)
        return candidate, kind, sse
    n1 = Xe.shape[1]
    mass = np.maximum(W.sum(axis=0), 1e-12)
    v = (W.T @ Xe) / mass[:, None]
    H, c = _quadratic_form(Xe, y, W, estimation)
    # The two cluster centres must lie on opposite sides of the hinge.  The constraint
    # holds in one of two orientations, so both programmes are solved.
    crossing = np.vstack([np.concatenate([v[0], -v[0]]), np.concatenate([-v[1], v[1]])])
    best: tuple[float, FloatArray, str, float] | None = None
    for sign in (1.0, -1.0):
        A = sign * crossing
        b = np.zeros(2)
        if A_user is not None and b_user is not None:
            A = np.vstack([A_user, A])
            b = np.concatenate([b_user, b])
        try:
            flat = solve_qp(H, c, A, b, problem.A_eq, problem.b_eq)
        except InfeasibleConstraintsError:
            continue  # the constraints rule this orientation out
        candidate = flat.reshape(2, n1)
        kind, sse = _hinge_kind(Xe, y, candidate)
        # "objective": two coincident planes are feasible for both orientations, so the
        # smaller objective is never worse than a single plane.  "error": the hinge
        # error decides.
        score = float(0.5 * flat @ H @ flat - c @ flat) if orientation == "objective" else sse
        if best is None or score < best[0]:
            best = (score, candidate, kind, sse)
    if best is None:
        raise InfeasibleConstraintsError(
            "The constraints leave no hinge: with them the two planes cannot be made "
            "to meet where the data are."
        )
    return best[1], best[2], best[3]


def _fcrm_hinge(
    Xe: FloatArray,
    y: FloatArray,
    U: FloatArray,
    *,
    m: float,
    max_iter: int,
    tol: float,
    problem: _Problem,
) -> tuple[FloatArray, str, FloatArray, float, int, bool]:
    """Alternating optimisation of the two planes and the fuzzy partition."""
    theta, kind, sse = np.zeros((2, Xe.shape[1])), "max", np.inf
    converged = False
    n_iter = 0
    for n_iter in range(1, max_iter + 1):  # noqa: B007
        theta, kind, sse = _plane_step(Xe, y, U**m, problem)
        E = (y[:, None] - Xe @ theta.T) ** 2
        # on purpose sharper than the minimiser, 1 / (m - 1); see fit_hinge
        U_new = _memberships_from_errors(E, 2.0 / (m - 1.0))
        change = float(np.abs(U_new - U).max())
        U = U_new
        if change < tol:
            converged = True
            break
    return theta, kind, U, sse, n_iter, converged


def _refine_crisp(
    Xe: FloatArray,
    y: FloatArray,
    theta: FloatArray,
    kind: str,
    sse: float,
    *,
    steps: int,
    problem: _Problem,
    min_side: int,
) -> tuple[FloatArray, str, float]:
    """Hinge-finding steps on the crisp partition, kept only while the error decreases."""
    if problem.estimation == "global":  # on a crisp partition the blend is the local fit
        problem = replace(problem, estimation="local")
    for _ in range(steps):
        first = _first_plane_active(Xe, theta, kind)
        if min(int(first.sum()), int((~first).sum())) < min_side:
            break
        W = np.column_stack([first, ~first]).astype(float)
        new_theta, new_kind, new_sse = _plane_step(Xe, y, W, problem)
        if new_sse >= sse * (1.0 - 1e-12) or not _supported(Xe, new_theta, new_kind, min_side):
            break
        theta, kind, sse = new_theta, new_kind, new_sse
    return theta, kind, sse


def _first_plane_active(Xe: FloatArray, theta: FloatArray, kind: str) -> np.ndarray:
    h = Xe @ (theta[0] - theta[1])
    return np.asarray(h >= 0 if kind == "max" else h <= 0)


def _supported(Xe: FloatArray, theta: FloatArray, kind: str, min_side: int) -> bool:
    """Whether each plane of the hinge is the active one for at least ``min_side`` samples.

    A plane that is active for one or two samples is hardly determined by the data.  It
    can come out almost vertical and send the prediction far outside the range of the
    target a short way from those samples.  Two coincident planes need no support.
    """
    if np.allclose(theta[0], theta[1]):
        return True
    first = _first_plane_active(Xe, theta, kind)
    return min(int(first.sum()), int((~first).sum())) >= min_side


def _one_plane_for_both(
    Xe: FloatArray, y: FloatArray, problem: _Problem
) -> tuple[FloatArray, str, float]:
    """Both planes fitted to all samples, under the constraints.

    Without a constraint that tells the planes apart the two planes coincide and the
    node is a linear model.
    """
    H, c = _quadratic_form(Xe, y, np.ones((Xe.shape[0], 2)), "local")
    flat = solve_qp(H, c, problem.A_user, problem.b_user, problem.A_eq, problem.b_eq)
    theta = flat.reshape(2, Xe.shape[1])
    kind, sse = _hinge_kind(Xe, y, theta)
    return theta, kind, sse


def _standardise(X: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale = np.where(scale > 1e-12 * np.maximum(np.abs(mean), 1.0), scale, 1.0)
    return (X - mean) / scale, mean, scale


def _to_original_units(theta_s: FloatArray, mean: FloatArray, scale: FloatArray) -> FloatArray:
    """Map plane parameters fitted on standardised inputs back to the original inputs."""
    theta = theta_s.copy()
    theta[:, :-1] = theta_s[:, :-1] / scale
    theta[:, -1] = theta_s[:, -1] - theta_s[:, :-1] @ (mean / scale)
    return theta


def _check_constraints(
    constraints: tuple[ArrayLike, ArrayLike] | None,
    n_features: int,
    name: str = "constraints",
    relation: str = "<=",
) -> tuple[FloatArray, FloatArray] | None:
    if constraints is None:
        return None
    try:
        A, b = constraints
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a tuple (A, b) meaning A @ theta {relation} b.") from exc
    A = np.atleast_2d(np.asarray(A, dtype=float))
    b = np.atleast_1d(np.asarray(b, dtype=float))
    width = 2 * (n_features + 1)
    if A.shape[1] != width:
        raise ValueError(
            f"{name}: A must have {width} columns (two planes of {n_features} "
            f"coefficients and an intercept each), got {A.shape[1]}."
        )
    if A.shape[0] != b.shape[0]:
        raise ValueError(f"{name}: A has {A.shape[0]} rows but b has {b.shape[0]} entries.")
    return A, b


def _treats_planes_differently(
    inequality: tuple[FloatArray, FloatArray] | None,
    equality: tuple[FloatArray, FloatArray] | None,
    n1: int,
) -> bool:
    """Whether exchanging the two planes changes what the constraints allow.

    Which plane is the first is decided by the start of the clustering.  Constraints
    written for both planes alike do not depend on it; any other constraint does, and
    the fit then tries both ways of numbering the planes.
    """

    def exchanged(A: FloatArray) -> FloatArray:
        return np.hstack([A[:, n1:], A[:, :n1]])

    if inequality is not None:
        A, b = inequality
        rows = np.column_stack([A, b])
        tolerance = 1e-9 * max(float(np.abs(rows).max(initial=0.0)), 1.0)
        for row in np.column_stack([exchanged(A), b]):
            if not np.any(np.all(np.abs(rows - row) <= tolerance, axis=1)):
                return True
    if equality is not None:
        A, b = equality
        rows = np.column_stack([A, b])
        both = np.vstack([rows, np.column_stack([exchanged(A), b])])
        if np.linalg.matrix_rank(both) > np.linalg.matrix_rank(rows):
            return True
    return False


def fit_hinge(
    X: ArrayLike,
    y: ArrayLike,
    *,
    m: float = 2.0,
    max_iter: int = 50,
    tol: float = 1e-6,
    n_init: int = 3,
    init: str = "gk",
    estimation: str = "local",
    orientation: str = "objective",
    refine_steps: int = 5,
    min_side: int | None = None,
    constraints: tuple[ArrayLike, ArrayLike] | None = None,
    equality_constraints: tuple[ArrayLike, ArrayLike] | None = None,
    random_state: int | np.random.RandomState | None = None,
) -> HingeFit:
    r"""Identify one hinging hyperplane by constrained fuzzy c-regression.

    The functional :math:`\sum_{i=1}^{2}\sum_k \mu_{ik}^m (y_k - x_{e,k}^T\theta_i)^2`
    guides the search, which alternates between a quadratic programme for the
    plane parameters and an update of the memberships.  The programme
    carries the *crossing constraint*: the membership-weighted centres of the
    two clusters must lie on opposite sides of the hinge, which forces the
    planes to intersect inside the data.

    The memberships are proportional to :math:`e_{ik}^{-2/(m-1)}`, where
    :math:`e_{ik}` is the *squared* error of plane ``i`` at sample ``k``.  This
    is sharper than the minimiser of the functional, whose exponent is
    :math:`1/(m-1)`: it is the partition that is optimal for the fuzziness
    ``(m + 1) / 2``.  It keeps the planes of a constrained fit from collapsing
    into one.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
    y : array-like of shape (n_samples,)
    m : float, default=2.0
        Fuzziness exponent, ``m > 1``.
    max_iter : int, default=50
        Maximum number of alternating-optimisation steps per start.  The
        clustering can need more steps to settle; the crisp steps that follow
        (``refine_steps``) finish the work, so a higher limit costs time and
        was not found to give better or more reproducible trees.
    tol : float, default=1e-6
        The iteration stops when no membership changes by more than ``tol``.
    n_init : int, default=3
        Number of starts; the hinge with the smallest squared error is kept.
    init : {"gk", "random"}, default="gk"
        ``"gk"`` starts from a two-cluster Gustafson-Kessel partition of the
        joint input-output data; ``"random"`` from a random fuzzy partition.
    estimation : {"local", "global", "tls"}, default="local"
        ``"local"`` fits each plane by membership-weighted least squares.
        ``"global"`` fits the membership-weighted blend of both planes to the
        data.  ``"tls"`` fits each plane by membership-weighted *total* least
        squares, which allows for errors in the regressors as well as in the
        output; it has no quadratic programme, so the crossing constraint is
        not imposed and neither kind of user constraint is available.
    orientation : {"objective", "error"}, default="objective"
        The crossing constraint can hold in two orientations, and both are
        solved.  ``"objective"`` keeps the one with the smaller clustering
        objective, which cannot end in two coincident planes unless a single
        plane is optimal.  ``"error"`` keeps the one whose hinge has the smaller
        squared error; it can settle on two coincident planes.
    refine_steps : int, default=5
        Number of additional hinge-finding steps on the *crisp* partition that
        the hinge induces (least squares on each side, as in Breiman's
        algorithm), applied after the fuzzy clustering and kept only while the
        squared error decreases.  The fuzzy clustering locates the hinge; these
        steps polish the planes for the hinge function that is finally used.
        ``0`` switches the polish off.
    min_side : int, optional
        Smallest number of samples for which each plane of the hinge has to be
        the active one.  A plane that rests on one or two samples can point
        almost anywhere, so a hinge with fewer samples on one side is not
        accepted; if no start gives an accepted hinge, one plane is fitted to
        all samples and the result is a linear model.  Defaults to
        ``2 * (n_features + 1)``, twice the number of parameters of a plane.
    constraints : tuple (A, b), optional
        Additional linear inequality constraints ``A @ theta <= b`` on the
        stacked parameter vector ``theta = [theta_1, theta_2]``, each block
        holding ``n_features`` coefficients followed by the intercept.  Use
        them to encode prior knowledge such as sign or gain bounds; the
        functions in :mod:`hingekit.constraints` build them.  A constraint that
        is not the same for both planes holds for the planes in the order in
        which they are returned; the fit tries both ways of numbering them, so
        the result does not depend on how a start happened to number them.
        With constraints that are the same for both planes, and without
        constraints, the planes are numbered so that the first one is the
        active plane at the first sample.
    equality_constraints : tuple (A, b), optional
        Linear equality constraints ``A @ theta == b`` on the same stacked
        vector.  Requiring some coefficients of the two planes to be equal
        gives both local models the same behaviour in those regressors; with
        the lagged outputs of a NARX model this yields a Hammerstein-type
        structure, in which only the input nonlinearity changes between the
        operating regions.
    random_state : int, RandomState instance or None, default=None

    Returns
    -------
    HingeFit
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    if X.ndim != 2:
        raise ValueError(f"X must be 2-dimensional, got shape {X.shape}.")
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"X has {X.shape[0]} samples but y has {y.shape[0]}.")
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError("X and y must not contain NaN or infinite values.")
    for name, value in (("n_init", n_init), ("max_iter", max_iter), ("refine_steps", refine_steps)):
        check_integer(value, name)
    if min_side is not None:
        check_integer(min_side, "min_side")
    if m <= 1.0:
        raise ValueError(f"m must be greater than 1, got {m}.")
    if init not in _INIT:
        raise ValueError(f"init must be one of {_INIT}, got {init!r}.")
    if estimation not in _ESTIMATION:
        raise ValueError(f"estimation must be one of {_ESTIMATION}, got {estimation!r}.")
    if orientation not in _ORIENTATION:
        raise ValueError(f"orientation must be one of {_ORIENTATION}, got {orientation!r}.")
    if n_init < 1 or max_iter < 1:
        raise ValueError("n_init and max_iter must be at least 1.")
    if refine_steps < 0:
        raise ValueError(f"refine_steps must be non-negative, got {refine_steps}.")
    n_samples, n_features = X.shape
    side = 2 * (n_features + 1) if min_side is None else int(min_side)
    if side < 1:
        raise ValueError(f"min_side must be at least 1, got {min_side}.")
    checked = _check_constraints(constraints, n_features)
    checked_eq = _check_constraints(equality_constraints, n_features, "equality_constraints", "==")
    if estimation == "tls" and (checked is not None or checked_eq is not None):
        raise ValueError("estimation='tls' does not support constraints.")
    if checked is not None or checked_eq is not None:
        # A set of constraints that no pair of planes satisfies is an error of the
        # caller; it is reported here, once, and not answered with a model that breaks it.
        width = 2 * (n_features + 1)
        try:
            solve_qp(
                np.eye(width),
                np.zeros(width),
                *(checked or (None, None)),
                *(checked_eq or (None, None)),
            )
        except InfeasibleConstraintsError as exc:
            raise ValueError(
                "constraints and equality_constraints cannot all be satisfied: "
                "no pair of planes fulfils them."
            ) from exc
    rng = check_random_state(random_state)

    # Too few samples for two planes: fall back to one least-squares plane.
    too_few = n_samples < max(2 * side, 2 * (n_features + 1) + 2)
    if too_few and checked is None and checked_eq is None:
        coef, *_ = np.linalg.lstsq(add_intercept(X), y, rcond=None)
        hinge = HingeFunction(np.vstack([coef, coef]), "max")
        residual = y - hinge(X)
        return HingeFit(
            hinge, np.full((n_samples, 2), 0.5), float(residual @ residual), 1.0, 0, True
        )

    Xs, mean, scale = _standardise(X)
    Xe = add_intercept(Xs)
    y_scale = float(y.std()) or 1.0
    # theta_original = T @ theta_standardised for each plane.
    T = np.eye(n_features + 1)
    T[np.arange(n_features), np.arange(n_features)] = 1.0 / scale
    T[-1, :-1] = -mean / scale
    TT = block_diag(T, T)
    problem = _Problem(
        estimation=estimation,
        orientation=orientation,
        y_scale=y_scale,
        A_user=None if checked is None else checked[0] @ TT,
        b_user=None if checked is None else checked[1],
        A_eq=None if checked_eq is None else checked_eq[0] @ TT,
        b_eq=None if checked_eq is None else checked_eq[1],
    )

    def linear_model() -> HingeFit:
        if estimation == "tls":
            theta_s = _tls_planes(Xe, y, np.ones((n_samples, 2)), y_scale)
            kind, sse = _hinge_kind(Xe, y, theta_s)
        else:
            theta_s, kind, sse = _one_plane_for_both(Xe, y, problem)
        hinge = HingeFunction(_to_original_units(theta_s, mean, scale), kind)
        return HingeFit(hinge, np.full((n_samples, 2), 0.5), sse, 1.0, 0, True)

    # Too few samples for two planes, with constraints.
    if too_few:
        return linear_model()

    # A constraint that tells the planes apart holds for "the first" plane, and the
    # start decides which cluster that is.  Both numberings are then tried.
    both_numberings = _treats_planes_differently(checked, checked_eq, n_features + 1)
    best: tuple[FloatArray, str, FloatArray, float, int, bool] | None = None
    for _ in range(n_init):
        if init == "gk":
            Z = np.column_stack([Xs, (y - y.mean()) / y_scale])
            U0 = _gk_memberships(Z, rng, m=m)
        else:
            U0 = rng.random_sample((n_samples, 2)) + 1e-3
            U0 /= U0.sum(axis=1, keepdims=True)
        for U_start in (U0, U0[:, ::-1]) if both_numberings else (U0,):
            run = _fcrm_hinge(Xe, y, U_start, m=m, max_iter=max_iter, tol=tol, problem=problem)
            if refine_steps:
                theta_r, kind_r, sse_r = _refine_crisp(
                    Xe,
                    y,
                    run[0],
                    run[1],
                    run[3],
                    steps=refine_steps,
                    problem=problem,
                    min_side=side,
                )
                run = (theta_r, kind_r, run[2], sse_r, run[4], run[5])
            if not _supported(Xe, run[0], run[1], side):
                continue
            if best is None or run[3] < best[3]:
                best = run
    if best is None:  # every start put the kink where one plane has too few samples
        return linear_model()
    theta_s, kind, U, sse, n_iter, converged = best
    if not both_numberings and not _first_plane_active(Xe[:1], theta_s, kind)[0]:
        # The two ways of numbering the planes are the same model, and which of them a
        # start arrives at is a matter of rounding.  In a tree the numbering decides
        # which child is fitted first and so which random starts it gets.  One numbering
        # is therefore the rule: the first plane is the one active at the first sample.
        theta_s, U = theta_s[::-1].copy(), U[:, ::-1].copy()
    hinge = HingeFunction(_to_original_units(theta_s, mean, scale), kind)
    n_first = int(hinge.first_plane_active(X).sum())
    condition = 1.0 - abs(n_first - float(U[:, 0].sum())) / float(U.sum())
    return HingeFit(hinge, U, sse, float(condition), n_iter, converged)


# --------------------------------------------------------------------------------------
# The tree
# --------------------------------------------------------------------------------------
@dataclass
class HingeNode:
    """One node of a :class:`HingingHyperplaneTree`.

    The node model is a hinge.  In an internal node the hinge also defines the
    split: samples for which plane 1 is active go to ``left``, the others to
    ``right``.
    """

    node_id: int
    depth: int
    n_samples: int
    hinge: HingeFunction
    sse: float
    rmse: float
    condition: float
    n_iter: int = 0
    left: HingeNode | None = field(default=None, repr=False)
    right: HingeNode | None = field(default=None, repr=False)

    @property
    def is_leaf(self) -> bool:
        return self.left is None


class HingingHyperplaneTree(RegressorMixin, BaseEstimator):
    """Binary regression tree whose nodes are hinging hyperplanes.

    Every node holds a hinge identified by constrained fuzzy c-regression
    (:func:`fit_hinge`).  The hinge splits the node's data into the operating
    regions of its two planes, and each region is modelled by a hinge again.
    Splits are therefore oblique and no splitting variable has to be searched
    for.  The terminal nodes together form a continuous-within-leaf,
    piecewise-linear model with two affine pieces per leaf.

    Parameters
    ----------
    max_depth : int, default=3
        Maximum depth of the tree; the root alone is depth 0.  A tree of depth
        ``d`` holds at most ``2**(d + 1) - 1`` hinges.
    growth : {"balanced", "greedy"}, default="balanced"
        ``"balanced"`` splits every node down to ``max_depth``.  ``"greedy"``
        repeatedly splits the worst-performing leaf until ``max_leaves`` leaves
        exist.
    max_leaves : int, optional
        Leaf budget for greedy growth.  Defaults to ``2**max_depth``.
    split_criterion : {"sse", "rmse"}, default="sse"
        How greedy growth picks the leaf to split: the largest sum of squared
        errors, or the largest root mean squared error.
    min_samples_leaf : int, optional
        A node is split only if both children receive at least this many
        samples.  Defaults to ``4 * (n_features + 1)``.  The hinge of a node is
        accepted only if each of its two planes is the active one for at least
        half as many samples, and for no fewer than ``n_features + 2``;
        otherwise the node gets a single plane.  This keeps a plane from
        resting on one or two samples.
    require_improvement : bool, default=True
        Keep a split only if the two children together have a smaller sum of
        squared errors than their parent.  ``False`` splits whenever enough
        samples are available.
    m : float, default=2.0
        Fuzziness exponent of the regression clustering.
    max_iter : int, default=50
    tol : float, default=1e-6
    n_init : int, default=3
        Number of starts per node.
    init : {"gk", "random"}, default="gk"
    estimation : {"local", "global", "tls"}, default="local"
        How the planes are estimated; see :func:`fit_hinge`.
    orientation : {"objective", "error"}, default="objective"
        How the orientation of the crossing constraint is chosen; see :func:`fit_hinge`.
    refine_steps : int, default=5
        Crisp hinge-finding steps after the fuzzy clustering; see :func:`fit_hinge`.
        ``0`` switches them off.
    constraints : tuple (A, b), optional
        Linear inequality constraints applied to the hinge of every node; see
        :func:`fit_hinge`.
    equality_constraints : tuple (A, b), optional
        Linear equality constraints applied to the hinge of every node; see
        :func:`fit_hinge`.
    method : {"fcrm", "newton", "hfa"}, default="fcrm"
        How the hinge of a node is found: by constrained fuzzy c-regression
        (:func:`fit_hinge`), or by the damped Newton or the plain hinge-finding
        algorithm (:func:`fit_hinge_classical`).  Constraints need ``"fcrm"``.
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    tree_ : HingeNode
        Root of the fitted tree.
    nodes_ : list of HingeNode
        All nodes in breadth-first order; ``node_id`` indexes this list.
    leaves_ : list of HingeNode
    n_nodes_, n_leaves_, depth_ : int
    n_iter_ : int
        Largest number of alternating-optimisation steps used at any node.
    n_features_in_ : int

    References
    ----------
    T. Kenesei, J. Abonyi, "Hinging hyperplane based regression tree identified
    by fuzzy clustering and its application", Applied Soft Computing 13(2),
    782-792, 2013.

    L. Breiman, "Hinging hyperplanes for regression, classification, and
    function approximation", IEEE Trans. Information Theory 39(3), 999-1013, 1993.

    R. J. Hathaway, J. C. Bezdek, "Switching regression models and fuzzy
    clustering", IEEE Trans. Fuzzy Systems 1(3), 195-204, 1993.

    Examples
    --------
    >>> import numpy as np
    >>> from hingekit import HingingHyperplaneTree
    >>> rng = np.random.default_rng(0)
    >>> X = rng.uniform(-2, 2, size=(300, 1))
    >>> y = np.maximum(0.5 * X[:, 0], -X[:, 0] + 0.3)
    >>> tree = HingingHyperplaneTree(max_depth=0, random_state=0).fit(X, y)
    >>> bool(tree.score(X, y) > 0.99)
    True
    """

    def __init__(
        self,
        max_depth: int = 3,
        *,
        growth: str = "balanced",
        max_leaves: int | None = None,
        split_criterion: str = "sse",
        min_samples_leaf: int | None = None,
        require_improvement: bool = True,
        m: float = 2.0,
        max_iter: int = 50,
        tol: float = 1e-6,
        n_init: int = 3,
        init: str = "gk",
        estimation: str = "local",
        orientation: str = "objective",
        refine_steps: int = 5,
        constraints: tuple[ArrayLike, ArrayLike] | None = None,
        equality_constraints: tuple[ArrayLike, ArrayLike] | None = None,
        method: str = "fcrm",
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.max_depth = max_depth
        self.growth = growth
        self.max_leaves = max_leaves
        self.split_criterion = split_criterion
        self.min_samples_leaf = min_samples_leaf
        self.require_improvement = require_improvement
        self.m = m
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.init = init
        self.estimation = estimation
        self.orientation = orientation
        self.refine_steps = refine_steps
        self.constraints = constraints
        self.equality_constraints = equality_constraints
        self.method = method
        self.random_state = random_state

    # ------------------------------------------------------------------ fitting
    def _make_node(
        self, X: FloatArray, y: FloatArray, depth: int, rng: np.random.RandomState
    ) -> HingeNode:
        if self.method != "fcrm":
            from .hingefinding import fit_hinge_classical

            fit = fit_hinge_classical(
                X,
                y,
                method=self.method,
                n_init=self.n_init,
                min_side=self._min_side,
                random_state=rng,
            )
            return HingeNode(-1, depth, X.shape[0], fit.hinge, fit.sse, fit.rmse, 1.0, fit.n_iter)
        fit = fit_hinge(
            X,
            y,
            m=self.m,
            max_iter=self.max_iter,
            tol=self.tol,
            n_init=self.n_init,
            init=self.init,
            estimation=self.estimation,
            orientation=self.orientation,
            refine_steps=self.refine_steps,
            min_side=self._min_side,
            constraints=self.constraints,
            equality_constraints=self.equality_constraints,
            random_state=rng,
        )
        return HingeNode(
            node_id=-1,
            depth=depth,
            n_samples=X.shape[0],
            hinge=fit.hinge,
            sse=fit.sse,
            rmse=fit.rmse,
            condition=fit.condition,
            n_iter=fit.n_iter,
        )

    def _try_split(
        self,
        node: HingeNode,
        X: FloatArray,
        y: FloatArray,
        min_leaf: int,
        rng: np.random.RandomState,
    ) -> np.ndarray | None:
        """Attach two children to ``node`` if the split is admissible; return its mask."""
        if node.depth >= self.max_depth or node.hinge.is_linear:
            return None
        mask = node.hinge.first_plane_active(X)
        n_left = int(mask.sum())
        if min(n_left, X.shape[0] - n_left) < min_leaf:
            return None
        left = self._make_node(X[mask], y[mask], node.depth + 1, rng)
        right = self._make_node(X[~mask], y[~mask], node.depth + 1, rng)
        if self.require_improvement and left.sse + right.sse >= node.sse:
            return None
        node.left, node.right = left, right
        return mask

    def fit(self, X: ArrayLike, y: ArrayLike) -> HingingHyperplaneTree:
        """Grow the tree on the training data ``(X, y)``."""
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=True)
        y = np.asarray(y, dtype=float)
        if self.growth not in _GROWTH:
            raise ValueError(f"growth must be one of {_GROWTH}, got {self.growth!r}.")
        if self.split_criterion not in _SPLIT_CRITERIA:
            raise ValueError(
                f"split_criterion must be one of {_SPLIT_CRITERIA}, got {self.split_criterion!r}."
            )
        check_integer(self.max_depth, "max_depth")
        for name in ("max_leaves", "min_samples_leaf"):
            if getattr(self, name) is not None:
                check_integer(getattr(self, name), name)
        if self.max_depth < 0:
            raise ValueError(f"max_depth must be non-negative, got {self.max_depth}.")
        if self.method not in ("fcrm", "newton", "hfa"):
            raise ValueError(f"method must be 'fcrm', 'newton' or 'hfa', got {self.method!r}.")
        if self.method != "fcrm" and (
            self.constraints is not None or self.equality_constraints is not None
        ):
            raise ValueError("Constraints need method='fcrm'.")
        n_features = X.shape[1]
        min_leaf = (
            4 * (n_features + 1) if self.min_samples_leaf is None else int(self.min_samples_leaf)
        )
        if min_leaf < 1:
            raise ValueError(f"min_samples_leaf must be at least 1, got {min_leaf}.")
        # Each plane of a hinge is a local model of its own and needs samples of its own.
        self._min_side = max(n_features + 2, min_leaf // 2)
        rng = check_random_state(self.random_state)

        root = self._make_node(X, y, 0, rng)
        if self.growth == "balanced":
            queue = [(root, X, y)]
            while queue:
                node, Xn, yn = queue.pop(0)
                mask = self._try_split(node, Xn, yn, min_leaf, rng)
                if mask is not None:
                    assert node.left is not None and node.right is not None
                    queue.append((node.left, Xn[mask], yn[mask]))
                    queue.append((node.right, Xn[~mask], yn[~mask]))
        else:
            max_leaves = 2**self.max_depth if self.max_leaves is None else int(self.max_leaves)
            if max_leaves < 1:
                raise ValueError(f"max_leaves must be at least 1, got {max_leaves}.")
            open_leaves = [(root, X, y)]
            closed = 0
            while open_leaves and len(open_leaves) + closed < max_leaves:
                scores = [getattr(leaf[0], self.split_criterion) for leaf in open_leaves]
                node, Xn, yn = open_leaves.pop(int(np.argmax(scores)))
                mask = self._try_split(node, Xn, yn, min_leaf, rng)
                if mask is None:
                    closed += 1
                    continue
                assert node.left is not None and node.right is not None
                open_leaves.append((node.left, Xn[mask], yn[mask]))
                open_leaves.append((node.right, Xn[~mask], yn[~mask]))

        nodes: list[HingeNode] = []
        frontier = [root]
        while frontier:
            node = frontier.pop(0)
            node.node_id = len(nodes)
            nodes.append(node)
            if node.left is not None and node.right is not None:
                frontier.extend([node.left, node.right])
        self.tree_ = root
        self.nodes_ = nodes
        self.leaves_ = [node for node in nodes if node.is_leaf]
        self.n_nodes_ = len(nodes)
        self.n_leaves_ = len(self.leaves_)
        self.depth_ = max(node.depth for node in nodes)
        self.n_iter_ = max(node.n_iter for node in nodes)
        return self

    # --------------------------------------------------------------- prediction
    def _route(self, X: FloatArray) -> np.ndarray:
        """Node id of the leaf each sample falls into."""
        leaf_of = np.zeros(X.shape[0], dtype=int)
        stack = [(self.tree_, np.arange(X.shape[0]))]
        while stack:
            node, idx = stack.pop()
            if node.left is None or node.right is None or idx.size == 0:
                leaf_of[idx] = node.node_id
                continue
            mask = node.hinge.first_plane_active(X[idx])
            stack.append((node.left, idx[mask]))
            stack.append((node.right, idx[~mask]))
        return leaf_of

    def apply(self, X: ArrayLike) -> np.ndarray:
        """Return the ``node_id`` of the leaf every sample ends up in."""
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        return self._route(X)

    def predict(self, X: ArrayLike) -> FloatArray:
        """Piecewise-linear prediction, shape ``(n_samples,)``."""
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        leaf_of = self._route(X)
        out = np.empty(X.shape[0])
        for node_id in np.unique(leaf_of):
            idx = leaf_of == node_id
            out[idx] = self.nodes_[node_id].hinge(X[idx])
        return out

    def local_models(self, X: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Affine model that is active at each sample.

        Returns ``(coef, intercept)`` with shapes ``(n_samples, n_features)``
        and ``(n_samples,)`` such that ``predict(X) == (coef * X).sum(1) +
        intercept``.  This is the local linearisation a model-based controller
        needs at an operating point.
        """
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        leaf_of = self._route(X)
        params = np.empty((X.shape[0], X.shape[1] + 1))
        for node_id in np.unique(leaf_of):
            idx = leaf_of == node_id
            params[idx] = self.nodes_[node_id].hinge.active_parameters(X[idx])
        return params[:, :-1], params[:, -1]

    # ------------------------------------------------------------- inspection
    def node_table(self) -> list[dict[str, Any]]:
        """Per-node statistics as a list of records (ready for ``pandas.DataFrame``)."""
        check_is_fitted(self)
        return [
            {
                "node": node.node_id,
                "depth": node.depth,
                "leaf": node.is_leaf,
                "kind": "linear" if node.hinge.is_linear else node.hinge.kind,
                "n_samples": node.n_samples,
                "rmse": node.rmse,
                "condition": node.condition,
            }
            for node in self.nodes_
        ]

    def describe(self, feature_names: list[str] | None = None, digits: int = 3) -> str:
        """Readable listing of the tree: hinge planes, split rules and node statistics."""
        check_is_fitted(self)
        n = self.n_features_in_
        if feature_names is None:
            feature_names = list(
                getattr(self, "feature_names_in_", [f"x{j + 1}" for j in range(n)])
            )
        if len(feature_names) != n:
            raise ValueError(f"Expected {n} feature names, got {len(feature_names)}.")

        def plane(theta: FloatArray) -> str:
            terms = [f"{theta[j]:+.{digits}g}*{feature_names[j]}" for j in range(n)]
            return " ".join([*terms, f"{theta[-1]:+.{digits}g}"])

        lines: list[str] = []

        def walk(node: HingeNode, indent: int) -> None:
            pad = "  " * indent
            head = f"{pad}node {node.node_id} [N={node.n_samples}, RMSE={node.rmse:.{digits}g}"
            if node.hinge.is_linear:
                lines.append(f"{head}]: y = {plane(node.hinge.theta[0])}")
                return
            lines.append(f"{head}, rho={node.condition:.2f}]: y = {node.hinge.kind}(h1, h2)")
            lines.append(f"{pad}  h1 = {plane(node.hinge.theta[0])}")
            lines.append(f"{pad}  h2 = {plane(node.hinge.theta[1])}")
            if node.left is not None and node.right is not None:
                relation = ">=" if node.hinge.kind == "max" else "<="
                lines.append(f"{pad}  if h1 {relation} h2:")
                walk(node.left, indent + 2)
                lines.append(f"{pad}  else:")
                walk(node.right, indent + 2)

        walk(self.tree_, 0)
        return "\n".join(lines)


#: The tree under the name the other estimators of the package follow.
HingeTreeRegressor = HingingHyperplaneTree
