"""A small dense quadratic-programme solver.

The programmes in this package are small: two hyperplanes with some linear
constraints in the hinge identification, and a few control moves in the
predictive controller.  They are solved exactly, without an optimisation
package: the programme is rewritten as a least-distance problem, which
non-negative least squares solves in a finite number of steps (Lawson and
Hanson, 1974, chapter 23), and the result is recomputed on its active set, so
that active constraints hold to rounding error.  The answer of SciPy's
non-negative least squares is tested against the optimality conditions and
computed again by a routine of this module if it fails them.

A set of constraints that cannot be satisfied is reported, never answered with
a point that breaks it.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable

import numpy as np
from scipy.linalg import LinAlgError, cholesky, null_space, solve_triangular
from scipy.optimize import nnls

from ._utils import FloatArray

__all__ = ["InfeasibleConstraintsError", "solve_qp"]

# Last resort for programmes with this many inequality rows or fewer: every active set.
_MAX_ENUMERATED_CONSTRAINTS = 8
# A least-distance solution farther away than this many times the largest violation
# means that the constraints contradict each other.
_INFEASIBLE = 1e-8


class InfeasibleConstraintsError(ValueError):
    """The linear constraints of a quadratic programme cannot all be satisfied."""


def _is_nnls_solution(E: FloatArray, f: FloatArray, u: FloatArray) -> bool:
    """Whether ``u`` minimises ``||E u - f||`` over ``u >= 0``, by the optimality conditions.

    With the residual ``r = f - E u`` and ``w = E^T r``, no column may still reduce the
    residual (``w <= 0``) and the columns in use are orthogonal to it (``w^T u = 0``).
    For a convex problem the distance to the optimum is bounded by these two numbers,
    so they are tested in the units of the objective: a huge ``u`` whose columns are
    orthogonal to the residual only to nine digits is not a solution.
    """
    if not np.all(np.isfinite(u)) or np.any(u < 0.0):
        return False
    r = f - E @ u
    size = float(np.linalg.norm(r))
    reference = max(float(np.linalg.norm(f)), 1e-300)
    if size <= 1e-9 * reference:
        return True  # nothing is left to reduce
    if size > reference * (1.0 + 1e-9):
        return False  # worse than u = 0
    w = E.T @ r
    length = np.maximum(np.linalg.norm(E, axis=0), 1e-300)
    if np.any(w > 1e-7 * length * size):
        return False
    return bool(abs(float(w @ u)) <= 1e-7 * size * size)


def _nnls(E: FloatArray, f: FloatArray) -> FloatArray:
    """Minimise ``||E u - f||`` over ``u >= 0`` by the algorithm of Lawson and Hanson.

    A plain implementation for the small problems of this module.  It is used where
    the routine of SciPy returns a point that is not a solution, which SciPy 1.15 does
    for some problems.
    """
    n = E.shape[1]
    length = np.linalg.norm(E, axis=0)
    length[length == 0.0] = 1.0
    E = E / length  # columns of unit length: one tolerance fits all of them
    u = np.zeros(n)
    passive = np.zeros(n, dtype=bool)  # the columns in use
    tolerance = 10.0 * np.finfo(float).eps * max(E.shape) * max(float(np.linalg.norm(f)), 1.0)
    for _ in range(3 * n + 10):
        w = E.T @ (f - E @ u)
        w[passive] = -np.inf
        while True:  # bring in the column that reduces the residual most
            j = int(np.argmax(w))
            if w[j] <= tolerance:
                return u / length
            passive[j] = True
            s = np.zeros(n)
            s[passive] = np.linalg.lstsq(E[:, passive], f, rcond=None)[0]
            if s[j] > 0.0:
                break
            passive[j] = False  # rounding: this column does not help after all
            w[j] = -np.inf
        for _ in range(3 * n + 10):  # step back until the columns in use are positive
            if np.all(s[passive] > 0.0):
                break
            blocking = passive & (s <= 0.0)
            alpha = float(np.min(u[blocking] / (u[blocking] - s[blocking])))
            u = u + alpha * (s - u)
            passive &= u > tolerance
            u[~passive] = 0.0
            s = np.zeros(n)
            if passive.any():
                s[passive] = np.linalg.lstsq(E[:, passive], f, rcond=None)[0]
        else:
            break
        u = s
    raise InfeasibleConstraintsError("The constrained estimation did not reach a solution.")


def _checked_nnls(E: FloatArray, f: FloatArray) -> FloatArray:
    """Non-negative least squares by SciPy, verified, and by :func:`_nnls` otherwise."""
    try:
        u, _ = nnls(E, f)
    except RuntimeError:  # iteration limit
        return _nnls(E, f)
    return u if _is_nnls_solution(E, f, u) else _nnls(E, f)


def _least_distance(
    G: FloatArray, h: FloatArray, solve: Callable[[FloatArray, FloatArray], FloatArray]
) -> tuple[FloatArray, np.ndarray]:
    """Minimise ``||z||`` subject to ``G z <= h``; returns ``z`` and the active rows.

    Lawson and Hanson's least-distance programming: with ``E = [-G^T; -h^T]`` and
    ``f = (0, ..., 0, 1)``, the residual ``r = E u - f`` of the non-negative
    least-squares problem ``min ||E u - f||, u >= 0`` gives ``z = -r[:n] / r[n]``.
    A zero residual means that no ``z`` satisfies the constraints.
    """
    n = G.shape[1]
    E = np.vstack([-G.T, -h[None, :]])
    f = np.zeros(n + 1)
    f[n] = 1.0
    u = solve(E, f)
    r = E @ u - f
    if float(np.linalg.norm(r)) < _INFEASIBLE:
        raise InfeasibleConstraintsError("The constraints cannot all be satisfied.")
    return -r[:n] / r[n], np.flatnonzero(u > 0.0)


def _solve_inequality_qp(
    H: FloatArray, c: FloatArray, A: FloatArray | None, b: FloatArray | None
) -> FloatArray:
    n = H.shape[0]
    Hr = H + (1e-10 * max(np.trace(H) / n, 1e-12)) * np.eye(n)
    try:
        L = cholesky(Hr, lower=True)
    except LinAlgError:  # not positive definite to rounding: use the eigenvalues
        w, V = np.linalg.eigh(0.5 * (Hr + Hr.T))
        L = V * np.sqrt(np.maximum(w, 1e-12 * max(float(np.abs(w).max()), 1e-300)))
        Hr = L @ L.T
        triangular = False
    else:
        triangular = True

    def half_solve(rhs: FloatArray) -> FloatArray:
        """``L^{-1} rhs``, where ``Hr = L L^T``."""
        if triangular:
            return np.asarray(solve_triangular(L, rhs, lower=True))
        return np.linalg.solve(L, rhs)

    def half_solve_t(rhs: FloatArray) -> FloatArray:
        """``L^{-T} rhs``."""
        if triangular:
            return np.asarray(solve_triangular(L.T, rhs, lower=False))
        return np.linalg.solve(L.T, rhs)

    theta0 = half_solve_t(half_solve(c))
    if A is None or b is None or A.shape[0] == 0:
        return theta0

    # Rows are brought to unit length, so that one tolerance fits all of them.
    length = np.linalg.norm(A, axis=1)
    empty = length <= 1e-300
    if np.any(b[empty] < 0.0):
        raise InfeasibleConstraintsError("The constraints cannot all be satisfied.")
    A, b = A[~empty] / length[~empty, None], b[~empty] / length[~empty]
    violation = A @ theta0 - b
    if np.all(violation <= 0.0):
        return theta0

    def feasible(theta: FloatArray) -> bool:
        tol = 1e-10 * (1.0 + float(np.abs(b).max()) + float(np.abs(theta).max()))
        return bool(np.all(A @ theta - b <= tol))

    def restored(theta: FloatArray) -> FloatArray:
        """Move a point that violates rows by rounding error onto those rows.

        The correction is the shortest one in the plain Euclidean sense, so it is
        not amplified by the conditioning of ``H``.
        """
        rows = np.zeros(A.shape[0], dtype=bool)
        for _ in range(4):
            excess = A @ theta - b
            if not np.any(excess > 0.0):
                break
            rows |= excess > 0.0
            step, *_ = np.linalg.lstsq(A[rows], -excess[rows], rcond=None)
            theta = theta + step
        return theta

    # A minimiser that breaks rows by rounding error only is moved onto them and kept.
    # Measured in units of such a violation, as below, the programme would be made of
    # rounding errors: a row and its opposite, which the crossing constraint of a hinge
    # is when both cluster centres coincide, then leave no usable least-distance solution.
    if feasible(theta0):
        return np.asarray(restored(theta0), dtype=float)

    # In z = L^T (theta - theta0) the objective is ||z||^2 and the constraints are
    # G z <= -violation.  Lengths are measured in units of the largest violation.
    G = half_solve(A.T).T
    scale = float(violation.max())
    g = np.linalg.norm(G, axis=1)
    K = half_solve_t(G.T)  # Hr^{-1} A^T
    # When H is nearly singular an answer of the least squares that is optimal to ten
    # digits can still name the wrong active rows.  If the first routine leads to no
    # feasible point, the routine of this module is asked.
    for solve in (_checked_nnls, _nnls):
        z, active = _least_distance(G / g[:, None], -violation / (scale * g), solve)
        theta_ld = theta0 + half_solve_t(scale * z)

        # The same solution from its active set, where rounding hurts less: theta0 can
        # be many orders of magnitude larger than the solution.
        loose = 1e-6 * (1.0 + float(np.abs(b).max()) + float(np.abs(theta_ld).max()))
        candidates = [theta_ld]
        idx = list(active)
        for _ in range(2 * A.shape[0] + 2):
            if not idx:
                break
            lam, *_ = np.linalg.lstsq(A[idx] @ K[:, idx], violation[idx], rcond=None)
            if np.any(lam < -1e-9 * (1.0 + float(np.abs(lam).max()))):
                idx.pop(int(np.argmin(lam)))
                continue
            theta = theta0 - K[:, idx] @ lam
            excess = A @ theta - b
            if np.all(excess <= loose):
                candidates.insert(0, theta)
                break
            worst = int(np.argmax(excess))
            if worst in idx:
                break
            idx.append(worst)
        for candidate in candidates:
            theta = restored(candidate)
            if feasible(theta):
                return np.asarray(theta, dtype=float)

    n_rows = A.shape[0]
    if n_rows <= _MAX_ENUMERATED_CONSTRAINTS:
        for size in range(1, min(n_rows, n) + 1):
            for subset in itertools.combinations(range(n_rows), size):
                idx = list(subset)
                try:
                    lam = np.linalg.solve(A[idx] @ K[:, idx], violation[idx])
                except LinAlgError:
                    continue
                if np.any(lam < -1e-9):
                    continue
                theta = restored(theta0 - K[:, idx] @ lam)
                if feasible(theta):
                    return np.asarray(theta, dtype=float)
    raise InfeasibleConstraintsError(
        "The constraints could not be satisfied to the required accuracy; "
        "they contradict each other or nearly do."
    )


def solve_qp(
    H: FloatArray,
    c: FloatArray,
    A: FloatArray | None = None,
    b: FloatArray | None = None,
    A_eq: FloatArray | None = None,
    b_eq: FloatArray | None = None,
) -> FloatArray:
    r"""Minimise :math:`\tfrac12\theta^T H\theta - c^T\theta` under linear constraints.

    Parameters
    ----------
    H : ndarray of shape (n, n)
        Symmetric positive semi-definite matrix.
    c : ndarray of shape (n,)
    A, b : ndarray of shape (m, n) and (m,), optional
        Inequality constraints :math:`A\theta \le b`.
    A_eq, b_eq : ndarray of shape (p, n) and (p,), optional
        Equality constraints :math:`A_{eq}\theta = b_{eq}`.  They are removed
        by a change of variables onto their null space, so the inequality
        programme that remains is smaller.

    Returns
    -------
    ndarray of shape (n,)

    Raises
    ------
    InfeasibleConstraintsError
        If no point satisfies the constraints.  It is a ``ValueError``.

    Notes
    -----
    The unconstrained minimiser is returned when it is feasible.  Otherwise the
    programme is solved as a least-distance problem by non-negative least
    squares and recomputed on the active set that this finds, for any number of
    rows.  The returned point satisfies every constraint to about ten digits
    relative to the size of the numbers involved, and the active ones to
    rounding error.
    """
    if A_eq is None or b_eq is None or A_eq.shape[0] == 0:
        return _solve_inequality_qp(H, c, A, b)
    particular, *_ = np.linalg.lstsq(A_eq, b_eq, rcond=None)
    gap = float(np.abs(A_eq @ particular - b_eq).max())
    size = float(np.abs(A_eq).max()) * float(np.abs(particular).max())
    if gap > 1e-9 * (1.0 + float(np.abs(b_eq).max()) + size):
        raise InfeasibleConstraintsError("The equality constraints contradict each other.")
    N = null_space(A_eq)
    if N.shape[1] == 0:
        theta = np.asarray(particular, dtype=float)
        if A is not None and b is not None and A.shape[0]:
            tol = 1e-10 * (1.0 + float(np.abs(b).max()) + float(np.abs(theta).max()))
            if np.any(A @ theta - b > tol * np.maximum(np.linalg.norm(A, axis=1), 1.0)):
                raise InfeasibleConstraintsError("The constraints cannot all be satisfied.")
        return theta
    H_red = N.T @ H @ N
    c_red = N.T @ (c - H @ particular)
    if A is None or b is None or A.shape[0] == 0:
        z = _solve_inequality_qp(H_red, c_red, None, None)
    else:
        z = _solve_inequality_qp(H_red, c_red, A @ N, b - A @ particular)
    return np.asarray(particular + N @ z, dtype=float)
