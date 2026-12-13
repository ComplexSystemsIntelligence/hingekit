"""The classical ways of finding one hinge.

Breiman (1993) fits a hinge by alternation: assign every sample to the plane
that is active for it, refit each plane by least squares on its samples,
repeat.  Pucar and Sjöberg (1998) showed that one such step is a full Newton
step on the squared error, which explains both its speed and its failures: a
full step can overshoot, cycle, or leave one plane without samples.  A damped
step with a line search removes the failures.  The Hinge Regression Tree of
Li, Lin and Xu (2026) uses the damped step inside an oblique regression tree.

Both variants are offered here next to the clustering-based identification of
:func:`hingekit.fit_hinge`, which they share their result type with.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from sklearn.utils import check_random_state

from ._utils import FloatArray, add_intercept, planes_to_original, standardise
from .hinge import HingeFit, HingeFunction, _gk_memberships

__all__ = ["fit_hinge_classical"]


def _sse(Xe: FloatArray, y: FloatArray, theta: FloatArray, kind: str) -> float:
    planes = Xe @ theta.T
    f = planes.max(axis=1) if kind == "max" else planes.min(axis=1)
    return float(np.sum((y - f) ** 2))


def _ls_step(
    Xe: FloatArray, y: FloatArray, theta: FloatArray, kind: str, ridge: float
) -> FloatArray | None:
    """Least-squares planes on the partition that ``theta`` induces."""
    h = Xe @ (theta[0] - theta[1])
    first = h >= 0 if kind == "max" else h <= 0
    n1 = Xe.shape[1]
    if min(int(first.sum()), int((~first).sum())) < n1:
        return None
    new = np.empty_like(theta)
    reg = ridge * np.eye(n1)
    reg[-1, -1] = 0.0
    for row, mask in enumerate((first, ~first)):
        A = Xe[mask]
        new[row] = np.linalg.solve(A.T @ A + reg + 1e-12 * np.eye(n1), A.T @ y[mask])
    return new


def fit_hinge_classical(
    X: ArrayLike,
    y: ArrayLike,
    *,
    method: str = "newton",
    max_iter: int = 100,
    tol: float = 1e-10,
    n_init: int = 3,
    ridge: float = 0.0,
    min_side: int | None = None,
    random_state: int | np.random.RandomState | None = None,
) -> HingeFit:
    """Find one hinge by the hinge-finding algorithm or its damped Newton form.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
    y : array-like of shape (n_samples,)
    method : {"newton", "hfa"}, default="newton"
        ``"hfa"`` takes the full alternating step of Breiman.  ``"newton"``
        takes the same direction with a backtracking line search, so that the
        squared error never increases.
    max_iter : int, default=100
    tol : float, default=1e-10
        Relative decrease of the squared error at which the search stops.
    n_init : int, default=3
        Starts; each begins from a two-cluster partition of the joint data.
        Both a convex (``max``) and a concave (``min``) hinge are tried.
    ridge : float, default=0.0
        Ridge penalty on the slopes (not the intercepts) of each plane, in
        standardised inputs.
    min_side : int, optional
        Smallest number of samples each plane has to be active for.  Defaults
        to ``2 * (n_features + 1)``.
    random_state : int, RandomState instance or None, default=None

    Returns
    -------
    HingeFit
        ``membership`` holds the crisp partition; ``condition`` is 1.
    """
    if method not in ("newton", "hfa"):
        raise ValueError(f"method must be 'newton' or 'hfa', got {method!r}.")
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    n_samples, n_features = X.shape
    side = 2 * (n_features + 1) if min_side is None else int(min_side)
    rng = check_random_state(random_state)
    Xs, mean, scale = standardise(X)
    Xe = add_intercept(Xs)
    y_scale = float(y.std()) or 1.0

    plane, *_ = np.linalg.lstsq(Xe, y, rcond=None)
    linear_sse = float(np.sum((y - Xe @ plane) ** 2))
    best: tuple[float, FloatArray, str, int, bool] = (
        linear_sse,
        np.vstack([plane, plane]),
        "max",
        0,
        True,
    )
    if n_samples >= 2 * side:
        Z = np.column_stack([Xs, (y - y.mean()) / y_scale])
        for _ in range(n_init):
            U = _gk_memberships(Z, rng, m=2.0)
            first = U[:, 0] >= 0.5
            if min(int(first.sum()), int((~first).sum())) < n_features + 1:
                first = rng.random_sample(n_samples) < 0.5
            start = np.empty((2, n_features + 1))
            for row, mask in enumerate((first, ~first)):
                start[row], *_ = np.linalg.lstsq(Xe[mask], y[mask], rcond=None)
            for kind in ("max", "min"):
                theta = start.copy()
                sse = _sse(Xe, y, theta, kind)
                converged, it = False, 0
                for it in range(1, max_iter + 1):
                    target = _ls_step(Xe, y, theta, kind, ridge)
                    if target is None:
                        break
                    if method == "hfa":
                        new, new_sse = target, _sse(Xe, y, target, kind)
                    else:
                        step, new, new_sse = 1.0, theta, sse
                        while step > 1e-4:
                            trial = theta + step * (target - theta)
                            trial_sse = _sse(Xe, y, trial, kind)
                            if trial_sse < sse:
                                new, new_sse = trial, trial_sse
                                break
                            step *= 0.5
                    if method == "newton" and new_sse >= sse:
                        converged = True
                        break
                    done = abs(sse - new_sse) <= tol * max(sse, 1e-300)
                    cycling = method == "hfa" and new_sse > sse * (1 + 1e-9) and it > 5
                    theta, sse = new, new_sse
                    if done or cycling:
                        converged = done
                        break
                h = Xe @ (theta[0] - theta[1])
                mask = h >= 0 if kind == "max" else h <= 0
                if min(int(mask.sum()), int((~mask).sum())) < side:
                    continue
                if sse < best[0]:
                    best = (sse, theta.copy(), kind, it, converged)
    sse, theta_s, kind, n_iter, converged = best
    h0 = float((Xe[:1] @ (theta_s[0] - theta_s[1]))[0])
    if not (h0 >= 0 if kind == "max" else h0 <= 0):  # the first plane is the one active first
        theta_s = theta_s[::-1].copy()
    hinge = HingeFunction(planes_to_original(theta_s, mean, scale), kind)
    first = hinge.first_plane_active(X)
    membership = np.column_stack([first, ~first]).astype(float)
    return HingeFit(hinge, membership, sse, 1.0, n_iter, converged)
