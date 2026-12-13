"""Hinge models fitted to the global optimum by mixed-integer programming.

Every other identification method of the package is a local search.  For a
small data set the best hinge model can be found with a certificate: Roll,
Bemporad and Ljung (2004) wrote the fit of a sum of hinges as a mixed-integer
programme, in which a binary variable per sample and hinge says on which side
of the hinge the sample lies.  With the sum of absolute errors as the
criterion the programme is linear and the solver that ships with SciPy (HiGHS)
handles it.

The number of binary variables is ``n_samples * n_hinges``; a few dozen
samples and one to three hinges are the practical range.  The use of the
result is as a reference: it shows how far the fast methods are from the
optimum.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from ._utils import FloatArray, add_intercept, planes_to_original, standardise

__all__ = ["GlobalHingeFit", "fit_hinges_global"]


@dataclass(frozen=True)
class GlobalHingeFit:
    """Result of :func:`fit_hinges_global`.

    Attributes
    ----------
    linear : ndarray of shape (n_features + 1,)
    hinges : ndarray of shape (n_hinges, n_features + 1)
    signs : ndarray of shape (n_hinges,)
        The model is ``x_e @ linear + sum_k signs[k] * max(0, x_e @ hinges[k])``.
    sae : float
        Sum of absolute errors on the data.
    optimal : bool
        Whether the solver proved the solution optimal within its limits.
    gap : float
        Relative gap between the solution and the best bound.
    """

    linear: FloatArray
    hinges: FloatArray
    signs: FloatArray
    sae: float
    optimal: bool
    gap: float

    def predict(self, X: ArrayLike) -> FloatArray:
        Xe = add_intercept(np.asarray(X, dtype=float))
        return Xe @ self.linear + np.maximum(Xe @ self.hinges.T, 0.0) @ self.signs


def fit_hinges_global(
    X: ArrayLike,
    y: ArrayLike,
    *,
    signs: ArrayLike = (1.0,),
    big_m: float = 20.0,
    parameter_bound: float = 10.0,
    time_limit: float = 60.0,
) -> GlobalHingeFit:
    """Fit a plane plus a sum of hinges by minimising the sum of absolute errors.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
    y : array-like of shape (n_samples,)
    signs : sequence of +1/-1, default=(1.0,)
        One entry per hinge: +1 adds ``max(0, .)`` (the surface bends up),
        -1 subtracts it.
    big_m : float, default=20.0
        Bound on the value of a hinge argument, in standardised units; it
        has to exceed the largest value the argument takes on the data.
    parameter_bound : float, default=10.0
        Bound on the absolute value of every parameter, in standardised units.
    time_limit : float, default=60.0
        Seconds the solver may use.

    Returns
    -------
    GlobalHingeFit
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    signs = np.asarray(signs, dtype=float).ravel()
    if not np.all(np.abs(signs) == 1.0):
        raise ValueError("signs must hold +1 or -1.")
    N, n = X.shape
    K, n1 = signs.size, n + 1
    Xs, mean, scale = standardise(X)
    Xe = add_intercept(Xs)
    y_mean, y_scale = float(y.mean()), float(y.std()) or 1.0
    t = (y - y_mean) / y_scale
    # Variables: linear (n1) | hinge planes (K*n1) | h (N*K) | z (N*K) | e (N).
    o_w, o_h = n1, n1 + K * n1
    o_z, o_e = o_h + N * K, o_h + 2 * N * K
    n_var = o_e + N
    cost = np.zeros(n_var)
    cost[o_e:] = 1.0
    rows: list[tuple[dict[int, float], float, float]] = []
    for i in range(N):
        for k in range(K):
            w = {o_w + k * n1 + j: float(Xe[i, j]) for j in range(n1)}
            h, z = o_h + i * K + k, o_z + i * K + k
            rows.append(({h: 1.0, **{c: -v for c, v in w.items()}}, 0.0, np.inf))  # h >= a
            rows.append(({h: 1.0, **{c: -v for c, v in w.items()}, z: big_m}, -np.inf, big_m))
            rows.append(({h: 1.0, z: -big_m}, -np.inf, 0.0))  # h <= M z
        fit = {j: float(Xe[i, j]) for j in range(n1)}
        for k in range(K):
            fit[o_h + i * K + k] = float(signs[k])
        rows.append(({**fit, o_e + i: -1.0}, -np.inf, float(t[i])))  # f - e <= y
        rows.append(({**fit, o_e + i: 1.0}, float(t[i]), np.inf))  # f + e >= y
    A = lil_matrix((len(rows), n_var))
    lower, upper = np.empty(len(rows)), np.empty(len(rows))
    for r, (entries, lo, hi) in enumerate(rows):
        for c, v in entries.items():
            A[r, c] = v
        lower[r], upper[r] = lo, hi
    lb = np.full(n_var, -parameter_bound)
    ub = np.full(n_var, parameter_bound)
    lb[o_h:o_z], ub[o_h:o_z] = 0.0, big_m
    lb[o_z:o_e], ub[o_z:o_e] = 0.0, 1.0
    lb[o_e:], ub[o_e:] = 0.0, np.inf
    integrality = np.zeros(n_var)
    integrality[o_z:o_e] = 1
    result = milp(
        cost,
        constraints=LinearConstraint(A.tocsr(), lower, upper),
        integrality=integrality,
        bounds=Bounds(lb, ub),
        options={"time_limit": time_limit},
    )
    if result.x is None:
        raise RuntimeError(f"The solver returned no solution: {result.message}")
    linear_s = result.x[:n1]
    hinges_s = result.x[o_w:o_h].reshape(K, n1)
    linear = planes_to_original(linear_s, mean, scale) * y_scale
    linear[-1] += y_mean
    hinges = planes_to_original(hinges_s, mean, scale) * y_scale
    out = GlobalHingeFit(linear, hinges, signs, 0.0, bool(result.status == 0), 0.0)
    sae = float(np.sum(np.abs(y - out.predict(X))))
    gap = float(getattr(result, "mip_gap", 0.0) or 0.0)
    return GlobalHingeFit(linear, hinges, signs, sae, bool(result.status == 0), gap)
