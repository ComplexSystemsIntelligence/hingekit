"""Builders for linear constraints on the local models of a hinge.

Prior knowledge about a process is often a statement about its local linear
models: an input can only raise the output, a gain lies in a known range, the
dynamics are the same in every operating region.  Each of these is a linear
condition on the parameters of a plane, so it can be imposed exactly while the
hinge is identified.

A hinge has two planes.  With ``n`` features the stacked parameter vector is ::

    theta = [a_1, ..., a_n, c,  a'_1, ..., a'_n, c']

The functions below return ``(A, b)`` pairs in this layout, ready for the
``constraints`` argument (``A @ theta <= b``) or the ``equality_constraints``
argument (``A @ theta == b``) of :func:`hingekit.fit_hinge` and
:class:`hingekit.HingingHyperplaneTree`.  A tree applies them at every node, so
every local model of the fitted tree satisfies them.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ._utils import FloatArray

__all__ = [
    "coefficient_bounds",
    "combine",
    "gain_bounds",
    "monotone",
    "shared_coefficients",
]

Constraint = tuple[FloatArray, FloatArray]


def _check_bounds(lower: float | None, upper: float | None) -> None:
    if lower is None and upper is None:
        raise ValueError("Give at least one of lower and upper.")
    for name, bound in (("lower", lower), ("upper", upper)):
        if bound is not None and not np.isfinite(bound):
            raise ValueError(f"{name} must be a finite number or None, got {bound}.")
    if lower is not None and upper is not None and lower > upper:
        raise ValueError(f"lower ({lower}) must not exceed upper ({upper}).")


def _check_feature(n_features: int, feature: int) -> None:
    if n_features < 1:
        raise ValueError(f"n_features must be positive, got {n_features}.")
    if not 0 <= feature < n_features:
        raise ValueError(f"feature must lie in [0, {n_features}), got {feature}.")


def _both_planes(row: FloatArray, bound: float) -> Constraint:
    """Apply ``row @ plane <= bound`` to each of the two planes."""
    width = row.shape[0]
    A = np.zeros((2, 2 * width))
    A[0, :width] = row
    A[1, width:] = row
    return A, np.full(2, float(bound))


def combine(*constraints: Constraint) -> Constraint:
    """Stack several ``(A, b)`` pairs of the same kind into one."""
    if not constraints:
        raise ValueError("combine needs at least one constraint.")
    A = np.vstack([np.atleast_2d(np.asarray(a, dtype=float)) for a, _ in constraints])
    b = np.concatenate([np.atleast_1d(np.asarray(b, dtype=float)) for _, b in constraints])
    return A, b


def coefficient_bounds(
    n_features: int, feature: int, *, lower: float | None = None, upper: float | None = None
) -> Constraint:
    """Keep the coefficient of one feature within ``[lower, upper]`` in both planes.

    Parameters
    ----------
    n_features : int
        Number of features of the model.
    feature : int
        Column index of the feature.
    lower, upper : float, optional
        Bounds on the coefficient; at least one is required.

    Returns
    -------
    (A, b) for the ``constraints`` argument.
    """
    _check_feature(n_features, feature)
    _check_bounds(lower, upper)
    row = np.zeros(n_features + 1)
    row[feature] = 1.0
    parts = []
    if upper is not None:
        parts.append(_both_planes(row, upper))
    if lower is not None:
        parts.append(_both_planes(-row, -lower))
    return combine(*parts)


def monotone(n_features: int, feature: int, *, increasing: bool = True) -> Constraint:
    """Make the model non-decreasing (or non-increasing) in one feature.

    Returns
    -------
    (A, b) for the ``constraints`` argument.
    """
    if increasing:
        return coefficient_bounds(n_features, feature, lower=0.0)
    return coefficient_bounds(n_features, feature, upper=0.0)


def shared_coefficients(n_features: int, features: Iterable[int]) -> Constraint:
    """Give both planes the same coefficients for the listed features.

    The two local models of a hinge then differ only in the remaining
    features and in the intercept.  With the lagged outputs of a NARX model
    this gives every operating region the same dynamics, a Hammerstein-type
    structure in which only the effect of the input changes.

    Returns
    -------
    (A, b) for the ``equality_constraints`` argument.
    """
    features = list(features)
    if not features:
        raise ValueError("features must not be empty.")
    width = n_features + 1
    A = np.zeros((len(features), 2 * width))
    for row, feature in enumerate(features):
        _check_feature(n_features, feature)
        A[row, feature] = 1.0
        A[row, width + feature] = -1.0
    return A, np.zeros(len(features))


def gain_bounds(
    n_y: int,
    n_u: int,
    *,
    lower: float | None = None,
    upper: float | None = None,
    margin: float = 1e-3,
) -> Constraint:
    r"""Bound the steady-state gain of every local model of a NARX model.

    The regressors are laid out as by :func:`hingekit.narx_regressors`:
    ``n_y`` past outputs followed by ``n_u`` past inputs.  A plane
    :math:`y(k) = \sum_i a_i y(k-i) + \sum_j b_j u(k-d-j+1) + c` has the
    steady-state gain :math:`K = \sum_j b_j / (1 - \sum_i a_i)`.  For
    :math:`\sum_i a_i < 1` the conditions :math:`K \le K_{max}` and
    :math:`K \ge K_{min}` are linear in the parameters, which is how they are
    imposed here; :math:`\sum_i a_i \le 1 - \text{margin}` is added so that the
    assumption holds.

    Parameters
    ----------
    n_y, n_u : int
        Numbers of past outputs and past inputs among the regressors.
    lower, upper : float, optional
        Bounds on the gain; at least one is required.
    margin : float, default=1e-3
        Distance kept between the sum of the output coefficients and 1.

    Returns
    -------
    (A, b) for the ``constraints`` argument.
    """
    if n_y < 1 or n_u < 1:
        raise ValueError("gain_bounds needs at least one past output and one past input.")
    _check_bounds(lower, upper)
    if not 0.0 < margin < 1.0:
        raise ValueError(f"margin must lie in (0, 1), got {margin}.")
    outputs = np.zeros(n_y + n_u + 1)
    outputs[:n_y] = 1.0
    inputs = np.zeros(n_y + n_u + 1)
    inputs[n_y : n_y + n_u] = 1.0
    parts = [_both_planes(outputs, 1.0 - margin)]
    if upper is not None:
        parts.append(_both_planes(inputs + upper * outputs, upper))
    if lower is not None:
        parts.append(_both_planes(-inputs - lower * outputs, -lower))
    return combine(*parts)
