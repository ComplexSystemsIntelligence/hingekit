"""Orthogonal least squares (OLS) for ranking and selecting regressors.

For a model that is linear in its parameters, ``y = P @ theta + e``, OLS
orthogonalises the columns of ``P`` so that the share of the output energy
explained by each column can be read off individually.  That share is the
*error reduction ratio* (ERR); ordering by it ranks hidden neurons or fuzzy
rules by importance (Chen, Billings and Luo, 1989).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ._utils import FloatArray

__all__ = ["OLSResult", "error_reduction_ratios", "forward_selection"]


@dataclass(frozen=True)
class OLSResult:
    """Outcome of an OLS forward selection.

    Attributes
    ----------
    order : ndarray of int
        Column indices of the regressor matrix, most important first.
    err : ndarray of float
        Error reduction ratio of each selected column, aligned with ``order``.
    """

    order: np.ndarray
    err: FloatArray

    @property
    def cumulative(self) -> FloatArray:
        """Cumulative explained share of the output energy."""
        return np.cumsum(self.err)


def _prepare(P: ArrayLike, y: ArrayLike, center: bool) -> tuple[FloatArray, FloatArray]:
    P = np.asarray(P, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    if P.ndim != 2:
        raise ValueError(f"P must be 2-dimensional, got shape {P.shape}.")
    if P.shape[0] != y.shape[0]:
        raise ValueError(f"P has {P.shape[0]} rows but y has {y.shape[0]} entries.")
    if center:
        P = P - P.mean(axis=0)
        y = y - y.mean()
    return P, y


def error_reduction_ratios(P: ArrayLike, y: ArrayLike, *, center: bool = False) -> FloatArray:
    r"""Error reduction ratio of every column, orthogonalised in the given order.

    With the decomposition :math:`P = W A` (:math:`W` orthogonal columns,
    :math:`A` unit upper triangular) and :math:`g = (W^T W)^{-1} W^T y`,

    .. math:: \varrho_i = \frac{g_i^2\, w_i^T w_i}{y^T y}.

    The values depend on the column order, because each column is credited only
    with what the columns before it left unexplained.  Use
    :func:`forward_selection` for an order-independent ranking.

    Parameters
    ----------
    P : array-like of shape (n_samples, n_regressors)
    y : array-like of shape (n_samples,)
    center : bool, default=False
        Remove the mean of ``y`` and of every column first, so that the ratios
        measure explained *variance* and a constant term is not rewarded.
    """
    P, y = _prepare(P, y, center)
    energy = float(y @ y)
    if energy == 0.0:
        return np.zeros(P.shape[1])
    Q, R = np.linalg.qr(P, mode="reduced")
    err = (Q.T @ y) ** 2 / energy
    # A (near-)zero diagonal of R marks a column that adds nothing new.
    dependent = np.abs(np.diag(R)) <= 1e-10 * max(1.0, float(np.abs(R).max(initial=0.0)))
    err[dependent] = 0.0
    return err


def forward_selection(
    P: ArrayLike,
    y: ArrayLike,
    n_select: int | None = None,
    *,
    center: bool = False,
    tol: float = 1e-10,
) -> OLSResult:
    """Rank regressors by greedy forward OLS.

    At every step the column with the largest error reduction ratio, given the
    columns already chosen, is selected and the remaining columns are
    orthogonalised against it (modified Gram-Schmidt).

    Parameters
    ----------
    P : array-like of shape (n_samples, n_regressors)
    y : array-like of shape (n_samples,)
    n_select : int, optional
        Number of regressors to select.  All of them by default; fewer are
        returned when the remaining columns are linearly dependent on the
        selected ones.
    center : bool, default=False
        Remove the means first (see :func:`error_reduction_ratios`).
    tol : float, default=1e-10
        A column whose remaining squared norm falls below ``tol`` times its
        original squared norm is treated as dependent and skipped.
    """
    P, y = _prepare(P, y, center)
    n_regressors = P.shape[1]
    n_select = n_regressors if n_select is None else int(n_select)
    if not 0 <= n_select <= n_regressors:
        raise ValueError(f"n_select must be between 0 and {n_regressors}, got {n_select}.")

    energy = float(y @ y)
    residual = P.copy()
    original_norms = np.einsum("ij,ij->j", P, P)
    available = np.ones(n_regressors, dtype=bool)
    order: list[int] = []
    errs: list[float] = []

    for _ in range(n_select):
        norms = np.einsum("ij,ij->j", residual, residual)
        usable = available & (norms > tol * np.maximum(original_norms, tol))
        if not usable.any() or energy == 0.0:
            break
        scores = np.zeros(n_regressors)
        scores[usable] = (residual[:, usable].T @ y) ** 2 / (norms[usable] * energy)
        best = int(np.argmax(np.where(usable, scores, -np.inf)))
        order.append(best)
        errs.append(float(scores[best]))
        available[best] = False
        q = residual[:, best] / np.sqrt(norms[best])
        residual -= np.outer(q, q @ residual)

    return OLSResult(order=np.asarray(order, dtype=int), err=np.asarray(errs, dtype=float))
