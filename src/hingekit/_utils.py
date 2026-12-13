"""Small numerical helpers shared across the package."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

#: Guard against division by zero in membership updates and similarity ratios.
EPS = float(np.finfo(float).eps)


def check_integer(value: object, name: str) -> None:
    """Raise ``ValueError`` unless ``value`` is a whole number (and not a boolean)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}.")


def add_intercept(X: ArrayLike) -> FloatArray:
    """Append a column of ones, so that ``X_e @ theta`` includes the offset.

    The intercept is the *last* column, the convention used throughout the
    package.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-dimensional, got shape {X.shape}.")
    return np.hstack([X, np.ones((X.shape[0], 1))])


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Root mean squared error."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: {y_true.shape} and {y_pred.shape}.")
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def as_2d(X: ArrayLike, *, name: str = "X") -> FloatArray:
    """Return ``X`` as a float matrix, promoting a vector to a single column."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2:
        raise ValueError(f"{name} must be 1- or 2-dimensional, got shape {X.shape}.")
    return X


def least_squares_with_bias(B: FloatArray, y: FloatArray) -> tuple[FloatArray, float]:
    """Solve ``y ≈ B @ w + b`` in the least-squares sense; return ``(w, b)``."""
    design = add_intercept(B)
    sol, *_ = np.linalg.lstsq(design, y, rcond=None)
    return sol[:-1], float(sol[-1])


def standardise(X: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Centre and scale the columns of ``X``; constant columns keep scale 1."""
    mean, scale = X.mean(axis=0), X.std(axis=0)
    scale = np.where(scale > 1e-12 * np.maximum(np.abs(mean), 1.0), scale, 1.0)
    return (X - mean) / scale, mean, scale


def planes_to_original(theta: FloatArray, mean: FloatArray, scale: FloatArray) -> FloatArray:
    """Rewrite planes fitted on standardised inputs for the original inputs.

    ``theta`` holds one plane per row (``...``, n_features + 1), intercept last.
    """
    out = np.empty_like(np.asarray(theta, dtype=float))
    out[..., :-1] = theta[..., :-1] / scale
    out[..., -1] = theta[..., -1] - theta[..., :-1] @ (mean / scale)
    return out


def planes_to_standardised(theta: FloatArray, mean: FloatArray, scale: FloatArray) -> FloatArray:
    """Inverse of :func:`planes_to_original`."""
    out = np.empty_like(np.asarray(theta, dtype=float))
    out[..., :-1] = theta[..., :-1] * scale
    out[..., -1] = theta[..., -1] + theta[..., :-1] @ mean
    return out


def classical_mds(dissimilarity: ArrayLike, n_components: int = 2) -> tuple[FloatArray, float]:
    """Classical (Torgerson) scaling of a dissimilarity matrix.

    Returns the coordinates, shape ``(n_points, n_components)``, and the share
    of the structure the returned axes keep: the sum of their eigenvalues over
    the sum of all positive eigenvalues.
    """
    D = np.asarray(dissimilarity, dtype=float)
    n = D.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D**2) @ J
    values, vectors = np.linalg.eigh((B + B.T) / 2.0)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    positive = np.clip(values, 0.0, None)
    kept = positive[:n_components]
    coords = vectors[:, :n_components] * np.sqrt(kept)
    # A fixed sign for each axis makes the map reproducible.
    for j in range(coords.shape[1]):
        pivot = int(np.argmax(np.abs(coords[:, j])))
        if coords[pivot, j] < 0:
            coords[:, j] = -coords[:, j]
    total = float(positive.sum())
    return coords, float(kept.sum() / total) if total > 0 else 1.0
