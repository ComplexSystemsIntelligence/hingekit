"""Reading, ranking and simplifying hinge models.

The tools that were developed for making neural networks and support vector
models readable (Kenesei, Feil and Abonyi 2009; Kenesei and Abonyi 2012) rest
on three operations: rank the units by what they contribute, with orthogonal
least squares; measure how similar two units are; merge or remove the ones
that are not needed.  None of the three depends on the unit being a sigmoid
or a Gaussian.  Here they are applied to hinges.

* :func:`rank_hinges` orders the hinges of a sum by their error reduction
  ratio.
* :func:`prune_hinges` keeps the best ones and re-estimates the rest of the
  model.
* :func:`hinge_similarity` and :func:`merge_hinges` find and join hinges that
  switch on for the same samples.
* :func:`feature_importance` and :func:`local_sensitivity` summarise the local
  linear models of any estimator of the package.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ._utils import FloatArray, add_intercept
from .ols import OLSResult, forward_selection

__all__ = [
    "describe_additive",
    "feature_importance",
    "hinge_similarity",
    "local_sensitivity",
    "merge_hinges",
    "prune_hinges",
    "rank_hinges",
]


def _unit_outputs(model: Any, X: FloatArray) -> FloatArray:
    Z = add_intercept(X) @ np.asarray(model.hinges_).T
    signs = np.asarray(model.signs_)
    return signs * np.maximum(signs * Z, 0.0)


def rank_hinges(model: Any, X: ArrayLike, y: ArrayLike) -> OLSResult:
    """Rank the hinges of a sum of hinges by their error reduction ratio.

    The linear part of the model is taken out first: the outputs of the units
    and the target are both projected onto what a plane cannot explain.  The
    ratio of a hinge is then its share of the *nonlinear* variance of the
    target, given the hinges ranked before it.

    Returns
    -------
    OLSResult
        ``order`` lists the hinges, most important first; ``err`` their ratios.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    Xe = add_intercept(X)
    Q, _ = np.linalg.qr(Xe)
    units = _unit_outputs(model, X)
    units = units - Q @ (Q.T @ units)
    target = y - Q @ (Q.T @ y)
    return forward_selection(units, target)


def _refit_amplitudes(model: Any, X: FloatArray, y: FloatArray) -> Any:
    """Re-estimate the linear part and the amplitude of every hinge by least squares."""
    Xe = add_intercept(X)
    units = _unit_outputs(model, X)
    solution, *_ = np.linalg.lstsq(np.hstack([Xe, units]), y, rcond=None)
    amplitude = solution[Xe.shape[1] :]
    model.linear_ = solution[: Xe.shape[1]]
    flip = amplitude < 0
    model.signs_ = np.where(flip, -model.signs_, model.signs_)
    model.hinges_ = np.abs(amplitude)[:, None] * model.hinges_ * np.where(flip, -1.0, 1.0)[:, None]
    # a * s*max(0, s z) with a < 0 equals s'*max(0, s' z') for s' = -s, z' = -|a| z.
    residual = y - model.predict(X)
    model.cost_ = float(residual @ residual)
    return model


def prune_hinges(
    model: Any,
    X: ArrayLike,
    y: ArrayLike,
    *,
    n_keep: int | None = None,
    min_ratio: float | None = None,
) -> Any:
    """Keep the most important hinges and re-estimate the amplitudes.

    Parameters
    ----------
    model : fitted AdditiveHingeRegressor
    X, y : data the ranking and the re-estimation use
    n_keep : int, optional
        Number of hinges to keep.
    min_ratio : float, optional
        Keep the hinges whose error reduction ratio is at least this value.
        One of the two has to be given.

    Returns
    -------
    A copy of the model with fewer hinges; the positions of the kept hinges
    are unchanged, their amplitudes and the linear part are re-estimated.
    """
    if (n_keep is None) == (min_ratio is None):
        raise ValueError("Give exactly one of n_keep and min_ratio.")
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    ranking = rank_hinges(model, X, y)
    if n_keep is not None:
        keep = ranking.order[: int(n_keep)]
    else:
        keep = ranking.order[ranking.err >= float(min_ratio)]  # type: ignore[arg-type]
    keep = np.sort(keep)
    out = copy.deepcopy(model)
    out.hinges_ = np.asarray(model.hinges_)[keep].copy()
    out.signs_ = np.asarray(model.signs_)[keep].copy()
    if hasattr(out, "n_hinges"):
        out.n_hinges = int(keep.size)
    return _refit_amplitudes(out, X, y)


def hinge_similarity(model: Any, X: ArrayLike) -> FloatArray:
    """How alike the hinges of a model split the data, shape ``(n_hinges, n_hinges)``.

    A hinge divides the samples into the side on which it is active and the
    side on which it is not.  Two hinges are compared by the Jaccard index of
    their active sets, or of one active set and the other's inactive set,
    whichever is larger: two hinges along the same line are the same split,
    whichever way they face.  1 means the same split, values near 0 unrelated
    ones.
    """
    X = np.asarray(X, dtype=float)
    on = (add_intercept(X) @ np.asarray(model.hinges_).T) * np.asarray(model.signs_) > 0
    A = on.astype(float)
    B = 1.0 - A

    def jaccard(P: FloatArray, Q: FloatArray) -> FloatArray:
        inter = P.T @ Q
        union = P.sum(axis=0)[:, None] + Q.sum(axis=0)[None, :] - inter
        return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)

    S = np.maximum(jaccard(A, A), jaccard(A, B))
    np.fill_diagonal(S, 1.0)
    return np.maximum(S, S.T)


def merge_hinges(
    model: Any, X: ArrayLike, y: ArrayLike, *, threshold: float = 0.9
) -> tuple[Any, list[tuple[int, int, float]]]:
    """Join hinges that make nearly the same split.

    The most similar pair (see :func:`hinge_similarity`) is replaced by one
    hinge along the mean of their two hyperplanes, the amplitudes are
    re-estimated, and the search repeats until no pair is more similar than
    ``threshold``.  This is the merging of similar fuzzy sets, carried over
    from rule bases to hinges.

    Returns
    -------
    model : a copy with the merged hinges
    log : list of ``(i, j, similarity)`` for every merge, with the indices the
        hinges had at the time
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    out = copy.deepcopy(model)
    log = []
    while np.asarray(out.hinges_).shape[0] > 1:
        S = hinge_similarity(out, X)
        np.fill_diagonal(S, -1.0)
        i, j = np.unravel_index(int(np.argmax(S)), S.shape)
        if S[i, j] < threshold:
            break
        W = np.asarray(out.hinges_, dtype=float)
        s = np.asarray(out.signs_, dtype=float)
        # Unit normals of the two hyperplanes, turned to face the same way.
        a = s[i] * W[i] / (np.linalg.norm(W[i, :-1]) or 1.0)
        b = s[j] * W[j] / (np.linalg.norm(W[j, :-1]) or 1.0)
        if a[:-1] @ b[:-1] < 0:
            b = -b
        merged = (a + b) / 2.0
        keep = [k for k in range(W.shape[0]) if k not in (i, j)]
        out.hinges_ = np.vstack([W[keep], merged])
        out.signs_ = np.append(s[keep], 1.0)
        if hasattr(out, "n_hinges"):
            out.n_hinges = int(out.hinges_.shape[0])
        _refit_amplitudes(out, X, y)
        log.append((int(i), int(j), float(S[i, j])))
    return out, log


def local_sensitivity(model: Any, X: ArrayLike) -> dict[str, FloatArray]:
    """Summary of the local coefficients of a model over the samples ``X``.

    For every input: the mean, the smallest and the largest local coefficient
    and the share of samples at which it is positive.  An input whose
    coefficient changes sign has an effect that depends on the region.
    """
    coef, _ = model.local_models(np.asarray(X, dtype=float))
    coef = np.asarray(coef)
    if coef.ndim == 3:  # a classifier: the last class against the first
        coef = coef[:, -1, :] - coef[:, 0, :]
    return {
        "mean": coef.mean(axis=0),
        "min": coef.min(axis=0),
        "max": coef.max(axis=0),
        "share_positive": (coef > 0).mean(axis=0),
    }


def feature_importance(model: Any, X: ArrayLike) -> FloatArray:
    """Importance of every input, from the local linear models.

    The local coefficient of an input, times the spread of the input, is the
    change of the output that a typical change of the input causes there.
    The importance is the root mean square of that quantity over the samples,
    scaled to sum to 1.
    """
    X = np.asarray(X, dtype=float)
    coef, _ = model.local_models(X)
    coef = np.asarray(coef)
    if coef.ndim == 3:
        coef = coef[:, -1, :] - coef[:, 0, :]
    effect = np.sqrt(np.mean((coef * X.std(axis=0)) ** 2, axis=0))
    total = effect.sum()
    return effect / total if total > 0 else effect


def describe_additive(model: Any, feature_names: list[str] | None = None, digits: int = 3) -> str:
    """A sum of hinges as text: the plane, then one line per hinge."""
    n = int(model.n_features_in_)
    names = feature_names or [f"x{j + 1}" for j in range(n)]

    def plane(theta: FloatArray) -> str:
        terms = " ".join(
            f"{c:+.{digits}g}*{name}" for c, name in zip(theta[:-1], names, strict=True)
        )
        return f"{terms} {theta[-1]:+.{digits}g}"

    lines = [f"y = {plane(np.asarray(model.linear_))}"]
    for w, s in zip(np.asarray(model.hinges_), np.asarray(model.signs_), strict=True):
        lines.append(f"    + max(0, {plane(w)})" if s > 0 else f"    + min(0, {plane(w)})")
    return "\n".join(lines)
