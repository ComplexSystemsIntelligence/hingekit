"""Exact analysis of piecewise-linear models.

A hinge model is linear inside each of a finite number of polyhedral regions.
Listing the regions turns questions about the model into questions about a
list: where it is largest, whether it ever decreases in an input, how steep it
can be.  For most model classes such questions are answered by sampling; here
they are answered exactly, with a linear programme per region where one is
needed.

The functions accept the trees and the sums of hinges of this package (and
any other object with ``hinges_`` and ``signs_``), and the generalised hinge
models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import linprog

from ._utils import FloatArray, add_intercept

__all__ = [
    "Region",
    "continuity_gaps",
    "extrema",
    "linear_regions",
    "lipschitz_constant",
    "region_ids",
    "region_table",
    "verify_monotone",
]


@dataclass(frozen=True)
class Region:
    """A polyhedron ``A @ x <= b`` on which the model is ``coef @ x + intercept``.

    ``label`` names the region: ``(leaf, side)`` in a tree, the activation
    pattern in a sum of hinges.  ``n_samples`` counts the samples of the data
    that was passed, or is -1.
    """

    A: FloatArray
    b: FloatArray
    coef: FloatArray
    intercept: float
    label: tuple[Any, ...]
    n_samples: int = -1

    def contains(self, X: ArrayLike, tol: float = 1e-9) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self.A.shape[0] == 0:
            return np.ones(X.shape[0], dtype=bool)
        return np.all(self.b + tol >= X @ self.A.T, axis=1)


def _box(bounds: ArrayLike | None, n: int) -> tuple[FloatArray, FloatArray] | None:
    if bounds is None:
        return None
    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (n, 2):
        raise ValueError(f"bounds must have shape ({n}, 2): one (low, high) row per input.")
    return bounds[:, 0], bounds[:, 1]


def _feasible(A: FloatArray, b: FloatArray, box: tuple[FloatArray, FloatArray] | None) -> bool:
    """Whether ``A x <= b`` has an interior point (inside the box, if given)."""
    n = A.shape[1]
    norms = np.linalg.norm(A, axis=1)
    keep = norms > 1e-12
    if np.any(~keep & (b < -1e-12)):
        return False
    A, b, norms = A[keep], b[keep], norms[keep]
    # Chebyshev centre: maximise the radius r of a ball inside the polyhedron.
    cost = np.zeros(n + 1)
    cost[-1] = -1.0
    A_ub = np.column_stack([A, norms])
    limits = [(None, None)] * n if box is None else list(zip(box[0], box[1], strict=True))
    result = linprog(cost, A_ub=A_ub, b_ub=b, bounds=[*limits, (0.0, 1.0)], method="highs")
    return bool(result.status == 0 and result.x[-1] > 1e-9)


def _tree_regions(model: Any) -> list[Region]:
    regions = []

    def walk(node: Any, rows: list[FloatArray]) -> None:
        d = node.hinge.theta[0] - node.hinge.theta[1]
        first = -d if node.hinge.kind == "max" else d  # plane 1 active:  first @ x_e <= 0
        if node.left is not None and node.right is not None:
            walk(node.left, [*rows, first])
            walk(node.right, [*rows, -first])
            return
        sides = [(0, first)] if node.hinge.is_linear else [(0, first), (1, -first)]
        for side, row in sides:
            stack = np.array([*rows, row]) if not node.hinge.is_linear else np.array(rows)
            stack = stack.reshape(-1, d.size)
            theta = node.hinge.theta[side]
            regions.append(
                Region(
                    stack[:, :-1], -stack[:, -1], theta[:-1], float(theta[-1]), (node.node_id, side)
                )
            )

    walk(model.tree_, [])
    return regions


def _additive_parts(model: Any) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Planes ``W`` and signs such that unit k is on where ``sign_k * W_k @ x_e > 0``."""
    W = np.asarray(model.hinges_, dtype=float)
    signs = np.asarray(model.signs_, dtype=float)
    linear = np.asarray(model.linear_, dtype=float)
    return W, signs, linear


def _additive_region(model: Any, pattern: np.ndarray) -> Region:
    W, signs, linear = _additive_parts(model)
    # on:  -(s w) x_e <= 0 ; off: (s w) x_e <= 0
    rows = np.where(pattern[:, None], -1.0, 1.0) * (signs[:, None] * W)
    if linear.ndim == 1:
        theta = linear + pattern.astype(float) @ W
    else:  # a classifier: the score of the last class against the first
        V = np.asarray(model.output_weights_, dtype=float)
        theta = (linear[-1] - linear[0]) + (pattern * (V[-1] - V[0])) @ W
    return Region(
        rows[:, :-1], -rows[:, -1], theta[:-1], float(theta[-1]), tuple(int(v) for v in pattern)
    )


def _ghh_region(model: Any, pattern: np.ndarray) -> Region:
    rows, theta = [], np.zeros(model.n_features_in_ + 1)
    for W, s, j in zip(model.pieces_, model.signs_, pattern, strict=True):
        theta = theta + W[j]
        for other in range(W.shape[0]):
            if other != j:
                rows.append(s * (W[other] - W[j]))  # s*W_other x <= s*W_j x
    stack = np.array(rows).reshape(-1, theta.size)
    return Region(
        stack[:, :-1], -stack[:, -1], theta[:-1], float(theta[-1]), tuple(int(v) for v in pattern)
    )


def linear_regions(
    model: Any,
    X: ArrayLike | None = None,
    *,
    bounds: ArrayLike | None = None,
    max_hinges: int = 14,
) -> list[Region]:
    """The polyhedral regions of a hinge model and the linear model in each.

    Parameters
    ----------
    model : fitted hinge model
        A tree lists the two sides of every leaf.  A sum of hinges or a
        generalised hinge model lists activation patterns.
    X : array-like, optional
        Data.  With it every region reports how many samples it holds, and
        for sums of hinges the regions that the data visit are listed.
    bounds : array-like of shape (n_features, 2), optional
        A box of interest.  For a sum of hinges with at most ``max_hinges``
        hinges, *all* regions that meet the box are then enumerated, whether
        the data visit them or not; regions outside the box are dropped for
        every model.
    max_hinges : int, default=14
        Limit for the exact enumeration.

    Returns
    -------
    list of Region
    """
    n = int(model.n_features_in_)
    box = _box(bounds, n)
    Xa = None if X is None else np.asarray(X, dtype=float)
    if hasattr(model, "tree_") and hasattr(model, "local_models"):
        regions = _tree_regions(model)
    elif hasattr(model, "hinges_"):
        W, signs, _ = _additive_parts(model)
        K = W.shape[0]
        if box is not None and max_hinges >= K:
            patterns: list[list[bool]] = [[]]
            for k in range(K):  # add one hyperplane at a time, keep the non-empty cells
                grown = []
                for p in patterns:
                    for on in (True, False):
                        trial = np.array([*p, on])
                        rows = np.where(trial[:, None], -1.0, 1.0) * (
                            signs[: k + 1, None] * W[: k + 1]
                        )
                        if _feasible(rows[:, :-1], -rows[:, -1], box):
                            grown.append([*p, on])
                patterns = grown
            found = np.array(patterns, dtype=bool).reshape(-1, K)
        elif Xa is not None:
            found = np.unique((add_intercept(Xa) @ W.T) * signs > 0, axis=0)
        else:
            raise ValueError(
                "A sum of hinges needs data X, or bounds with at most max_hinges hinges."
            )
        regions = [_additive_region(model, p) for p in found]
    elif hasattr(model, "pieces_"):
        if Xa is None:
            raise ValueError("A generalised hinge model needs data X to list its regions.")
        regions = [_ghh_region(model, p) for p in np.unique(model.active(Xa), axis=0)]
    elif hasattr(model, "separator_") and hasattr(model, "planes_"):
        S = np.asarray(model.separator_)
        regions = []
        for j in range(S.shape[0]):
            others = np.delete(np.arange(S.shape[0]), j)
            rows = S[others] - S[j]  # score_h(x) - score_j(x) <= 0
            regions.append(
                Region(
                    rows[:, :-1],
                    -rows[:, -1],
                    model.planes_[j, :-1].copy(),
                    float(model.planes_[j, -1]),
                    (j,),
                )
            )
    else:
        raise TypeError(f"{type(model).__name__} is not a model whose regions can be listed.")
    if box is not None:
        regions = [r for r in regions if _feasible(r.A, r.b, box)]
    if Xa is not None:
        regions = [
            Region(r.A, r.b, r.coef, r.intercept, r.label, int(r.contains(Xa).sum()))
            for r in regions
        ]
    return regions


def region_table(
    regions: list[Region], feature_names: list[str] | None = None
) -> list[dict[str, Any]]:
    """One record per region: label, number of samples, and the local model."""
    table = []
    for r in regions:
        names = feature_names or [f"x{j + 1}" for j in range(r.coef.size)]
        row: dict[str, Any] = {"region": r.label, "n_samples": r.n_samples}
        row.update({name: float(c) for name, c in zip(names, r.coef, strict=True)})
        row["intercept"] = r.intercept
        table.append(row)
    return table


def extrema(
    model: Any, bounds: ArrayLike, X: ArrayLike | None = None, *, max_hinges: int = 14
) -> dict[str, Any]:
    """Smallest and largest value of the model on a box, and where they are taken.

    One linear programme is solved per region.  The result is exact when the
    list of regions is complete: always for a tree, and for a sum of hinges
    with at most ``max_hinges`` hinges.  Otherwise the regions that ``X``
    visits are searched and ``exact`` is False.

    A tree may jump at a split.  The extremum is then that of the closed
    pieces: a value the tree takes on one side of the boundary and comes
    arbitrarily close to on the other.
    """
    n = int(model.n_features_in_)
    box = _box(bounds, n)
    assert box is not None
    regions = linear_regions(model, X, bounds=bounds, max_hinges=max_hinges)
    exact = hasattr(model, "tree_") or (
        hasattr(model, "hinges_") and np.asarray(model.hinges_).shape[0] <= max_hinges
    )
    limits = list(zip(box[0], box[1], strict=True))
    best: dict[str, Any] = {"min": np.inf, "max": -np.inf, "argmin": None, "argmax": None}
    for r in regions:
        for sense, key, arg in ((1.0, "min", "argmin"), (-1.0, "max", "argmax")):
            res = linprog(
                sense * r.coef,
                A_ub=r.A if r.A.shape[0] else None,
                b_ub=r.b if r.A.shape[0] else None,
                bounds=limits,
                method="highs",
            )
            if res.status != 0:
                continue
            value = float(r.coef @ res.x + r.intercept)
            if (key == "min" and value < best["min"]) or (key == "max" and value > best["max"]):
                best[key], best[arg] = value, res.x.copy()
    best["exact"] = bool(exact)
    best["n_regions"] = len(regions)
    return best


def lipschitz_constant(regions: list[Region], ord: float = 2) -> float:
    """Largest gradient norm over the regions.

    For a continuous model this is its Lipschitz constant on the union of the
    regions: no change of the inputs by one unit changes the output by more.
    """
    return float(max(np.linalg.norm(r.coef, ord=ord) for r in regions))


def continuity_gaps(model: Any, X: ArrayLike, *, eps: float = 1e-7) -> list[dict[str, Any]]:
    """Size of the jumps of a hinge tree across its splits.

    A tree is continuous inside a leaf and may step from one leaf to the next.
    For every split, the samples that reach it are moved onto the splitting
    hyperplane and the prediction is evaluated just on either side.

    Returns one record per internal node with the largest and the mean
    absolute jump; an empty list for a tree without splits.
    """
    X = np.asarray(X, dtype=float)
    out = []
    reach = {0: np.arange(X.shape[0])}
    for node in model.nodes_:
        idx = reach.pop(node.node_id, np.empty(0, dtype=int))
        if node.left is None or node.right is None:
            continue
        mask = node.hinge.first_plane_active(X[idx])
        reach[node.left.node_id], reach[node.right.node_id] = idx[mask], idx[~mask]
        d = node.hinge.theta[0] - node.hinge.theta[1]
        w, c = d[:-1], d[-1]
        norm2 = float(w @ w)
        if idx.size == 0 or norm2 == 0:
            continue
        P = X[idx] - np.outer((X[idx] @ w + c) / norm2, w)  # projections onto the split
        step = eps * w / np.sqrt(norm2)
        gap = np.abs(model.predict(P + step) - model.predict(P - step))
        out.append(
            {"node": node.node_id, "max_gap": float(gap.max()), "mean_gap": float(gap.mean())}
        )
    return out


def verify_monotone(
    model: Any,
    feature: int,
    *,
    increasing: bool = True,
    bounds: ArrayLike | None = None,
    X: ArrayLike | None = None,
    n_lines: int = 200,
    random_state: int | None = 0,
) -> dict[str, Any]:
    """Check whether a model is monotone in one input.

    Two checks are made.  *Local*: the coefficient of the input has the right
    sign in every region; this is exact for the regions listed (see
    :func:`linear_regions`).  *Global*: along ``n_lines`` random lines
    parallel to the axis of the input, inside ``bounds`` (or the range of
    ``X``), the prediction never moves the wrong way.  For a continuous model
    the local check implies the global one; a tree can pass the local check
    and still step down at a split.

    Returns
    -------
    dict with ``local`` (bool), ``worst_coefficient`` (float), ``global``
    (bool) and ``largest_violation`` (the largest wrong-way move seen).
    """
    sign = 1.0 if increasing else -1.0
    if bounds is None and X is None:
        raise ValueError("bounds or X is needed for the check.")
    regions = linear_regions(model, X, bounds=bounds)
    coefs = np.array([sign * r.coef[feature] for r in regions])
    if bounds is not None:
        low, high = np.asarray(bounds, dtype=float).T
    else:
        Xa = np.asarray(X, dtype=float)
        low, high = Xa.min(axis=0), Xa.max(axis=0)
    rng = np.random.default_rng(random_state)
    base = rng.uniform(low, high, size=(n_lines, low.size))
    grid = np.linspace(low[feature], high[feature], 201)
    worst = 0.0
    for point in base:
        line = np.tile(point, (grid.size, 1))
        line[:, feature] = grid
        moves = sign * np.diff(model.predict(line))
        worst = min(worst, float(moves.min()))
    scale = float(np.ptp(model.predict(base))) or 1.0
    return {
        "local": bool(np.all(coefs >= -1e-9)),
        "worst_coefficient": float(sign * coefs.min()),
        "global": bool(worst >= -1e-9 * scale),
        "largest_violation": float(-worst),
    }


def region_ids(model: Any, X: ArrayLike) -> np.ndarray:
    """A label of the linear region every sample falls into, as an array of ``str``.

    Samples with the same label share one local linear model.  A tree labels
    by leaf and side of the leaf's hinge, a sum of hinges and a generalised
    hinge model by the activation pattern; for any other model with
    ``local_models`` the rounded coefficients serve as the label.
    """
    X = np.asarray(X, dtype=float)
    if hasattr(model, "classes_") and hasattr(model, "tree_") and hasattr(model, "apply"):
        return np.array([f"n{int(j)}" for j in model.apply(X)])
    if hasattr(model, "tree_") and hasattr(model, "nodes_") and hasattr(model, "local_models"):
        leaf = model.apply(X)
        side = np.zeros(X.shape[0], dtype=int)
        for node_id in np.unique(leaf):
            idx = leaf == node_id
            hinge = model.nodes_[node_id].hinge
            if not hinge.is_linear:
                side[idx] = (~hinge.first_plane_active(X[idx])).astype(int)
        return np.array([f"{a}:{b}" for a, b in zip(leaf, side, strict=True)])
    if hasattr(model, "hinges_") or hasattr(model, "pieces_"):
        pattern = np.asarray(model.active(X)).astype(int)
        return np.array(
            [
                "".join(map(str, row)) if pattern.max(initial=0) < 10 else ",".join(map(str, row))
                for row in pattern
            ]
        )
    if hasattr(model, "classes_") and hasattr(model, "tree_") and hasattr(model, "apply"):
        return np.array([f"n{int(j)}" for j in model.apply(X)])
    if hasattr(model, "separator_") and hasattr(model, "apply"):
        return np.array([f"r{int(j)}" for j in model.apply(X)])
    coef, intercept = model.local_models(X)
    params = np.column_stack(
        [np.asarray(coef).reshape(X.shape[0], -1), np.asarray(intercept).reshape(X.shape[0], -1)]
    )
    _, inverse = np.unique(np.round(params, 9), axis=0, return_inverse=True)
    return np.array([f"r{int(i)}" for i in np.ravel(inverse)])
