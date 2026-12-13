"""How large should the model be?  Pruning, information criteria and cross-validation.

A hinge tree is grown greedily and is usually larger than the data support.
:func:`pruning_path` computes the nested sequence of subtrees of cost-complexity
pruning (Breiman et al., 1984) with the hinge of every inner node as the model
of the collapsed node, and :func:`prune_tree` cuts the tree back to a member of
that sequence, chosen by a penalty, a number of leaves or validation data.
:func:`information_criteria` scores any fitted model by AIC, BIC and GCV, and
:func:`select_size` compares model sizes by cross-validation with the
one-standard-error rule.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from sklearn.model_selection import KFold

from ._utils import FloatArray, rmse

__all__ = [
    "information_criteria",
    "n_parameters",
    "prune_tree",
    "pruning_path",
    "select_size",
]


def _leaves(node: Any) -> list[Any]:
    if node.left is None:
        return [node]
    return _leaves(node.left) + _leaves(node.right)


def _inner(node: Any) -> list[Any]:
    if node.left is None:
        return []
    return [node, *_inner(node.left), *_inner(node.right)]


def _renumber(tree: Any) -> None:
    """Give the nodes of a pruned tree consecutive ids and refresh the fitted attributes."""
    nodes: list[Any] = []
    queue, depth = [tree.tree_], 0
    while queue:
        node = queue.pop(0)
        node.node_id = len(nodes)
        nodes.append(node)
        depth = max(depth, node.depth)
        if node.left is not None:
            queue += [node.left, node.right]
    tree.nodes_ = nodes
    tree.n_nodes_ = len(nodes)
    tree.leaves_ = [n for n in nodes if n.left is None]
    tree.n_leaves_ = len(tree.leaves_)
    tree.depth_ = depth


def _weakest_link_sequence(tree: Any) -> list[tuple[float, Any]]:
    """Nested subtrees ``[(alpha, tree), ...]`` from the full tree down to the root."""
    current = copy.deepcopy(tree)
    sequence = [(0.0, copy.deepcopy(current))]
    while current.tree_.left is not None:
        best_g, best_node = np.inf, None
        for node in _inner(current.tree_):
            below = _leaves(node)
            g = (node.sse - sum(leaf.sse for leaf in below)) / (len(below) - 1)
            if g < best_g:
                best_g, best_node = g, node
        assert best_node is not None
        best_node.left = best_node.right = None
        _renumber(current)
        sequence.append((max(float(best_g), 0.0), copy.deepcopy(current)))
    return sequence


def pruning_path(
    tree: Any, X: ArrayLike | None = None, y: ArrayLike | None = None
) -> list[dict[str, Any]]:
    """The cost-complexity pruning sequence of a fitted hinge tree.

    Collapsing an inner node replaces the subtree below it with the hinge that
    was fitted at the node.  At every step the node whose collapse costs the
    least training error per removed leaf is collapsed (weakest-link pruning).

    Parameters
    ----------
    tree : fitted HingingHyperplaneTree
    X, y : array-like, optional
        Validation data; with it every row reports the validation RMSE.

    Returns
    -------
    list of dict
        One row per subtree, from the full tree to the single hinge, with the
        keys ``alpha`` (penalty per leaf at which the subtree becomes optimal),
        ``n_leaves``, ``train_sse`` and, with data, ``rmse``.
    """
    rows = []
    for alpha, sub in _weakest_link_sequence(tree):
        row: dict[str, Any] = {
            "alpha": alpha,
            "n_leaves": int(sub.n_leaves_),
            "train_sse": float(sum(leaf.sse for leaf in _leaves(sub.tree_))),
        }
        if X is not None and y is not None:
            row["rmse"] = rmse(np.asarray(y, dtype=float), sub.predict(X))
        rows.append(row)
    return rows


def prune_tree(
    tree: Any,
    *,
    alpha: float | None = None,
    n_leaves: int | None = None,
    X_val: ArrayLike | None = None,
    y_val: ArrayLike | None = None,
    one_se: bool = False,
) -> Any:
    """Cut a hinge tree back to a member of its pruning sequence.

    Exactly one way of choosing has to be given: a penalty ``alpha`` per leaf
    (the largest subtree whose ``alpha`` does not exceed it is returned), a
    number of leaves (the largest subtree with at most that many), or
    validation data (the subtree with the smallest validation error; with
    ``one_se=True`` the smallest subtree within one standard error of it).

    Returns
    -------
    HingingHyperplaneTree
        A pruned copy; the original tree is not changed.
    """
    given = sum(v is not None for v in (alpha, n_leaves)) + int(X_val is not None)
    if given != 1:
        raise ValueError("Give exactly one of alpha, n_leaves, or validation data.")
    sequence = _weakest_link_sequence(tree)
    if alpha is not None:
        return [sub for a, sub in sequence if a <= alpha][-1]
    if n_leaves is not None:
        if n_leaves < 1:
            raise ValueError("n_leaves must be at least 1.")
        return next(sub for _, sub in sequence if sub.n_leaves_ <= n_leaves)
    if y_val is None:
        raise ValueError("y_val is needed with X_val.")
    yv = np.asarray(y_val, dtype=float)
    squared = [(yv - sub.predict(X_val)) ** 2 for _, sub in sequence]
    mse = np.array([s.mean() for s in squared])
    best = int(np.argmin(mse))
    if one_se:
        limit = mse[best] + squared[best].std(ddof=1) / np.sqrt(yv.size)
        best = max(i for i in range(len(sequence)) if mse[i] <= limit)
    return sequence[best][1]


def n_parameters(model: Any) -> int:
    """Number of free parameters of a fitted hinge model.

    A plane in ``d`` inputs counts ``d + 1``.  A tree counts the planes of its
    leaves and one boundary per inner node; a sum of ``K`` hinges counts
    ``K + 1`` planes; a generalised hinge model counts its pieces; an adaptive
    or EHH model counts its coefficients and the knots they use.
    """
    d1 = int(model.n_features_in_) + 1
    if hasattr(model, "tree_") and hasattr(model, "nodes_"):
        total = 0
        for node in model.nodes_:
            if node.left is None:
                total += d1 * (1 if node.hinge.is_linear else 2)
            else:
                total += d1
        return total
    if hasattr(model, "hinges_") and hasattr(model, "linear_"):
        return d1 * (np.asarray(model.hinges_).shape[0] + 1)
    if hasattr(model, "pieces_"):
        return d1 * sum(np.asarray(p).shape[0] for p in model.pieces_)
    if hasattr(model, "basis_"):
        return len(model.coef_) + sum(b.degree for b in model.basis_)
    if hasattr(model, "nodes_") and hasattr(model, "coef_"):
        return 1 + len(model.coef_) + sum(len(node) for node in model.nodes_)
    if hasattr(model, "planes_"):
        return 2 * d1 * np.asarray(model.planes_).shape[0]
    raise TypeError(f"The parameters of {type(model).__name__} cannot be counted.")


def information_criteria(model: Any, X: ArrayLike, y: ArrayLike) -> dict[str, float]:
    """AIC, BIC and GCV of a fitted model on the data it was fitted to.

    With ``n`` samples, ``p`` parameters and the residual sum of squares
    ``SSE``: ``AIC = n ln(SSE/n) + 2p``, ``BIC = n ln(SSE/n) + p ln n`` and
    ``GCV = (SSE/n) / (1 - p/n)^2``.  Smaller is better for all three; only
    differences between models fitted to the same data are meaningful.
    """
    yv = np.asarray(y, dtype=float)
    n = yv.size
    sse = float(np.sum((yv - model.predict(X)) ** 2))
    p = n_parameters(model)
    log_term = n * np.log(max(sse, 1e-300) / n)
    gcv = (sse / n) / (1.0 - p / n) ** 2 if p < n else float("inf")
    return {
        "n_parameters": float(p),
        "rmse": float(np.sqrt(sse / n)),
        "aic": float(log_term + 2 * p),
        "bic": float(log_term + p * np.log(n)),
        "gcv": float(gcv),
    }


def select_size(
    make_estimator: Callable[[Any], Any],
    X: ArrayLike,
    y: ArrayLike,
    sizes: Sequence[Any],
    *,
    cv: int = 5,
    random_state: int | None = 0,
) -> dict[str, Any]:
    """Compare model sizes by cross-validation.

    Parameters
    ----------
    make_estimator : callable
        ``make_estimator(size)`` returns an unfitted estimator of that size,
        for example ``lambda k: AdditiveHingeRegressor(k, random_state=0)``.
    sizes : sequence
        The sizes to compare, ordered from the smallest model to the largest.
    cv : int, default=5
        Number of folds.

    Returns
    -------
    dict
        ``sizes``, ``mean`` and ``std`` (RMSE over the folds), ``best`` (the
        size with the smallest mean) and ``best_one_se`` (the smallest size
        whose mean is within one standard error of the best).
    """
    Xa, ya = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    folds = list(KFold(cv, shuffle=True, random_state=random_state).split(Xa))
    scores = np.empty((len(sizes), cv))
    for i, size in enumerate(sizes):
        for j, (train, test) in enumerate(folds):
            model = make_estimator(size).fit(Xa[train], ya[train])
            scores[i, j] = rmse(ya[test], model.predict(Xa[test]))
    mean: FloatArray = scores.mean(axis=1)
    std: FloatArray = scores.std(axis=1, ddof=1)
    best = int(np.argmin(mean))
    limit = mean[best] + std[best] / np.sqrt(cv)
    one_se = min(i for i in range(len(sizes)) if mean[i] <= limit)
    return {
        "sizes": list(sizes),
        "mean": mean,
        "std": std,
        "best": sizes[best],
        "best_one_se": sizes[one_se],
    }
