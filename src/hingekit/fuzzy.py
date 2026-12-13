"""Fuzzy-set building blocks: membership functions, the i-or operator, similarity.

These are the pieces the rule-base methods share.  A hidden
sigmoid neuron decomposes into univariate sigmoid membership functions joined
by the *interactive-or* operator; a Gaussian-kernel support vector decomposes
into univariate Gaussian membership functions joined by the product.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import expit, logit

from ._utils import EPS, FloatArray

__all__ = [
    "FuzzyHingeModel",
    "gaussian_membership",
    "gaussian_similarity",
    "interactive_or",
    "interactive_or_reduce",
    "jaccard_similarity",
    "merge_similar_values",
    "sigmoid_membership",
]


def sigmoid_membership(x: ArrayLike, weight: ArrayLike, bias: ArrayLike) -> FloatArray:
    r"""Logistic membership function :math:`\mu(x) = 1 / (1 + e^{-(w x + b)})`."""
    return expit(np.asarray(weight, float) * np.asarray(x, float) + np.asarray(bias, float))


def gaussian_membership(x: ArrayLike, center: ArrayLike, sigma: ArrayLike) -> FloatArray:
    r"""Gaussian membership function :math:`\mu(x) = \exp(-(x-z)^2 / (2\sigma^2))`."""
    d = np.asarray(x, float) - np.asarray(center, float)
    return np.exp(-(d**2) / (2.0 * np.asarray(sigma, float) ** 2))


def interactive_or(a: ArrayLike, b: ArrayLike) -> FloatArray:
    r"""Interactive-or (i-or) of two membership degrees.

    .. math:: a \ast b = \frac{ab}{(1-a)(1-b) + ab}

    The operator is commutative and associative on the open unit interval and
    satisfies :math:`\sigma(u) \ast \sigma(v) = \sigma(u + v)` for the logistic
    function :math:`\sigma`, which is what lets a multivariate sigmoid neuron be
    written as a rule with univariate antecedents (Benítez et al., 1997).

    The undefined corner cases ``(0, 1)`` and ``(1, 0)`` return ``0.5``, the
    neutral element of the operator.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    num = a * b
    den = (1.0 - a) * (1.0 - b) + num
    return np.divide(num, den, out=np.full(np.broadcast(num, den).shape, 0.5), where=den > 0)


def interactive_or_reduce(values: ArrayLike, axis: int = -1) -> FloatArray:
    """Apply :func:`interactive_or` along ``axis``.

    Computed as the logistic function of the summed logits, which is the same
    quantity and accurate for memberships close to 0.

    A membership within rounding error of 1 has lost its logit: 1 - 1e-18 is
    stored as exactly 1.  Values are therefore clipped below 1, and the result
    is not exact once a membership saturates there (a logit above about 36).
    To combine saturated sigmoids exactly, add their arguments and apply the
    sigmoid once, as ``NeuralRuleBase.firing_strengths`` does.
    """
    values = np.clip(np.asarray(values, dtype=float), np.finfo(float).tiny, 1.0 - EPS)
    return expit(np.sum(logit(values), axis=axis))


def jaccard_similarity(a: ArrayLike, b: ArrayLike) -> float:
    r"""Set-theoretic similarity of two fuzzy sets sampled on a common grid.

    .. math:: S(A, B) = \frac{|A \cap B|}{|A \cup B|}
              = \frac{\sum_k \min(a_k, b_k)}{\sum_k \max(a_k, b_k)}

    Returns 1 for identical sets and 0 for sets with disjoint support.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} and {b.shape}.")
    union = float(np.maximum(a, b).sum())
    if union <= 0.0:
        return 1.0
    return float(np.minimum(a, b).sum() / union)


def gaussian_similarity(
    center_a: ArrayLike, sigma_a: ArrayLike, center_b: ArrayLike, sigma_b: ArrayLike
) -> FloatArray:
    r"""Distance-based similarity of two Gaussian fuzzy sets (Jin, 2000).

    .. math:: S(A, B) = \frac{1}{1 + \sqrt{(z_A - z_B)^2 + (\sigma_A - \sigma_B)^2}}
    """
    dz = np.asarray(center_a, float) - np.asarray(center_b, float)
    ds = np.asarray(sigma_a, float) - np.asarray(sigma_b, float)
    return 1.0 / (1.0 + np.sqrt(dz**2 + ds**2))


def merge_similar_values(values: ArrayLike, max_distance: float) -> FloatArray:
    """Merge values that lie within ``max_distance`` of each other.

    The closest pair of distinct values is replaced by its count-weighted mean,
    repeatedly, until every remaining pair is further apart than
    ``max_distance``.  The result has the shape of ``values`` with each entry
    replaced by the representative of its group.

    This is the rule-base simplification step for fuzzy sets that share a
    width: two Gaussian sets with equal ``sigma`` are similar exactly when
    their centers are close.
    """
    values = np.asarray(values, dtype=float)
    if max_distance < 0:
        raise ValueError("max_distance must be non-negative.")
    flat = values.ravel()
    uniq, inverse, counts = np.unique(flat, return_inverse=True, return_counts=True)
    reps = list(uniq)
    weights = list(counts.astype(float))
    groups = [[i] for i in range(len(uniq))]
    while len(reps) > 1:
        gaps = np.diff(reps)
        j = int(np.argmin(gaps))
        if gaps[j] > max_distance:
            break
        w = weights[j] + weights[j + 1]
        reps[j] = (reps[j] * weights[j] + reps[j + 1] * weights[j + 1]) / w
        weights[j] = w
        groups[j].extend(groups[j + 1])
        del reps[j + 1], weights[j + 1], groups[j + 1]
    mapping = np.empty(len(uniq))
    for rep, members in zip(reps, groups, strict=True):
        mapping[members] = rep
    return mapping[inverse].reshape(values.shape)


# --------------------------------------------------------------------------------------
# Hinge models as fuzzy rule bases
# --------------------------------------------------------------------------------------
class FuzzyHingeModel:
    """A hinge model read, and softened, as a Takagi-Sugeno fuzzy model.

    A hinge switches between two planes along a hyperplane ``d @ x_e = 0``.
    Replace the switch by a sigmoid of the distance to that hyperplane,

    .. math::

        \\mu(x) = \\sigma(\\beta \\, d^T x_e / s),

    and the hinge becomes two fuzzy rules, "IF x is on the positive side THEN
    plane 1" and "IF x is on the negative side THEN plane 2", with
    memberships :math:`\\mu` and :math:`1 - \\mu`.  For large sharpness
    :math:`\\beta` the rules reproduce the hinge; a finite value blends the two
    planes near the hyperplane.

    Three things follow, each of which carries a technique from sigmoid
    networks and kernel models over to hinge models.

    * **Univariate fuzzy sets.**  With the interactive-or operator ``*`` of
      Benítez, Castro and Requena (1997), :math:`\\sigma(u + v) = \\sigma(u) *
      \\sigma(v)`, the oblique condition factorises into one sigmoid set per
      input: "x1 is high * x2 is low".  The centres of the sets are chosen as
      a point *on* the hinge, the one closest to the centre of the data, so
      every set reads "above (or below) the value the hinge passes through".
    * **A continuous tree.**  A tree of hinges is a hierarchical rule base:
      the membership of a leaf piece is the product of the memberships along
      its path.  With finite sharpness the model no longer jumps at the
      splits, and the sharpness can be estimated from data
      (:meth:`fit_sharpness`).
    * **A map of the gates.**  Two gates are compared by the Jaccard index of
      their fuzzy sets, and the gates are placed on a plane by
      multidimensional scaling (:meth:`gate_map`).

    Build it with :meth:`from_tree` or :meth:`from_additive`.

    Attributes
    ----------
    gates : ndarray of shape (n_gates, n_features + 1)
        Hyperplanes ``d``; the positive side is ``d @ x_e >= 0``.
    scales : ndarray of shape (n_gates,)
        Spread of ``d @ x_e`` over the reference data; distances are divided
        by it, which makes the sharpness a number without unit.
    sharpness : float
    """

    def __init__(
        self,
        kind: str,
        gates: FloatArray,
        consequents: FloatArray,
        paths: list[list[tuple[int, bool]]],
        linear: FloatArray | None,
        reference: FloatArray,
        sharpness: float = 50.0,
    ) -> None:
        self.kind = kind
        self.gates = np.asarray(gates, dtype=float).reshape(-1, reference.shape[1] + 1)
        self.consequents = np.asarray(consequents, dtype=float)
        self.paths = paths
        self.linear = linear
        self.sharpness = float(sharpness)
        self.center_ = reference.mean(axis=0)
        self.spread_ = reference.std(axis=0)
        Xe = np.hstack([reference, np.ones((reference.shape[0], 1))])
        scales = (Xe @ self.gates.T).std(axis=0) if self.gates.size else np.ones(0)
        self.scales = np.where(scales > 0, scales, 1.0)
        self.n_features = reference.shape[1]

    # ------------------------------------------------------------ construction
    @classmethod
    def from_tree(cls, tree: Any, X: ArrayLike, sharpness: float = 50.0) -> FuzzyHingeModel:
        """Rule base of a :class:`~hingekit.HingingHyperplaneTree`.

        One gate per hinge of the tree and one rule per linear piece.
        """
        gates: list[FloatArray] = []
        consequents: list[FloatArray] = []
        paths: list[list[tuple[int, bool]]] = []

        def walk(node: Any, path: list[tuple[int, bool]]) -> None:
            d = node.hinge.theta[0] - node.hinge.theta[1]
            d = d if node.hinge.kind == "max" else -d  # positive side: plane 1 active
            if node.left is None or node.right is None:
                if node.hinge.is_linear:
                    consequents.append(node.hinge.theta[0])
                    paths.append(list(path))
                    return
                g = len(gates)
                gates.append(d)
                for side, positive in ((0, True), (1, False)):
                    consequents.append(node.hinge.theta[side])
                    paths.append([*path, (g, positive)])
                return
            g = len(gates)
            gates.append(d)
            walk(node.left, [*path, (g, True)])
            walk(node.right, [*path, (g, False)])

        walk(tree.tree_, [])
        X = np.asarray(X, dtype=float)
        return cls("tree", np.array(gates), np.array(consequents), paths, None, X, sharpness)

    @classmethod
    def from_additive(cls, model: Any, X: ArrayLike, sharpness: float = 50.0) -> FuzzyHingeModel:
        """Rule base of a sum of hinges: one gate and one rule per hinge.

        Rule ``k`` reads "IF x is on the active side of hinge k THEN add the
        plane ``w_k``"; the linear part of the model holds everywhere.
        """
        W = np.asarray(model.hinges_, dtype=float)
        s = np.asarray(model.signs_, dtype=float)
        X = np.asarray(X, dtype=float)
        paths = [[(k, True)] for k in range(W.shape[0])]
        return cls("additive", s[:, None] * W, W, paths, np.asarray(model.linear_), X, sharpness)

    # ---------------------------------------------------------------- memberships
    def gate_memberships(self, X: ArrayLike, sharpness: float | None = None) -> FloatArray:
        """Membership of every sample in the positive side of every gate."""
        X = np.asarray(X, dtype=float)
        beta = self.sharpness if sharpness is None else sharpness
        Z = (np.hstack([X, np.ones((X.shape[0], 1))]) @ self.gates.T) / self.scales
        if not np.isfinite(beta):  # the crisp model
            return (Z >= 0).astype(float)
        return 1.0 / (1.0 + np.exp(-np.clip(beta * Z, -700, 700)))

    def rule_memberships(self, X: ArrayLike, sharpness: float | None = None) -> FloatArray:
        """Degree to which every rule applies, shape ``(n_samples, n_rules)``.

        For a tree the degrees of the rules sum to one at every sample.
        """
        G = self.gate_memberships(X, sharpness)
        out = np.ones((G.shape[0], len(self.paths)))
        for r, path in enumerate(self.paths):
            for g, positive in path:
                out[:, r] *= G[:, g] if positive else 1.0 - G[:, g]
        return out

    def predict(self, X: ArrayLike, sharpness: float | None = None) -> FloatArray:
        """Output of the rule base."""
        coef, intercept = self.local_models(X, sharpness)
        return np.einsum("ij,ij->i", coef, np.asarray(X, dtype=float)) + intercept

    def local_models(
        self, X: ArrayLike, sharpness: float | None = None
    ) -> tuple[FloatArray, FloatArray]:
        """The blend of the consequents at each sample.

        This is the linear parameter-varying reading of a fuzzy model: the
        local model is the membership-weighted mean of the planes, and
        ``predict`` evaluates it at the sample.
        """
        M = self.rule_memberships(X, sharpness)
        params = M @ self.consequents
        if self.linear is not None:
            params = params + self.linear
        return params[:, :-1], params[:, -1]

    # ------------------------------------------------------------------- tuning
    def fit_sharpness(
        self, X: ArrayLike, y: ArrayLike, bounds: tuple[float, float] = (0.5, 500.0)
    ) -> FuzzyHingeModel:
        """Choose the sharpness that minimises the squared error on ``(X, y)``.

        A value at the upper bound says that the crisp model is the better
        one for these data; a moderate value says that blending the local
        models across the splits helps.
        """
        from scipy.optimize import minimize_scalar

        y = np.asarray(y, dtype=float).ravel()

        def cost(log_beta: float) -> float:
            return float(np.sum((self.predict(X, float(np.exp(log_beta))) - y) ** 2))

        grid = np.linspace(np.log(bounds[0]), np.log(bounds[1]), 13)
        values = [cost(v) for v in grid]
        j = int(np.argmin(values))
        lo, hi = grid[max(j - 1, 0)], grid[min(j + 1, grid.size - 1)]
        result = minimize_scalar(cost, bounds=(lo, hi), method="bounded")
        best = result.x if result.fun <= values[j] else grid[j]
        self.sharpness = float(np.exp(best))
        return self

    def refit_consequents(self, X: ArrayLike, y: ArrayLike, ridge: float = 1e-8) -> FuzzyHingeModel:
        """Re-estimate the planes of the rules for the current sharpness.

        With the memberships fixed the model is linear in the consequents, and
        they are estimated together by least squares, as in a Takagi-Sugeno
        model.
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        Xe = np.hstack([X, np.ones((X.shape[0], 1))])
        M = self.rule_memberships(X)
        blocks = [M[:, [r]] * Xe for r in range(M.shape[1])]
        if self.linear is not None:
            blocks.append(Xe)
        D = np.hstack(blocks)
        solution = np.linalg.solve(D.T @ D + ridge * np.eye(D.shape[1]), D.T @ y)
        n1 = Xe.shape[1]
        self.consequents = solution[: M.shape[1] * n1].reshape(M.shape[1], n1)
        if self.linear is not None:
            self.linear = solution[M.shape[1] * n1 :]
        return self

    # ----------------------------------------------------------------- reading
    def univariate_sets(self, gate: int) -> list[dict[str, Any]]:
        """The fuzzy sets, one per input, that a gate factorises into.

        The gate ``d @ x_e`` is rewritten as ``sum_i d_i (x_i - p_i)``, where
        ``p`` is the point of the hinge closest to the centre of the data.
        Input ``i`` then contributes the set ``sigma(beta d_i (x_i - p_i) /
        s)``, and the membership of the gate is the interactive-or of the
        sets.  Each record holds the input, the centre ``p_i``, whether the
        set means "high" or "low", its slope and its relevance: the share of
        the input in the spread of the gate.
        """
        d = self.gates[gate]
        w, c = d[:-1], d[-1]
        norm2 = float(w @ w)
        point = self.center_ - ((self.center_ @ w + c) / norm2) * w if norm2 > 0 else self.center_
        weight = np.abs(w) * self.spread_
        total = float(weight.sum()) or 1.0
        return [
            {
                "feature": i,
                "center": float(point[i]),
                "label": "high" if w[i] > 0 else "low",
                "slope": float(self.sharpness * w[i] / self.scales[gate]),
                "relevance": float(weight[i] / total),
            }
            for i in range(self.n_features)
        ]

    def set_memberships(self, gate: int, X: ArrayLike) -> FloatArray:
        """Membership of the samples in the univariate sets of a gate, ``(n, n_features)``."""
        X = np.asarray(X, dtype=float)
        sets = self.univariate_sets(gate)
        centers = np.array([s["center"] for s in sets])
        slopes = np.array([s["slope"] for s in sets])
        return 1.0 / (1.0 + np.exp(-np.clip(slopes * (X - centers), -700, 700)))

    def rules(
        self, feature_names: list[str] | None = None, *, min_relevance: float = 0.1, digits: int = 3
    ) -> list[str]:
        """The rule base as text.

        An oblique gate is written through its univariate sets, joined by
        ``*`` (the interactive-or); inputs with a relevance below
        ``min_relevance`` are left out of the text, not out of the model.
        """
        names = feature_names or [f"x{j + 1}" for j in range(self.n_features)]

        def gate_text(g: int, positive: bool) -> str:
            parts = []
            for s in self.univariate_sets(g):
                if s["relevance"] < min_relevance:
                    continue
                high = (s["label"] == "high") == positive
                parts.append(
                    f"{names[s['feature']]} is {'high' if high else 'low'} "
                    f"({'>' if high else '<'} {s['center']:.{digits}g})"
                )
            return (
                "(" + " * ".join(parts) + ")"
                if len(parts) > 1
                else (parts[0] if parts else "always")
            )

        def plane(theta: FloatArray) -> str:
            terms = " ".join(f"{a:+.{digits}g}*{n}" for a, n in zip(theta[:-1], names, strict=True))
            return f"{terms} {theta[-1]:+.{digits}g}"

        out = []
        if self.linear is not None:
            out.append(f"R0: ALWAYS y = {plane(self.linear)}")
        for r, (path, theta) in enumerate(zip(self.paths, self.consequents, strict=True), start=1):
            condition = " AND ".join(gate_text(g, positive) for g, positive in path) or "ALWAYS"
            verb = "THEN y +=" if self.kind == "additive" else "THEN y ="
            out.append(f"R{r}: IF {condition} {verb} {plane(theta)}")
        return out

    # ------------------------------------------------------------ gate analysis
    def gate_similarity(self, X: ArrayLike, sharpness: float | None = None) -> FloatArray:
        """Jaccard similarity of the gates as fuzzy sets over the samples ``X``.

        A gate and its mirror image make the same split, so each pair is
        compared both ways and the larger value is kept.
        """
        G = self.gate_memberships(X, sharpness)
        n = G.shape[1]
        S = np.eye(n)
        for a in range(n):
            for b in range(a + 1, n):
                same = jaccard_similarity(G[:, a], G[:, b])
                mirrored = jaccard_similarity(G[:, a], 1.0 - G[:, b])
                S[a, b] = S[b, a] = max(same, mirrored)
        return S

    def gate_map(self, X: ArrayLike, n_components: int = 2) -> tuple[FloatArray, float]:
        """Coordinates that place similar gates close together.

        Returns the coordinates and the share of the structure of the
        similarity matrix that the axes keep (see
        :func:`hingekit._utils.classical_mds`).
        """
        from ._utils import classical_mds

        return classical_mds(1.0 - self.gate_similarity(X), n_components)
