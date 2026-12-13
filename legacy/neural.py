"""Fuzzy rule-base interpretation of sigmoid neural networks.

A feed-forward network with one hidden layer of logistic units and a linear
output is equal to a fuzzy additive system: every hidden neuron is one rule
whose antecedent joins univariate sigmoid membership functions with the
interactive-or operator, and whose consequent is the neuron's output weight
(Benítez, Castro and Requena, 1997).  On top of that equivalence the module
offers the two analyses of Kenesei, Feil and Abonyi (2009): ranking and
removing neurons by orthogonal least squares, and comparing neurons through
the similarity of their membership functions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares
from scipy.special import expit
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data

from ._utils import FloatArray, as_2d, check_integer, least_squares_with_bias
from .ols import OLSResult, error_reduction_ratios, forward_selection

__all__ = [
    "NeuralRuleBase",
    "SigmoidNetwork",
    "SigmoidNetworkRegressor",
    "classical_mds",
    "train_sigmoid_network",
]


@dataclass(frozen=True)
class SigmoidNetwork:
    r"""Single-hidden-layer network :math:`y = w_2^T \sigma(W_1 x + b_1) + b_2`.

    Attributes
    ----------
    hidden_weights : ndarray of shape (n_hidden, n_inputs)
    hidden_bias : ndarray of shape (n_hidden,)
    output_weights : ndarray of shape (n_hidden,)
    output_bias : float
    """

    hidden_weights: FloatArray
    hidden_bias: FloatArray
    output_weights: FloatArray
    output_bias: float = 0.0

    def __post_init__(self) -> None:
        W = np.atleast_2d(np.asarray(self.hidden_weights, dtype=float))
        b = np.asarray(self.hidden_bias, dtype=float).ravel()
        w = np.asarray(self.output_weights, dtype=float).ravel()
        if not (W.shape[0] == b.shape[0] == w.shape[0]):
            raise ValueError(
                "Inconsistent sizes: hidden_weights has "
                f"{W.shape[0]} rows, hidden_bias {b.shape[0]} and output_weights "
                f"{w.shape[0]} entries."
            )
        object.__setattr__(self, "hidden_weights", W)
        object.__setattr__(self, "hidden_bias", b)
        object.__setattr__(self, "output_weights", w)
        object.__setattr__(self, "output_bias", float(self.output_bias))

    @property
    def n_hidden(self) -> int:
        return self.hidden_weights.shape[0]

    @property
    def n_inputs(self) -> int:
        return self.hidden_weights.shape[1]

    def hidden(self, X: ArrayLike) -> FloatArray:
        """Outputs of the hidden neurons, shape ``(n_samples, n_hidden)``."""
        return expit(as_2d(X) @ self.hidden_weights.T + self.hidden_bias)

    def predict(self, X: ArrayLike) -> FloatArray:
        """Network output, shape ``(n_samples,)``."""
        return self.hidden(X) @ self.output_weights + self.output_bias

    def local_models(self, X: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """First-order (tangent) model of the network at each sample.

        Returns ``(coef, intercept)`` with shapes ``(n_samples, n_inputs)`` and
        ``(n_samples,)``: the gradient of the output and the offset for which
        ``(coef * X).sum(1) + intercept`` equals the prediction at the sample.
        """
        X = as_2d(X)
        z = self.hidden(X)
        coef = (z * (1.0 - z) * self.output_weights) @ self.hidden_weights
        return coef, self.predict(X) - np.einsum("ij,ij->i", coef, X)

    def subset(self, keep: ArrayLike) -> SigmoidNetwork:
        """Network restricted to the hidden neurons ``keep`` (weights unchanged)."""
        keep = np.asarray(keep, dtype=int)
        return SigmoidNetwork(
            self.hidden_weights[keep],
            self.hidden_bias[keep],
            self.output_weights[keep],
            self.output_bias,
        )

    @classmethod
    def from_sklearn(cls, mlp: Any) -> SigmoidNetwork:
        """Build from a fitted :class:`sklearn.neural_network.MLPRegressor`.

        The regressor must have exactly one hidden layer with
        ``activation="logistic"`` and a single output.
        """
        if not hasattr(mlp, "coefs_"):
            raise ValueError("The estimator is not fitted.")
        if getattr(mlp, "activation", None) != "logistic":
            raise ValueError("Only activation='logistic' can be read as i-or fuzzy rules.")
        if len(mlp.coefs_) != 2:
            raise ValueError("Exactly one hidden layer is required.")
        if mlp.coefs_[1].shape[1] != 1:
            raise ValueError("Only single-output networks are supported.")
        return cls(
            mlp.coefs_[0].T, mlp.intercepts_[0], mlp.coefs_[1][:, 0], float(mlp.intercepts_[1][0])
        )


def _unpack(params: FloatArray, n_hidden: int, n_inputs: int) -> SigmoidNetwork:
    k = n_hidden * n_inputs
    return SigmoidNetwork(
        params[:k].reshape(n_hidden, n_inputs),
        params[k : k + n_hidden],
        params[k + n_hidden : k + 2 * n_hidden],
        float(params[-1]),
    )


def train_sigmoid_network(
    X: ArrayLike,
    y: ArrayLike,
    n_hidden: int,
    *,
    n_restarts: int = 5,
    max_nfev: int | None = None,
    init_scale: float = 0.5,
    random_state: int | np.random.RandomState | None = None,
    return_converged: bool = False,
) -> Any:
    """Train a :class:`SigmoidNetwork` by Levenberg-Marquardt least squares.

    For the small networks used in process modelling, a second-order
    least-squares method with an analytic Jacobian reaches far lower errors
    than first-order training.  The best of ``n_restarts`` random starts is
    returned.  Inputs and targets should be scaled to comparable ranges
    (for example to ``[0, 1]``) beforehand.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_inputs)
    y : array-like of shape (n_samples,)
    n_hidden : int
        Number of hidden neurons.
    n_restarts : int, default=5
    max_nfev : int, optional
        Maximum number of residual evaluations per start.  Defaults to SciPy's
        limit of 100 per parameter.
    init_scale : float, default=0.5
        Initial parameters are drawn uniformly from ``[-init_scale, init_scale]``.
    random_state : int, RandomState instance or None, default=None
    return_converged : bool, default=False
        Also return whether the start that gave the network met a convergence
        criterion of the search, as the second value.

    Notes
    -----
    A search that ends at the evaluation limit is common and need not be a bad
    fit.  The error of a sigmoid network often stops falling long before the
    weights stop moving: a neuron that wants to become a step keeps growing its
    weights.  The predictions are then settled and the weights are not.  This
    matters when the weights are read as rules: another budget, start or
    machine gives a network with nearly the same error and different rules.
    """
    X = as_2d(X)
    y = np.asarray(y, dtype=float).ravel()
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"X has {X.shape[0]} samples but y has {y.shape[0]}.")
    if n_hidden < 1 or n_restarts < 1:
        raise ValueError("n_hidden and n_restarts must be at least 1.")
    if not init_scale > 0.0:
        # With zero all neurons start identical and stay identical.
        raise ValueError(f"init_scale must be positive, got {init_scale}.")
    n_samples, n_inputs = X.shape
    n_params = n_hidden * n_inputs + 2 * n_hidden + 1
    rng = check_random_state(random_state)

    def residuals(params: FloatArray) -> FloatArray:
        return _unpack(params, n_hidden, n_inputs).predict(X) - y

    def jacobian(params: FloatArray) -> FloatArray:
        net = _unpack(params, n_hidden, n_inputs)
        z = net.hidden(X)
        slope = z * (1.0 - z) * net.output_weights  # (n_samples, n_hidden)
        d_weights = (slope[:, :, None] * X[:, None, :]).reshape(n_samples, -1)
        return np.hstack([d_weights, slope, z, np.ones((n_samples, 1))])

    method = "lm" if n_samples >= n_params else "trf"
    best = None
    for _ in range(n_restarts):
        start = rng.uniform(-init_scale, init_scale, n_params)
        result = least_squares(residuals, start, jac=jacobian, method=method, max_nfev=max_nfev)
        if best is None or result.cost < best.cost:
            best = result
    assert best is not None
    network = _unpack(best.x, n_hidden, n_inputs)
    return (network, best.status > 0) if return_converged else network


class SigmoidNetworkRegressor(RegressorMixin, BaseEstimator):
    """scikit-learn estimator around :func:`train_sigmoid_network`.

    Inputs and target are standardised for training and the scaling is then
    folded back into the weights, so :attr:`network_` works directly on the
    original variables and can be handed to :class:`NeuralRuleBase`.

    Parameters
    ----------
    n_hidden : int, default=4
        Number of hidden neurons.
    n_restarts : int, default=5
    max_nfev : int, optional
        Evaluations per start; see :func:`train_sigmoid_network`.
    init_scale : float, default=0.5
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    network_ : SigmoidNetwork
        The trained network, expressed in the original units.
    converged_ : bool
        Whether the search that gave the network met a convergence criterion.
        ``False`` means that it ended at ``max_nfev``; see the notes of
        :func:`train_sigmoid_network` for what that implies.
    n_features_in_ : int
    """

    def __init__(
        self,
        n_hidden: int = 4,
        *,
        n_restarts: int = 5,
        max_nfev: int | None = None,
        init_scale: float = 0.5,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.n_hidden = n_hidden
        self.n_restarts = n_restarts
        self.max_nfev = max_nfev
        self.init_scale = init_scale
        self.random_state = random_state

    def fit(self, X: ArrayLike, y: ArrayLike) -> SigmoidNetworkRegressor:
        """Train the network on ``(X, y)``."""
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=True)
        y = np.asarray(y, dtype=float)
        mean, scale = X.mean(axis=0), X.std(axis=0)
        scale = np.where(scale > 1e-12 * np.maximum(np.abs(mean), 1.0), scale, 1.0)
        y_mean, y_scale = float(y.mean()), float(y.std()) or 1.0
        net, self.converged_ = train_sigmoid_network(
            (X - mean) / scale,
            (y - y_mean) / y_scale,
            self.n_hidden,
            n_restarts=self.n_restarts,
            max_nfev=self.max_nfev,
            init_scale=self.init_scale,
            random_state=self.random_state,
            return_converged=True,
        )
        weights = net.hidden_weights / scale
        self.network_ = SigmoidNetwork(
            weights,
            net.hidden_bias - weights @ mean,
            y_scale * net.output_weights,
            y_mean + y_scale * net.output_bias,
        )
        return self

    def predict(self, X: ArrayLike) -> FloatArray:
        """Network output, shape ``(n_samples,)``."""
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        return self.network_.predict(X)

    def local_models(self, X: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Tangent model of the network at each sample; see :meth:`SigmoidNetwork.local_models`."""
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        return self.network_.local_models(X)


def classical_mds(
    dissimilarity: ArrayLike, n_components: int = 2, *, return_share: bool = False
) -> Any:
    """Classical (Torgerson) multidimensional scaling of a dissimilarity matrix.

    Returns coordinates of shape ``(n_points, n_components)`` whose Euclidean
    distances approximate the given dissimilarities.  The solution is
    deterministic up to the sign of each axis.

    With ``return_share=True`` the result is ``(coordinates, share)``.  ``share``
    is the part of the structure that the returned axes keep: the sum of their
    eigenvalues over the sum of all positive eigenvalues.  A share well below
    one means that the map leaves out distances; two points that are equally
    far from all others can then fall on one spot although they are far apart.
    """
    D = np.asarray(dissimilarity, dtype=float)
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError(f"dissimilarity must be a square matrix, got shape {D.shape}.")
    n = D.shape[0]
    J = np.eye(n) - np.full((n, n), 1.0 / n)
    B = -0.5 * J @ (D**2) @ J
    eigenvalues, eigenvectors = np.linalg.eigh((B + B.T) / 2.0)
    top = np.argsort(eigenvalues)[::-1][:n_components]
    coords = eigenvectors[:, top] * np.sqrt(np.clip(eigenvalues[top], 0.0, None))
    if coords.shape[1] < n_components:
        coords = np.hstack([coords, np.zeros((n, n_components - coords.shape[1]))])
    if not return_share:
        return coords
    positive = float(np.clip(eigenvalues, 0.0, None).sum())
    kept = float(np.clip(eigenvalues[top], 0.0, None).sum())
    return coords, (kept / positive if positive > 0.0 else 1.0)


class NeuralRuleBase:
    r"""A sigmoid network read as a fuzzy rule base.

    Neuron :math:`j` becomes the rule

    .. math:: R_j:\ \text{if } x_1 \text{ is } A_j^1 \ast \dots \ast x_n \text{ is } A_j^n
              \text{ then } y = \delta_j,

    with :math:`A_j^i(x_i) = \sigma(w_{ji} x_i + \tau_j / n)`, the i-or operator
    :math:`\ast`, and :math:`\delta_j` the output weight.  The rule's firing
    strength equals the neuron's output exactly, so the rule base and the
    network compute the same function.

    Parameters
    ----------
    network : SigmoidNetwork
    """

    def __init__(self, network: SigmoidNetwork) -> None:
        if not isinstance(network, SigmoidNetwork):
            raise TypeError("network must be a SigmoidNetwork (see SigmoidNetwork.from_sklearn).")
        self.network = network

    # ------------------------------------------------------------ evaluation
    def memberships(self, X: ArrayLike) -> FloatArray:
        """Univariate membership degrees, shape ``(n_samples, n_rules, n_inputs)``."""
        X = as_2d(X)
        net = self.network
        shift = net.hidden_bias / net.n_inputs
        return expit(X[:, None, :] * net.hidden_weights[None, :, :] + shift[None, :, None])

    def firing_strengths(self, X: ArrayLike) -> FloatArray:
        """Rule activations: the i-or of the univariate memberships of each rule.

        Evaluated in the logit domain, where the i-or of sigmoids is the sigmoid
        of the summed arguments.  For memberships away from 1 this equals
        ``interactive_or_reduce(self.memberships(X), axis=2)``.  Unlike that
        function it stays exact when a membership saturates, because the
        memberships are never formed.
        """
        X = as_2d(X)
        net = self.network
        shift = net.hidden_bias / net.n_inputs
        arguments = X[:, None, :] * net.hidden_weights[None, :, :] + shift[None, :, None]
        return expit(arguments.sum(axis=2))

    def predict(self, X: ArrayLike) -> FloatArray:
        """Output of the rule base; identical to the network's output."""
        return self.firing_strengths(X) @ self.network.output_weights + self.network.output_bias

    # -------------------------------------------------------------- analysis
    def similarity(
        self,
        lower: ArrayLike = 0.0,
        upper: ArrayLike = 1.0,
        *,
        n_grid: int = 1001,
        aggregate: str = "product",
        empty: float = 1e-3,
    ) -> FloatArray:
        r"""Pairwise similarity of the rules' antecedents, shape ``(n_rules, n_rules)``.

        For every input :math:`i` the membership functions of two rules are
        compared on a grid over ``[lower, upper]``,

        .. math:: S_{jl}^i = \frac{\int \min(A_j^i, A_l^i)\,dx_i}{\int \max(A_j^i, A_l^i)\,dx_i},

        and the per-input values are combined across inputs.

        Parameters
        ----------
        lower, upper : float or array-like of shape (n_inputs,), default 0 and 1
            Range of each input over which the sets are compared.
        n_grid : int, default=1001
            Number of grid points per input, at least 2.
        aggregate : {"product", "min", "mean"}, default="product"
            How the per-input similarities are combined into one value.
        empty : float, default=1e-3
            A membership function that stays below this value over the whole
            range is treated as the empty set.  Two empty sets are identical,
            so their similarity on that input is 1; without this rule it would
            be the ratio of two negligible memberships.  ``0`` switches the
            rule off, except for sets that are exactly zero.
        """
        net = self.network
        lower = np.broadcast_to(np.asarray(lower, dtype=float), (net.n_inputs,))
        upper = np.broadcast_to(np.asarray(upper, dtype=float), (net.n_inputs,))
        if np.any(upper <= lower):
            raise ValueError("upper must be greater than lower for every input.")
        if aggregate not in ("product", "min", "mean"):
            raise ValueError(f"aggregate must be 'product', 'min' or 'mean', got {aggregate!r}.")
        check_integer(n_grid, "n_grid")
        if n_grid < 2:
            raise ValueError(f"n_grid must be at least 2, got {n_grid}.")
        if empty < 0.0:
            raise ValueError(f"empty must not be negative, got {empty}.")
        shift = net.hidden_bias / net.n_inputs
        per_input = np.empty((net.n_inputs, net.n_hidden, net.n_hidden))
        for i in range(net.n_inputs):
            grid = np.linspace(lower[i], upper[i], n_grid)
            A = expit(np.outer(net.hidden_weights[:, i], grid) + shift[:, None])
            intersection = np.minimum(A[:, None, :], A[None, :, :]).sum(axis=2)
            union = np.maximum(A[:, None, :], A[None, :, :]).sum(axis=2)
            per_input[i] = np.divide(intersection, union, out=np.ones_like(union), where=union > 0)
            no_set = A.max(axis=1) < empty
            per_input[i][np.ix_(no_set, no_set)] = 1.0
        if aggregate == "product":
            return per_input.prod(axis=0)
        if aggregate == "min":
            return per_input.min(axis=0)
        return per_input.mean(axis=0)

    def neuron_map(
        self,
        similarity: ArrayLike | None = None,
        *,
        n_components: int = 2,
        return_share: bool = False,
        **similarity_kwargs: Any,
    ) -> Any:
        """Coordinates that place similar neurons close together.

        The dissimilarity ``1 - similarity`` is embedded with classical
        multidimensional scaling.  Neurons that land close together are candidates
        for removal, but the map is a projection: when most neurons are unlike each
        other, a flat map cannot show every distance and draws some of them together
        that are not alike.  In particular, two neurons that are equally far from
        all the others fall on one spot, however far apart they are.  Confirm a
        pair in the similarity matrix before acting.

        With ``return_share=True`` the result is ``(coordinates, share)``, where
        ``share`` is the part of the structure the map keeps; see
        :func:`classical_mds`.
        """
        S = self.similarity(**similarity_kwargs) if similarity is None else np.asarray(similarity)
        return classical_mds(1.0 - S, n_components=n_components, return_share=return_share)

    def rank(
        self, X: ArrayLike, y: ArrayLike, *, method: str = "forward", center: bool = True
    ) -> OLSResult:
        """Rank the rules (hidden neurons) by their error reduction ratio.

        Parameters
        ----------
        X, y : training inputs and targets
        method : {"forward", "sequential"}, default="forward"
            ``"forward"`` uses greedy forward selection, which does not depend
            on the order of the neurons.  ``"sequential"`` orthogonalises the
            neurons in their stored order and sorts the resulting ratios.
        center : bool, default=True
            Measure explained variance, so that a saturated neuron acting as a
            constant is not ranked first.  ``False`` measures explained
            output energy on the raw outputs.
        """
        B = self.network.hidden(X)
        y = np.asarray(y, dtype=float).ravel()
        if method == "forward":
            return forward_selection(B, y, center=center)
        if method == "sequential":
            err = error_reduction_ratios(B, y, center=center)
            order = np.argsort(-err, kind="stable")
            return OLSResult(order=order, err=err[order])
        raise ValueError(f"method must be 'forward' or 'sequential', got {method!r}.")

    def refit_output(self, X: ArrayLike, y: ArrayLike) -> NeuralRuleBase:
        """Re-estimate the rule consequents and the bias by least squares."""
        weights, bias = least_squares_with_bias(
            self.network.hidden(X), np.asarray(y, dtype=float).ravel()
        )
        net = self.network
        return NeuralRuleBase(SigmoidNetwork(net.hidden_weights, net.hidden_bias, weights, bias))

    def prune(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        n_remove: int | None = None,
        keep: ArrayLike | None = None,
        method: str = "forward",
        center: bool = True,
    ) -> NeuralRuleBase:
        """Remove the least important rules and re-estimate the consequents.

        Give either ``n_remove`` (the OLS ranking decides which rules go) or
        ``keep`` (explicit indices of the rules to retain).
        """
        if (n_remove is None) == (keep is None):
            raise ValueError("Specify exactly one of n_remove and keep.")
        if keep is None:
            assert n_remove is not None
            if not 0 <= n_remove < self.network.n_hidden:
                raise ValueError(
                    f"n_remove must be between 0 and {self.network.n_hidden - 1}, got {n_remove}."
                )
            ranking = self.rank(X, y, method=method, center=center)
            n_keep = self.network.n_hidden - n_remove
            chosen = list(ranking.order[:n_keep])
            if len(chosen) < n_keep:  # dependent neurons were not ranked; keep the first of them
                rest = [j for j in range(self.network.n_hidden) if j not in chosen]
                chosen.extend(rest[: n_keep - len(chosen)])
            keep = np.sort(np.asarray(chosen, dtype=int))
        else:
            keep = np.atleast_1d(np.asarray(keep))
            n_hidden = self.network.n_hidden
            if (
                keep.size == 0
                or not np.issubdtype(keep.dtype, np.integer)
                or keep.min() < 0
                or keep.max() >= n_hidden
                or np.unique(keep).size != keep.size
            ):
                raise ValueError(
                    f"keep must hold different rule indices from 0 to {n_hidden - 1}, got {keep!r}."
                )
        return NeuralRuleBase(self.network.subset(keep)).refit_output(X, y)

    def rules(self, feature_names: list[str] | None = None, digits: int = 3) -> list[str]:
        """The rule base as readable text, one string per rule."""
        net = self.network
        if feature_names is None:
            feature_names = [f"x{i + 1}" for i in range(net.n_inputs)]
        if len(feature_names) != net.n_inputs:
            raise ValueError(f"Expected {net.n_inputs} feature names, got {len(feature_names)}.")
        shift = net.hidden_bias / net.n_inputs
        rules = []
        for j in range(net.n_hidden):
            weights = net.hidden_weights[j]
            clauses = [
                f"{name} is sigm({weights[i]:+.{digits}g}*{name} {shift[j]:+.{digits}g})"
                for i, name in enumerate(feature_names)
            ]
            rules.append(
                f"R{j + 1}: IF "
                + " i-or ".join(clauses)
                + f" THEN y += {net.output_weights[j]:+.{digits}g}"
            )
        return rules
