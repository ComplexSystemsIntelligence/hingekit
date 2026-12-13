"""Dynamic models with a structure: Hammerstein, Wiener, and fitting to the free run.

A NARX model built on a hinge model (:class:`~hingekit.dynamics.NARXModel`) is
general, and it is fitted to the one-step-ahead error.  This module adds what a
process engineer often knows or wants beyond that:

* :class:`HammersteinModel`: a static piecewise-linear curve of the input,
  followed by linear dynamics;
* :class:`WienerModel`: linear dynamics followed by a static piecewise-linear
  curve of its output;
* :func:`fit_simulation`: re-estimation of the planes of a NARX hinge model so
  that the *free run* follows the record, not only the next sample.

The static curves are sums of one-input hinges,
``f(v) = w_0 v + sum_m w_m max(0, v - kappa_m)``, with knots ``kappa_m``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares
from scipy.signal import lfilter, lfilter_zi

from ._utils import FloatArray
from .dynamics import NARXModel, arx_properties, narx_regressors
from .hinge import HingeFunction

__all__ = ["HammersteinModel", "WienerModel", "fit_simulation"]


def _curve(v: FloatArray, weights: FloatArray, knots: FloatArray) -> FloatArray:
    """``w_0 v + sum_m w_m max(0, v - kappa_m)``."""
    return weights[0] * v + np.maximum(0.0, v[..., None] - knots) @ weights[1:]


def _lagged(series: FloatArray, lags: range, start: int) -> FloatArray:
    k = np.arange(start, series.shape[0])
    return np.column_stack([series[k - i] for i in lags])


class HammersteinModel:
    """Static piecewise-linear nonlinearity of the input, then linear dynamics.

    ``y(k) = sum_i a_i y(k-i) + sum_j b_j f(u(k-d-j+1)) + c`` with
    ``f(u) = w_0 u + sum_m w_m max(0, u - kappa_m)``.

    The model is identified in two steps.  With the knots at quantiles of the
    input, the model is linear in the products ``b_j w_m``; these are estimated
    by least squares and separated by a rank-one decomposition (the
    over-parameterisation method of Bai, 1998).  All parameters, the knots
    included, are then refined by nonlinear least squares on the
    one-step-ahead error.  The curve is scaled so that ``sum_j b_j = 1 - sum_i
    a_i``: the linear part has unit gain and ``f`` *is* the steady-state curve
    up to the offset.

    Parameters
    ----------
    n_knots : int, default=4
        Number of hinges of the static curve.
    n_y, n_u, delay : int
        Orders and dead time of the linear part.
    sample_time : float, default=1.0
    refine : bool, default=True
        Whether to run the nonlinear refinement.

    Attributes
    ----------
    a_, b_ : ndarray
        Coefficients of the linear part.
    c_ : float
    weights_, knots_ : ndarray
        The static curve.
    """

    def __init__(
        self,
        n_knots: int = 4,
        *,
        n_y: int = 1,
        n_u: int = 1,
        delay: int = 1,
        sample_time: float = 1.0,
        refine: bool = True,
    ) -> None:
        self.n_knots, self.n_y, self.n_u, self.delay = int(n_knots), int(n_y), int(n_u), int(delay)
        self.sample_time, self.refine = float(sample_time), bool(refine)

    @property
    def lag(self) -> int:
        return max(self.n_y, self.delay + self.n_u - 1)

    def nonlinearity(self, u: ArrayLike) -> FloatArray:
        """The static curve ``f(u)``."""
        return _curve(np.asarray(u, dtype=float), self.weights_, self.knots_)

    def _one_step(self, y: FloatArray, u: FloatArray, p: FloatArray) -> FloatArray:
        a, b = p[: self.n_y], p[self.n_y : self.n_y + self.n_u]
        c = p[self.n_y + self.n_u]
        w = p[self.n_y + self.n_u + 1 : self.n_y + self.n_u + 2 + self.n_knots]
        knots = p[self.n_y + self.n_u + 2 + self.n_knots :]
        v = _curve(u, w, knots)
        lag = self.lag
        Y = _lagged(y, range(1, self.n_y + 1), lag)
        V = _lagged(v, range(self.delay, self.delay + self.n_u), lag)
        return Y @ a + V @ b + c

    def fit(self, y: ArrayLike, u: ArrayLike) -> HammersteinModel:
        """Identify the model from a record."""
        y, u = np.asarray(y, dtype=float).ravel(), np.asarray(u, dtype=float).ravel()
        if y.shape != u.shape:
            raise ValueError("y and u must have the same length.")
        lag, M = self.lag, self.n_knots
        knots = np.quantile(u, np.linspace(0, 1, M + 2)[1:-1])
        basis = np.column_stack([u, np.maximum(0.0, u[:, None] - knots)])  # (N, M + 1)
        Y = _lagged(y, range(1, self.n_y + 1), lag)
        blocks = [
            _lagged(basis[:, m], range(self.delay, self.delay + self.n_u), lag)
            for m in range(M + 1)
        ]
        design = np.column_stack([Y, *blocks, np.ones(Y.shape[0])])
        theta, *_ = np.linalg.lstsq(design, y[lag:], rcond=None)
        a = theta[: self.n_y]
        products = theta[self.n_y : -1].reshape(M + 1, self.n_u).T  # (n_u, M + 1) = b w^T
        U, s, Vt = np.linalg.svd(products, full_matrices=False)
        b, w = U[:, 0] * s[0], Vt[0]
        p = np.concatenate([a, b, [theta[-1]], w, knots])
        if self.refine:
            target = y[lag:]
            result = least_squares(lambda q: self._one_step(y, u, q) - target, p, max_nfev=200)
            p = result.x
        a, b = p[: self.n_y], p[self.n_y : self.n_y + self.n_u]
        w = p[self.n_y + self.n_u + 1 : self.n_y + self.n_u + 2 + M]
        scale = b.sum() / (1.0 - a.sum()) if abs(1.0 - a.sum()) > 1e-9 else 1.0
        if abs(scale) < 1e-12:
            scale = 1.0
        order = np.argsort(p[self.n_y + self.n_u + 2 + M :])
        self.a_, self.b_ = a.copy(), b / scale
        self.c_ = float(p[self.n_y + self.n_u])
        self.weights_ = np.concatenate([[w[0]], w[1:][order]]) * scale
        self.knots_ = p[self.n_y + self.n_u + 2 + M :][order]
        return self

    def _params(self) -> FloatArray:
        return np.concatenate([self.a_, self.b_, [self.c_], self.weights_, self.knots_])

    def predict(self, y: ArrayLike, u: ArrayLike) -> FloatArray:
        """One-step-ahead predictions of ``y(k)`` for ``k >= lag``."""
        return self._one_step(
            np.asarray(y, dtype=float).ravel(), np.asarray(u, dtype=float).ravel(), self._params()
        )

    def simulate(self, y_init: ArrayLike, u: ArrayLike) -> FloatArray:
        """Free run on the input ``u`` from the measured start ``y_init``."""
        u = np.asarray(u, dtype=float).ravel()
        v = self.nonlinearity(u)
        out = np.empty(u.shape[0])
        lag = self.lag
        out[:lag] = np.asarray(y_init, dtype=float).ravel()[:lag]
        a, b, c, d = self.a_, self.b_, self.c_, self.delay
        for k in range(lag, u.shape[0]):
            out[k] = c
            for i in range(self.n_y):
                out[k] += a[i] * out[k - 1 - i]
            for j in range(self.n_u):
                out[k] += b[j] * v[k - d - j]
        return out

    def free_run_rmse(self, y: ArrayLike, u: ArrayLike) -> float:
        y = np.asarray(y, dtype=float).ravel()
        sim = self.simulate(y, u)
        return float(np.sqrt(np.mean((y[self.lag :] - sim[self.lag :]) ** 2)))

    def static_curve(self, u_grid: ArrayLike) -> FloatArray:
        """Steady-state output for constant inputs."""
        denom = 1.0 - self.a_.sum()
        return (self.c_ + self.b_.sum() * self.nonlinearity(u_grid)) / denom

    def linear_properties(self) -> dict[str, Any]:
        """Gain, poles and time constants of the linear part."""
        return arx_properties(self.a_, self.b_, self.sample_time)


class WienerModel:
    """Linear dynamics, then a static piecewise-linear nonlinearity of its output.

    ``x(k) = sum_i a_i x(k-i) + sum_j b_j u(k-d-j+1)``, ``y(k) = c + g(x(k))``
    with ``g(x) = w_0 x + sum_m w_m max(0, x - kappa_m)``.

    The intermediate signal ``x`` is not measured, so the model is fitted to
    the simulated output (output error) by nonlinear least squares, starting
    from a linear model.  The linear part is scaled to unit gain, so ``g`` is
    the steady-state curve of the model.  The record should start at rest.

    Parameters
    ----------
    n_knots : int, default=4
    n_y, n_u, delay : int
    sample_time : float, default=1.0
    max_nfev : int, default=200

    Attributes
    ----------
    a_, b_ : ndarray
    c_ : float
    weights_, knots_ : ndarray
    """

    def __init__(
        self,
        n_knots: int = 4,
        *,
        n_y: int = 1,
        n_u: int = 1,
        delay: int = 1,
        sample_time: float = 1.0,
        max_nfev: int = 200,
    ) -> None:
        self.n_knots, self.n_y, self.n_u, self.delay = int(n_knots), int(n_y), int(n_u), int(delay)
        self.sample_time, self.max_nfev = float(sample_time), int(max_nfev)

    @property
    def lag(self) -> int:
        return max(self.n_y, self.delay + self.n_u - 1)

    def _linear(self, u: FloatArray, a: FloatArray, b: FloatArray) -> FloatArray:
        num = np.concatenate([np.zeros(self.delay), b])
        den = np.concatenate([[1.0], -a])
        if np.any(np.abs(np.roots(den)) >= 1.0):
            return np.full(u.shape[0], 1e6)
        zi = lfilter_zi(num, den) * u[0]
        return np.asarray(lfilter(num, den, u, zi=zi)[0], dtype=float)

    def _output(self, u: FloatArray, p: FloatArray) -> FloatArray:
        a, b = p[: self.n_y], p[self.n_y : self.n_y + self.n_u]
        c = p[self.n_y + self.n_u]
        w = p[self.n_y + self.n_u + 1 : self.n_y + self.n_u + 2 + self.n_knots]
        knots = p[self.n_y + self.n_u + 2 + self.n_knots :]
        return c + _curve(self._linear(u, a, b), w, knots)

    def fit(self, y: ArrayLike, u: ArrayLike) -> WienerModel:
        """Identify the model from a record."""
        y, u = np.asarray(y, dtype=float).ravel(), np.asarray(u, dtype=float).ravel()
        if y.shape != u.shape:
            raise ValueError("y and u must have the same length.")
        X, target = narx_regressors(y, u, n_y=self.n_y, n_u=self.n_u, delay=self.delay)
        theta, *_ = np.linalg.lstsq(np.column_stack([X, np.ones(X.shape[0])]), target, rcond=None)
        a, b = theta[: self.n_y], theta[self.n_y : -1]
        if np.any(np.abs(np.roots(np.concatenate([[1.0], -a]))) >= 0.999):
            a = np.zeros(self.n_y)
            a[0] = 0.5
        gain = b.sum() / (1.0 - a.sum())
        gain = gain if abs(gain) > 1e-9 else 1.0
        b = b / gain  # unit gain: x has the scale of u
        x = self._linear(u, a, b)
        knots = np.quantile(x, np.linspace(0, 1, self.n_knots + 2)[1:-1])
        w = np.concatenate([[gain], np.zeros(self.n_knots)])
        c = float(np.mean(y - gain * x))
        p0 = np.concatenate([a, b, [c], w, knots])
        result = least_squares(
            lambda q: np.nan_to_num(self._output(u, q) - y, nan=1e6, posinf=1e6, neginf=-1e6),
            p0,
            max_nfev=self.max_nfev,
        )
        p = result.x
        a, b = p[: self.n_y], p[self.n_y : self.n_y + self.n_u]
        gain = b.sum() / (1.0 - a.sum())
        gain = gain if abs(gain) > 1e-9 else 1.0
        w = p[self.n_y + self.n_u + 1 : self.n_y + self.n_u + 2 + self.n_knots]
        knots = p[self.n_y + self.n_u + 2 + self.n_knots :]
        # x' = x / gain has unit gain; g'(x') = g(gain x')
        if gain < 0:  # keep the knots meaningful: max(0, g x' - k) with g < 0 is a mirrored hinge
            # w_m max(0, g x' - k) = w_m (g x' - k) + (-w_m g) max(0, x' - k/g)
            base = w[0] * gain + gain * w[1:].sum()
            c_shift = -float(w[1:] @ knots)
            new_w, new_knots = -gain * w[1:], knots / gain
        else:
            base, c_shift = w[0] * gain, 0.0
            new_w, new_knots = gain * w[1:], knots / gain
        order = np.argsort(new_knots)
        self.a_, self.b_ = a.copy(), b / gain
        self.c_ = float(p[self.n_y + self.n_u] + c_shift)
        self.weights_ = np.concatenate([[base], new_w[order]])
        self.knots_ = new_knots[order]
        return self

    def nonlinearity(self, x: ArrayLike) -> FloatArray:
        """The static curve ``g(x)`` without the offset."""
        return _curve(np.asarray(x, dtype=float), self.weights_, self.knots_)

    def simulate(self, u: ArrayLike) -> FloatArray:
        """Output of the model for the input series ``u``."""
        u = np.asarray(u, dtype=float).ravel()
        return self.c_ + self.nonlinearity(self._linear(u, self.a_, self.b_))

    predict = simulate

    def free_run_rmse(self, y: ArrayLike, u: ArrayLike) -> float:
        y = np.asarray(y, dtype=float).ravel()
        return float(np.sqrt(np.mean((y - self.simulate(u)) ** 2)))

    def static_curve(self, u_grid: ArrayLike) -> FloatArray:
        """Steady-state output for constant inputs."""
        return self.c_ + self.nonlinearity(u_grid)

    def linear_properties(self) -> dict[str, Any]:
        """Gain, poles and time constants of the linear part."""
        return arx_properties(self.a_, self.b_, self.sample_time)


# ------------------------------------------------------------------ simulation-error fit
def _tree_evaluator(tree: Any) -> tuple[FloatArray, Any, Any]:
    """Parameters of the leaf planes, a fast scalar predictor, and a setter."""
    leaves = [n for n in tree.nodes_ if n.left is None]
    p0 = np.concatenate([n.hinge.theta.ravel() for n in leaves])
    width = leaves[0].hinge.theta.shape[1]
    slot = {n.node_id: i for i, n in enumerate(leaves)}

    def compile_node(node: Any) -> Any:
        if node.left is None:
            return ("leaf", slot[node.node_id], node.hinge.kind == "max")
        theta = node.hinge.theta
        return (
            "split",
            theta[0] - theta[1],
            node.hinge.kind == "max",
            compile_node(node.left),
            compile_node(node.right),
        )

    program = compile_node(tree.tree_)

    def evaluate(xe: FloatArray, p: FloatArray) -> float:
        node = program
        while node[0] == "split":
            first = (xe @ node[1] >= 0.0) == node[2]
            node = node[3] if first else node[4]
        theta = p[2 * width * node[1] : 2 * width * (node[1] + 1)].reshape(2, width)
        values = theta @ xe
        return float(values.max() if node[2] else values.min())

    def assign(p: FloatArray) -> None:
        for i, leaf in enumerate(leaves):
            theta = p[2 * width * i : 2 * width * (i + 1)].reshape(2, width)
            leaf.hinge = HingeFunction(theta.copy(), leaf.hinge.kind)

    return p0, evaluate, assign


def _additive_evaluator(model: Any) -> tuple[FloatArray, Any, Any]:
    K, width = model.hinges_.shape
    signs = model.signs_
    p0 = np.concatenate([model.linear_, model.hinges_.ravel()])

    def evaluate(xe: FloatArray, p: FloatArray) -> float:
        z = p[width:].reshape(K, width) @ xe
        return float(p[:width] @ xe + np.where(z * signs > 0, z, 0.0).sum())

    def assign(p: FloatArray) -> None:
        model.linear_ = p[:width].copy()
        model.hinges_ = p[width:].reshape(K, width).copy()

    return p0, evaluate, assign


def fit_simulation(
    model: NARXModel,
    y: ArrayLike,
    u: ArrayLike,
    *,
    max_nfev: int = 12,
    ridge: float = 1e-3,
    clip: tuple[float, float] | None = None,
) -> dict[str, float]:
    """Re-estimate the planes of a fitted NARX hinge model on the free-run error.

    A model fitted to the one-step-ahead error can be accurate from one sample
    to the next and still drift when it is fed its own predictions.  This
    function keeps the structure of the model (for a tree the splits of the
    inner nodes; for a sum of hinges the number and the signs of the hinges)
    and minimises the error of the free run over the record,
    ``sum_k (y(k) - y_sim(k))^2``, by nonlinear least squares, starting from
    the fitted model.  A small ridge term keeps the parameters near the start.

    Parameters
    ----------
    model : NARXModel
        Fitted, with a :class:`~hingekit.HingingHyperplaneTree` or an
        :class:`~hingekit.AdditiveHingeRegressor` as estimator.  It is changed
        in place.
    y, u : array-like
        The identification record.
    max_nfev : int, default=12
        Number of iterations; each needs one simulation per parameter.
    ridge : float, default=1e-3
    clip : tuple, optional
        Bounds for the simulated output during the fit.

    Returns
    -------
    dict
        Free-run RMSE on the record ``before`` and ``after``.
    """
    y, u = np.asarray(y, dtype=float).ravel(), np.asarray(u, dtype=float).ravel()
    est = model.estimator
    if hasattr(est, "tree_") and hasattr(est, "nodes_"):
        p0, evaluate, assign = _tree_evaluator(est)
    elif hasattr(est, "hinges_") and hasattr(est, "linear_"):
        p0, evaluate, assign = _additive_evaluator(est)
    else:
        raise TypeError("fit_simulation needs a hinge tree or a sum of hinges as estimator.")
    n_y, n_u, d, lag = model.n_y, model.n_u, model.delay, model.lag
    low, high = clip if clip is not None else (y.min() - 3 * np.ptp(y), y.max() + 3 * np.ptp(y))
    scale = float(np.std(y)) or 1.0

    def simulate(p: FloatArray) -> FloatArray:
        out = y.copy()
        xe = np.ones(n_y + n_u + 1)
        for k in range(lag, y.shape[0]):
            for i in range(n_y):
                xe[i] = out[k - 1 - i]
            for j in range(n_u):
                xe[n_y + j] = u[k - d - j]
            out[k] = min(max(evaluate(xe, p), low), high)
        return out

    def residual(p: FloatArray) -> FloatArray:
        error = (simulate(p)[lag:] - y[lag:]) / scale
        penalty = np.sqrt(ridge * error.size) * (p - p0) / (np.abs(p0) + 1.0)
        return np.concatenate([error, penalty])

    before = float(np.sqrt(np.mean((simulate(p0)[lag:] - y[lag:]) ** 2)))
    result = least_squares(residual, p0, max_nfev=max_nfev)
    after = float(np.sqrt(np.mean((simulate(result.x)[lag:] - y[lag:]) ** 2)))
    if after < before:
        assign(result.x)
    return {"before": before, "after": min(before, after)}
