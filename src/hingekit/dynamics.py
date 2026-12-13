"""Helpers for identifying and simulating NARX models of dynamic systems.

A nonlinear autoregressive model with exogenous input predicts the next output
from past outputs and inputs,

    y(k) = f(y(k-1), ..., y(k-n_y), u(k-d), ..., u(k-d-n_u+1)),

so any static regressor in this package becomes a dynamic model once the data
are arranged into lagged regressors.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ._utils import FloatArray

__all__ = ["NARXModel", "arx_properties", "free_run", "narx_regressors", "select_orders"]


def _check_orders(n_y: int, n_u: int, delay: int, has_input: bool) -> None:
    if n_y < 0 or n_u < 0:
        raise ValueError("n_y and n_u must be non-negative.")
    if delay < 1:
        raise ValueError(f"delay must be at least 1, got {delay}.")
    if n_y == 0 and (n_u == 0 or not has_input):
        raise ValueError("The model needs at least one lagged output or input.")


def narx_regressors(
    y: ArrayLike, u: ArrayLike | None = None, *, n_y: int = 1, n_u: int = 1, delay: int = 1
) -> tuple[FloatArray, FloatArray]:
    """Arrange a measured series into NARX regressors and targets.

    Parameters
    ----------
    y : array-like of shape (n_samples,)
        Output series.
    u : array-like of shape (n_samples,), optional
        Input series.  Without it the model is purely autoregressive.
    n_y : int, default=1
        Number of past outputs used.
    n_u : int, default=1
        Number of past inputs used.
    delay : int, default=1
        Dead time of the input in samples: the newest input used to predict
        ``y(k)`` is ``u(k - delay)``.

    Returns
    -------
    X : ndarray of shape (n_samples - lag, n_y + n_u)
        Columns ``[y(k-1), ..., y(k-n_y), u(k-delay), ..., u(k-delay-n_u+1)]``.
    target : ndarray of shape (n_samples - lag,)
        ``y(k)``, where ``lag = max(n_y, delay + n_u - 1)``.
    """
    y = np.asarray(y, dtype=float).ravel()
    has_input = u is not None
    _check_orders(n_y, n_u, delay, has_input)
    if not has_input:
        n_u = 0
    else:
        u = np.asarray(u, dtype=float).ravel()
        if u.shape != y.shape:
            raise ValueError(f"y has {y.shape[0]} samples but u has {u.shape[0]}.")
    lag = max(n_y, delay + n_u - 1 if n_u else 0)
    if y.shape[0] <= lag:
        raise ValueError(
            f"The series has {y.shape[0]} samples but the model needs more than {lag}."
        )
    k = np.arange(lag, y.shape[0])
    columns = [y[k - i] for i in range(1, n_y + 1)]
    if n_u:
        assert u is not None
        columns += [np.asarray(u)[k - delay - i] for i in range(n_u)]
    return np.column_stack(columns), y[k]


def free_run(
    predict: Callable[[FloatArray], ArrayLike],
    y_init: ArrayLike,
    u: ArrayLike | None = None,
    *,
    n_y: int = 1,
    n_u: int = 1,
    delay: int = 1,
    n_steps: int | None = None,
    clip: tuple[float, float] | None = None,
) -> FloatArray:
    """Simulate a NARX model on its own predictions (free run, parallel model).

    The model's past outputs are fed back in place of measurements, so errors
    accumulate; this is the demanding test of a dynamic model.

    Parameters
    ----------
    predict : callable
        Maps a regressor matrix of shape ``(1, n_y + n_u)``, laid out as by
        :func:`narx_regressors`, to a prediction.  Typically ``model.predict``.
    y_init : array-like
        Measured outputs used to start the simulation; at least
        ``max(n_y, delay + n_u - 1)`` values.
    u : array-like, optional
        Input series aligned with the output series (same time index).
    n_y, n_u, delay : int
        Model orders, as in :func:`narx_regressors`.
    n_steps : int, optional
        Total length of the returned series.  Defaults to ``len(u)``.
    clip : tuple (low, high), optional
        Bounds applied to every simulated output, to keep an unstable model
        from running away.

    Returns
    -------
    ndarray of shape (n_steps,)
        The initial values followed by the simulated outputs.
    """
    has_input = u is not None
    _check_orders(n_y, n_u, delay, has_input)
    if not has_input:
        n_u = 0
        u_arr = None
    else:
        u_arr = np.asarray(u, dtype=float).ravel()
    lag = max(n_y, delay + n_u - 1 if n_u else 0)
    y_init = np.asarray(y_init, dtype=float).ravel()
    if y_init.shape[0] < lag:
        raise ValueError(f"y_init must hold at least {lag} values, got {y_init.shape[0]}.")
    if n_steps is None:
        if u_arr is None:
            raise ValueError("n_steps is required when no input series is given.")
        n_steps = u_arr.shape[0]
    if u_arr is not None and u_arr.shape[0] < n_steps:
        raise ValueError(f"u has {u_arr.shape[0]} samples but n_steps is {n_steps}.")
    if n_steps < lag:
        raise ValueError(
            f"n_steps must be at least {lag}, the number of starting values, got {n_steps}."
        )

    out = np.empty(n_steps)
    out[:lag] = y_init[:lag]
    row = np.empty((1, n_y + n_u))
    for k in range(lag, n_steps):
        for i in range(1, n_y + 1):
            row[0, i - 1] = out[k - i]
        for i in range(n_u):
            assert u_arr is not None
            row[0, n_y + i] = u_arr[k - delay - i]
        value = float(np.ravel(predict(row))[0])
        out[k] = min(max(value, clip[0]), clip[1]) if clip is not None else value
    return out


# --------------------------------------------------------------------------------------
# A dynamic model as one object, and the analysis of its local linear models
# --------------------------------------------------------------------------------------
def arx_properties(a: ArrayLike, b: ArrayLike, sample_time: float = 1.0) -> dict[str, Any]:
    """Gain, poles and time constants of ``y(k) = sum a_i y(k-i) + sum b_j u(k-d-j+1)``.

    Returns
    -------
    dict with

    * ``gain``: steady-state gain ``sum(b) / (1 - sum(a))`` (``inf`` if the
      model integrates),
    * ``poles``: roots of ``z^n - a_1 z^(n-1) - ... - a_n``,
    * ``stable``: whether all poles lie inside the unit circle,
    * ``time_constants``: ``-sample_time / ln|p|`` for the poles inside the
      unit circle, the slowest first,
    * ``oscillatory``: whether a pole has an imaginary part or is negative.
    """
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    poles = np.roots(np.concatenate([[1.0], -a])) if a.size else np.empty(0)
    denom = 1.0 - a.sum()
    gain = float(b.sum() / denom) if abs(denom) > 1e-12 else float("inf")
    radius = np.abs(poles)
    inside = radius[(radius > 1e-12) & (radius < 1.0)]
    constants = np.sort(-sample_time / np.log(inside))[::-1]
    return {
        "gain": gain,
        "poles": poles,
        "stable": bool(np.all(radius < 1.0)),
        "time_constants": constants,
        "oscillatory": bool(np.any(np.abs(poles.imag) > 1e-9) or np.any(poles.real < -1e-9)),
    }


class NARXModel:
    """A static regressor used as a dynamic model.

    The object keeps the orders next to the estimator, so that fitting,
    one-step prediction, simulation and the analysis of the local models need
    no further arguments.

    Parameters
    ----------
    estimator : regressor
        Any regressor with ``fit`` and ``predict``; the analysis methods need
        ``local_models`` as well, which every estimator of this package has.
    n_y, n_u, delay : int
        Orders and dead time, as in :func:`narx_regressors`.
    sample_time : float, default=1.0
        Sampling period, used for time constants.

    Examples
    --------
    >>> from hingekit import HingingHyperplaneTree, NARXModel
    >>> from hingekit.datasets import make_water_heater
    >>> record = make_water_heater(600, random_state=0)
    >>> model = NARXModel(HingingHyperplaneTree(max_depth=1, random_state=0), n_y=2, n_u=2, delay=3)
    >>> model = model.fit(record.y, record.u)
    >>> bool(model.free_run_rmse(record.y, record.u) < 1.0)
    True
    """

    def __init__(
        self,
        estimator: Any,
        *,
        n_y: int = 1,
        n_u: int = 1,
        delay: int = 1,
        sample_time: float = 1.0,
    ) -> None:
        self.estimator = estimator
        self.n_y, self.n_u, self.delay = int(n_y), int(n_u), int(delay)
        self.sample_time = float(sample_time)

    @property
    def lag(self) -> int:
        """Number of past samples the model needs before its first prediction."""
        return max(self.n_y, self.delay + self.n_u - 1)

    @property
    def feature_names(self) -> list[str]:
        return [f"y(k-{i})" for i in range(1, self.n_y + 1)] + [
            f"u(k-{self.delay + j})" for j in range(self.n_u)
        ]

    def fit(self, y: ArrayLike, u: ArrayLike) -> NARXModel:
        """Fit the estimator on the regressors of the record ``(y, u)``."""
        X, target = narx_regressors(y, u, n_y=self.n_y, n_u=self.n_u, delay=self.delay)
        self.estimator.fit(X, target)
        return self

    def predict(self, y: ArrayLike, u: ArrayLike) -> FloatArray:
        """One-step-ahead predictions of ``y(k)`` for ``k >= lag``."""
        X, _ = narx_regressors(y, u, n_y=self.n_y, n_u=self.n_u, delay=self.delay)
        return np.asarray(self.estimator.predict(X), dtype=float)

    def simulate(
        self, y_init: ArrayLike, u: ArrayLike, *, clip: tuple[float, float] | None = None
    ) -> FloatArray:
        """Free run on the input ``u``, started from the measured values ``y_init``."""
        return free_run(
            self.estimator.predict,
            np.asarray(y_init, dtype=float)[: self.lag],
            u,
            n_y=self.n_y,
            n_u=self.n_u,
            delay=self.delay,
            clip=clip,
        )

    def free_run_rmse(
        self, y: ArrayLike, u: ArrayLike, *, clip: tuple[float, float] | None = None
    ) -> float:
        """Root mean squared error of the free run against the record."""
        y = np.asarray(y, dtype=float)
        simulated = self.simulate(y, u, clip=clip)
        return float(np.sqrt(np.mean((y[self.lag :] - simulated[self.lag :]) ** 2)))

    def local_arx(self, y_past: ArrayLike, u_past: ArrayLike) -> dict[str, Any]:
        """The linear ARX model that holds at an operating point.

        ``y_past`` holds ``y(k-1), ..., y(k-n_y)`` and ``u_past`` holds
        ``u(k-delay), ..., u(k-delay-n_u+1)``.  The result of
        :func:`arx_properties` is returned together with the coefficients
        ``a``, ``b`` and the offset ``c``.
        """
        x = np.concatenate([np.ravel(y_past), np.ravel(u_past)])[None, :]
        coef, intercept = self.estimator.local_models(x)
        a, b = coef[0, : self.n_y], coef[0, self.n_y :]
        return {"a": a, "b": b, "c": float(intercept[0]), **arx_properties(a, b, self.sample_time)}

    def steady_state(
        self, u: float, *, y_start: float | None = None, max_steps: int = 2000, tol: float = 1e-9
    ) -> float:
        """Output the model settles at when the input is held at ``u``.

        Found by simulating with a constant input; ``nan`` if the simulation
        does not settle within ``max_steps``.
        """
        y = float(u if y_start is None else y_start)
        hist = [y] * self.n_y
        x_u = np.full(self.n_u, float(u))
        for _ in range(max_steps):
            new = float(np.ravel(self.estimator.predict(np.concatenate([hist, x_u])[None, :]))[0])
            if abs(new - hist[0]) <= tol * max(1.0, abs(new)) and all(
                abs(h - new) <= 1e-6 * max(1.0, abs(new)) for h in hist
            ):
                return new
            hist = [new, *hist[:-1]]
        return float("nan")

    def static_curve(
        self, u_grid: ArrayLike, *, y_start: float | None = None
    ) -> dict[str, FloatArray]:
        """Steady-state output and local gain along a grid of inputs.

        Each point starts from the steady state of the previous one, so a
        model with several steady states is followed along one branch.
        """
        u_grid = np.asarray(u_grid, dtype=float)
        outputs, gains = np.empty(u_grid.size), np.empty(u_grid.size)
        last = y_start
        for i, u in enumerate(u_grid):
            y = self.steady_state(float(u), y_start=last)
            outputs[i] = y
            if np.isfinite(y):
                last = y
                gains[i] = self.local_arx(np.full(self.n_y, y), np.full(self.n_u, u))["gain"]
            else:
                gains[i] = np.nan
        return {"u": u_grid, "y": outputs, "gain": gains}


def select_orders(
    make_estimator: Callable[[], Any],
    y_train: ArrayLike,
    u_train: ArrayLike,
    y_valid: ArrayLike,
    u_valid: ArrayLike,
    *,
    n_y: Sequence[int] = (1, 2, 3),
    n_u: Sequence[int] = (1, 2),
    delay: Sequence[int] = (1,),
    clip: tuple[float, float] | None = None,
) -> list[dict[str, Any]]:
    """Compare model orders by the free-run error on a validation record.

    ``make_estimator`` returns a new, unfitted estimator at every call.  The
    result lists one record per combination, the best first.
    """
    results = []
    for ny in n_y:
        for nu in n_u:
            for d in delay:
                model = NARXModel(make_estimator(), n_y=ny, n_u=nu, delay=d).fit(y_train, u_train)
                error = model.free_run_rmse(y_valid, u_valid, clip=clip)
                results.append({"n_y": ny, "n_u": nu, "delay": d, "free_run_rmse": error})
    return sorted(results, key=lambda r: (not np.isfinite(r["free_run_rmse"]), r["free_run_rmse"]))
