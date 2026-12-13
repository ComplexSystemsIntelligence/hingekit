"""Model predictive control with a locally linearised NARX model.

A piecewise-linear model is convenient for control because the linear model
that is valid at the current operating point can simply be read off.  At
every sampling instant the controller here does four things:

1. the nonlinear model predicts the *free response*, i.e. the future outputs
   if the input were held at its last value;
2. the local linear model supplies the step response, which describes the
   effect of future input moves;
3. a small quadratic programme finds the moves that minimise the predicted
   tracking error plus a penalty on the moves, subject to input constraints;
4. only the first move is applied (receding horizon).

Feedback comes from the internal model control scheme: the model runs in
parallel with the process, driven by the same inputs, and the filtered
difference between the measurement and the model output shifts the setpoint.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike

from ._qp import solve_qp
from ._utils import FloatArray

__all__ = ["PredictiveController", "arx_step_response", "local_linear_model", "run_closed_loop"]


class _Process(Protocol):
    @property
    def output(self) -> float: ...

    def step(self, u: float) -> float: ...


def arx_step_response(a: ArrayLike, b: ArrayLike, delay: int, horizon: int) -> FloatArray:
    r"""Step response of the linear difference equation behind a NARX regressor.

    For :math:`y(k) = \sum_{i=1}^{n_y} a_i\,y(k-i) + \sum_{j=0}^{n_u-1} b_j\,u(k-d-j)`
    the function returns :math:`s_1, \ldots, s_H`, where :math:`s_i` is the
    change of :math:`y(k+i)` caused by a unit step of the input at time
    :math:`k`.  The first ``delay - 1`` coefficients are zero.

    Parameters
    ----------
    a : array-like of shape (n_y,)
        Coefficients of the lagged outputs, newest first.
    b : array-like of shape (n_u,)
        Coefficients of the lagged inputs, newest first.
    delay : int
        Dead time ``d`` in samples, at least 1.
    horizon : int
        Number of coefficients ``H``.
    """
    a = np.atleast_1d(np.asarray(a, dtype=float))
    b = np.atleast_1d(np.asarray(b, dtype=float))
    if delay < 1:
        raise ValueError(f"delay must be at least 1, got {delay}.")
    if horizon < 1:
        raise ValueError(f"horizon must be at least 1, got {horizon}.")
    s = np.zeros(horizon)
    for i in range(1, horizon + 1):
        value = float(b[: max(0, min(b.size, i - delay + 1))].sum())
        for m in range(1, min(a.size, i - 1) + 1):
            value += a[m - 1] * s[i - m - 1]
        s[i - 1] = value
    return s


def local_linear_model(model: Any, x: ArrayLike, *, step: float = 1e-4) -> tuple[FloatArray, float]:
    """Affine model ``y ~ coef @ x + intercept`` of a regressor around the point ``x``.

    Models with a ``local_models`` method (the hinge models and the sigmoid
    network of this package) and fitted linear models return their exact local
    model.  For any other regressor with a ``predict`` method the gradient is
    estimated by central differences with relative step ``step``.

    ``coef_`` and ``intercept_`` are taken as the model only if they reproduce
    ``predict``.  A generalised linear model with a link function, such as a
    Poisson regressor, has both attributes but predicts something else; it is
    linearised by differences like any other model.
    """
    x = np.asarray(x, dtype=float).ravel()
    if hasattr(model, "local_models"):
        coef, intercept = model.local_models(x[None, :])
        return np.asarray(coef[0], dtype=float), float(intercept[0])
    h = step * np.maximum(np.abs(x), 1.0)
    if hasattr(model, "coef_") and hasattr(model, "intercept_"):
        coef = np.asarray(model.coef_, dtype=float).ravel()
        if coef.size == x.size:
            intercept = float(np.ravel(model.intercept_)[0])
            probe = np.vstack([x, x + h])
            predicted = np.asarray(model.predict(probe), dtype=float).ravel()
            affine = probe @ coef + intercept
            if np.allclose(affine, predicted, rtol=1e-8, atol=1e-10):
                return coef, intercept
    points = np.vstack([x + np.diag(h), x - np.diag(h), x[None, :]])
    values = np.asarray(model.predict(points), dtype=float).ravel()
    n = x.size
    coef = (values[:n] - values[n : 2 * n]) / (2.0 * h)
    return coef, float(values[-1] - coef @ x)


class PredictiveController:
    r"""Receding-horizon controller built on a NARX model and its local linearisation.

    The cost minimised at every sampling instant is

    .. math::

        J = \sum_{j=1}^{H_p} \bigl(w(k+j) - \hat y(k+j)\bigr)^2
            + \lambda \sum_{j=1}^{H_c} \Delta u(k+j-1)^2,

    with the prediction :math:`\hat{\mathbf y} = \mathbf S\,\Delta\mathbf u + \mathbf p`
    split into the effect of the future moves (step-response matrix
    :math:`\mathbf S` of the local linear model) and the free response
    :math:`\mathbf p` of the nonlinear model.

    Parameters
    ----------
    model : fitted regressor
        One-step-ahead NARX model with a ``predict`` method.  Its regressors
        must be laid out as by :func:`hingekit.narx_regressors`.
    n_y, n_u, delay : int
        Orders and dead time of the model.
    horizon : int, default=9
        Prediction horizon :math:`H_p`.
    control_horizon : int, default=2
        Number of free input moves :math:`H_c`.
    move_penalty : float, default=1.0
        Weight :math:`\lambda` on the squared input moves.
    error_filter : float in (0, 1], default=0.95
        Coefficient :math:`\alpha` of the first-order filter
        :math:`e_f(k) = \alpha\,e(k) + (1-\alpha)\,e_f(k-1)` applied to the
        model error :math:`e(k) = y(k) - y_m(k)`, where :math:`y_m` is the
        output of the model running in parallel with the process.  The
        filtered error shifts the setpoint; it is the only feedback path, and
        it removes the steady-state offset of an imperfect model.  Smaller
        values make the loop slower and more robust.
    u_bounds : tuple (low, high), default=(0.0, 1.0)
        Limits of the manipulated variable.
    max_move : float, optional
        Limit on the size of a single move.

    Notes
    -----
    Because the internal model is simulated on its own outputs, it has to be
    stable in free run; check that with :func:`hingekit.free_run` before
    closing the loop.

    Attributes
    ----------
    error_ : float
        Current filtered model error.
    gain_ : float
        Steady-state gain of the local linear model used at the last call.
    """

    def __init__(
        self,
        model: Any,
        *,
        n_y: int,
        n_u: int,
        delay: int,
        horizon: int = 9,
        control_horizon: int = 2,
        move_penalty: float = 1.0,
        error_filter: float = 0.95,
        u_bounds: tuple[float, float] = (0.0, 1.0),
        max_move: float | None = None,
    ) -> None:
        if n_y < 0 or n_u < 1:
            raise ValueError("n_y must be non-negative and n_u at least 1.")
        if delay < 1:
            raise ValueError(f"delay must be at least 1, got {delay}.")
        if horizon < delay:
            raise ValueError("horizon must be at least as long as the dead time.")
        if not 1 <= control_horizon <= horizon:
            raise ValueError("control_horizon must lie between 1 and horizon.")
        if move_penalty < 0:
            raise ValueError(f"move_penalty must be non-negative, got {move_penalty}.")
        if not 0.0 < error_filter <= 1.0:
            raise ValueError(f"error_filter must lie in (0, 1], got {error_filter}.")
        if u_bounds[0] >= u_bounds[1]:
            raise ValueError("u_bounds must be an increasing pair.")
        if max_move is not None and max_move <= 0:
            raise ValueError(f"max_move must be positive, got {max_move}.")
        self.model = model
        self.n_y, self.n_u, self.delay = int(n_y), int(n_u), int(delay)
        self.horizon = int(horizon)
        self.control_horizon = int(control_horizon)
        self.move_penalty = float(move_penalty)
        self.error_filter = float(error_filter)
        self.u_bounds = (float(u_bounds[0]), float(u_bounds[1]))
        self.max_move = None if max_move is None else float(max_move)
        self.lag = max(self.n_y, self.delay + self.n_u - 1)
        self.reset()

    def reset(self) -> None:
        """Forget the internal model state and the filtered model error."""
        self.error_ = 0.0
        self.gain_ = float("nan")
        self._model_outputs: list[float] | None = None

    def _predict(self, row: FloatArray) -> float:
        return float(np.ravel(self.model.predict(row[None, :]))[0])

    def control(
        self,
        y_history: Sequence[float],
        u_history: Sequence[float],
        setpoint: float | ArrayLike,
    ) -> float:
        """Compute the input to apply now.

        The controller carries the state of its internal model, so the method
        has to be called once per sampling instant, in order; call
        :meth:`reset` before starting a new run.

        Parameters
        ----------
        y_history : sequence of float
            Measured outputs up to and including the current one, newest last.
        u_history : sequence of float
            Inputs applied so far, newest last; its last element is the input
            of the previous sampling instant.
        setpoint : float or array-like
            Reference for the output.  A scalar is held over the prediction
            horizon.  A sequence gives the references for the coming sampling
            instants ``k+1, k+2, ...`` (its last value is held if it is shorter
            than the horizon), which lets the controller act ahead of a known
            setpoint change.

        Returns
        -------
        float
            The input for the current sampling instant, within ``u_bounds``.
        """
        y_past = np.asarray(y_history, dtype=float).ravel()
        u_past = np.asarray(u_history, dtype=float).ravel()
        if y_past.size < self.lag or u_past.size < self.lag:
            raise ValueError(
                f"The model needs {self.lag} past outputs and inputs; got "
                f"{y_past.size} and {u_past.size}."
            )
        u_prev = float(u_past[-1])
        H = self.horizon

        if self._model_outputs is None:
            # The internal model starts on the measurements.
            self._model_outputs = [float(v) for v in y_past[-max(self.lag, 1) :]]
        else:
            # Advance the internal model by one step with the inputs that were applied,
            # then compare it with the new measurement (internal model control).
            past = self._model_outputs
            row = [past[-i] for i in range(1, self.n_y + 1)]
            row += [float(u_past[-(self.delay + j)]) for j in range(self.n_u)]
            past.append(self._predict(np.array(row)))
            del past[: -max(self.lag, 1)]
            error = float(y_past[-1]) - past[-1]
            self.error_ = self.error_filter * error + (1.0 - self.error_filter) * self.error_

        # Time index 0 is the current instant k: y_line[now_y] is the model's y(k) and
        # u_line[now_u] is u(k); future inputs are held at u(k-1) for the free response.
        y_line = np.concatenate([self._model_outputs, np.empty(H)])
        u_line = np.concatenate([u_past, np.full(H, u_prev)])
        now_y, now_u = len(self._model_outputs) - 1, u_past.size

        def regressor(t: int) -> FloatArray:
            """Regressor that predicts y(k + t)."""
            ys = [y_line[now_y + t - i] for i in range(1, self.n_y + 1)]
            us = [u_line[now_u + t - self.delay - j] for j in range(self.n_u)]
            return np.array(ys + us)

        coef, _ = local_linear_model(self.model, regressor(1))
        a, b = coef[: self.n_y], coef[self.n_y : self.n_y + self.n_u]
        denominator = 1.0 - float(a.sum())
        self.gain_ = float(b.sum()) / denominator if abs(denominator) > 1e-12 else float("inf")

        free = np.empty(H)
        for t in range(1, H + 1):
            free[t - 1] = y_line[now_y + t] = self._predict(regressor(t))

        s = arx_step_response(a, b, self.delay, H)
        Hc = self.control_horizon
        S = np.zeros((H, Hc))
        for j in range(Hc):
            S[j:, j] = s[: H - j]
        reference = np.atleast_1d(np.asarray(setpoint, dtype=float)).ravel()[:H]
        if reference.size == 0:
            raise ValueError("setpoint must hold at least one value.")
        reference = np.concatenate([reference, np.full(H - reference.size, reference[-1])])
        # The setpoint is shifted by the filtered model error.
        target = reference - self.error_ - free
        hessian = S.T @ S + self.move_penalty * np.eye(Hc)
        lower = np.tril(np.ones((Hc, Hc)))
        A = [lower, -lower]
        low, high = self.u_bounds
        room_up, room_down = np.full(Hc, high - u_prev), np.full(Hc, u_prev - low)
        if self.max_move is not None:
            # An input that starts outside its bounds returns to them at max_move per
            # step; the move limit is not given up to get there at once.
            reach = self.max_move * np.arange(1, Hc + 1)
            room_up, room_down = np.maximum(room_up, -reach), np.maximum(room_down, -reach)
            A += [np.eye(Hc), -np.eye(Hc)]
            low, high = min(low, u_prev + self.max_move), max(high, u_prev - self.max_move)
        limits = [room_up, room_down]
        if self.max_move is not None:
            limits += [np.full(Hc, self.max_move)] * 2
        moves = solve_qp(hessian, S.T @ target, np.vstack(A), np.concatenate(limits))
        return float(np.clip(u_prev + moves[0], low, high))


def run_closed_loop(
    controller: PredictiveController,
    process: _Process,
    setpoint: ArrayLike,
    *,
    u_start: float,
    preview: bool = False,
) -> tuple[FloatArray, FloatArray]:
    """Run ``controller`` against ``process`` along a setpoint sequence.

    The process must offer an ``output`` attribute with the current
    measurement and a ``step(u)`` method that applies an input for one
    sampling period, as :class:`hingekit.processes.WaterHeater` does.  The
    process is taken as it is; put it in the desired initial state beforehand.
    ``u_start`` is the input that was applied before the run and fills the
    controller's input history.  With ``preview=True`` the controller is given
    the coming setpoints over its prediction horizon instead of the current
    one, as a controller with a known reference trajectory would be.

    Returns
    -------
    y, u : ndarray of shape (n_steps,)
        Measured output at every instant and the input applied at that instant.
    """
    setpoint = np.asarray(setpoint, dtype=float).ravel()
    controller.reset()
    y_history = [float(process.output)] * controller.lag
    u_history = [float(u_start)] * controller.lag
    y = np.empty(setpoint.size)
    u = np.empty(setpoint.size)
    for k, reference in enumerate(setpoint):
        y[k] = float(process.output)
        y_history.append(y[k])
        future = setpoint[k + 1 : k + 1 + controller.horizon] if preview else setpoint[k : k + 1]
        u[k] = controller.control(y_history, u_history, future if future.size else reference)
        process.step(u[k])
        u_history.append(u[k])
    return y, u
