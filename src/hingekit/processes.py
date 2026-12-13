"""Process simulators for examples, tests and benchmarks.

One process lives here so far: an electrical water heater, a standard test
case for nonlinear identification and control because its gain changes
several-fold over the operating range.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import expm

from ._utils import FloatArray

__all__ = ["PHProcess", "WaterHeater"]


class WaterHeater:
    r"""Simulation model of a laboratory electrical water heater.

    Water flows through a pair of pipes that contain a cartridge heater.  The
    manipulated variable is the heating signal :math:`u \in [0, 1]` and the
    controlled variable is the outlet temperature.  The heater power is a
    static nonlinear function of the signal,

    .. math:: Q(u) = Q_M \left[u - \frac{\sin(2\pi u)}{2\pi}\right],

    followed by linear heat-transfer dynamics, so the process is of Hammerstein
    type: its gain is small near both ends of the input range and large in the
    middle.

    The model is the one described by Kenesei and Abonyi (2015): heat balances for
    the cartridge, the water and the pipe wall, with the pipe divided into
    compartments of equal volume.  Between two sampling instants the input is
    constant and the balances are linear, so the state is advanced with the
    exact matrix exponential rather than a numerical integrator.

    Parameters
    ----------
    flow : float, default=70.0
        Water flow rate in litres per hour.
    sample_time : float, default=2.0
        Sampling period in seconds.
    dead_time : float, default=4.0
        Transport delay of the heating signal in seconds; a multiple of
        ``sample_time``.
    n_compartments : int, default=8
    max_power : float, default=2017.0
        :math:`Q_M` in watts.
    inlet_temperature, ambient_temperature : float, default=11.8, 21.6
        In degrees Celsius.

    Attributes
    ----------
    state : ndarray of shape (3 * n_compartments,)
        Temperatures of the cartridge, the water and the wall, compartment by
        compartment along the pipe.
    output : float
        Current outlet temperature.

    Notes
    -----
    With the default settings the output at sample ``k`` responds to inputs up
    to ``u(k - 3)``: two samples of dead time plus the sampling delay.  A NARX
    model of the heater therefore uses ``delay=3``.

    References
    ----------
    T. Kenesei, J. Abonyi, *Interpretability of Computational Intelligence-Based
    Regression Models*, SpringerBriefs in Computer Science, Springer, 2015
    (appendix: model of the electrical water heater).

    Examples
    --------
    >>> from hingekit.processes import WaterHeater
    >>> heater = WaterHeater()
    >>> round(float(heater.static_output(0.5)), 1)
    24.9
    """

    # Physical parameters (Kenesei and Abonyi, 2015, appendix).
    # Heat capacities in J/K: volume [m3] * density [kg/m3] * specific heat [J/kg K].
    _C_CARTRIDGE = 4.82e-5 * 3650.0 * 1047.0
    _C_WATER = 1.16e-4 * 1000.0 * 4186.0
    _C_WALL = 7.37e-5 * 7850.0 * 502.0
    _WATER_RHO_CP = 1000.0 * 4186.0  # J/m3 K
    # Heat-transfer coefficient [W/m2 K] * surface [m2], in W/K.
    _UA_CARTRIDGE_WATER = 316.3 * 2.41e-2
    _UA_WATER_WALL = 1196.1 * 4.46e-2
    _UA_WALL_AMBIENT = 1015.9 * 5.36e-2

    def __init__(
        self,
        flow: float = 70.0,
        *,
        sample_time: float = 2.0,
        dead_time: float = 4.0,
        n_compartments: int = 8,
        max_power: float = 2017.0,
        inlet_temperature: float = 11.8,
        ambient_temperature: float = 21.6,
    ) -> None:
        if flow <= 0 or sample_time <= 0 or max_power <= 0:
            raise ValueError("flow, sample_time and max_power must be positive.")
        if n_compartments < 1:
            raise ValueError(f"n_compartments must be at least 1, got {n_compartments}.")
        n_delay = round(dead_time / sample_time)
        if dead_time < 0 or abs(n_delay * sample_time - dead_time) > 1e-9:
            raise ValueError("dead_time must be a non-negative multiple of sample_time.")
        self.flow = float(flow)
        self.sample_time = float(sample_time)
        self.dead_time = float(dead_time)
        self.n_compartments = int(n_compartments)
        self.max_power = float(max_power)
        self.inlet_temperature = float(inlet_temperature)
        self.ambient_temperature = float(ambient_temperature)
        self._n_delay = int(n_delay)

        n = self.n_compartments
        c_h, c_w, c_p = self._C_CARTRIDGE, self._C_WATER / n, self._C_WALL
        k1, k2, ke = self._UA_CARTRIDGE_WATER, self._UA_WATER_WALL, self._UA_WALL_AMBIENT
        stream = self.flow / 3.6e6 * self._WATER_RHO_CP  # litres per hour to W/K
        # dT/dt = A T + b_q Q + c, states ordered [cartridge, water, wall] x compartments
        A = np.zeros((3 * n, 3 * n))
        b_q = np.zeros(3 * n)
        c = np.zeros(3 * n)
        for i in range(n):
            h, w, p = i, n + i, 2 * n + i
            A[h, h], A[h, w], b_q[h] = -k1 / c_h, k1 / c_h, 1.0 / c_h
            A[w, w] = -(stream + (k1 + k2) / n) / c_w
            A[w, h], A[w, p] = (k1 / n) / c_w, (k2 / n) / c_w
            if i == 0:
                c[w] = stream * self.inlet_temperature / c_w
            else:
                A[w, w - 1] = stream / c_w
            A[p, w], A[p, p] = k2 / c_p, -(k2 + ke) / c_p
            c[p] = ke * self.ambient_temperature / c_p
        self._A, self._b_q, self._c = A, b_q, c
        # Exact zero-order-hold discretisation of the augmented system.
        M = np.zeros((3 * n + 2, 3 * n + 2))
        M[: 3 * n, : 3 * n], M[: 3 * n, 3 * n], M[: 3 * n, 3 * n + 1] = A, b_q, c
        E = expm(M * self.sample_time)
        self._Ad, self._Bd, self._Cd = E[: 3 * n, : 3 * n], E[: 3 * n, 3 * n], E[: 3 * n, 3 * n + 1]
        self._outlet = 2 * n - 1
        self.reset(0.0)

    def heating_power(self, u: ArrayLike) -> FloatArray:
        """Power of the cartridge heater in watts for the heating signal ``u``."""
        u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        return self.max_power * (u - np.sin(2.0 * np.pi * u) / (2.0 * np.pi))

    def steady_state(self, u: float) -> FloatArray:
        """State the process settles at when the heating signal is held at ``u``."""
        rhs = self._b_q * float(self.heating_power(u)) + self._c
        return np.asarray(np.linalg.solve(-self._A, rhs), dtype=float)

    def static_output(self, u: ArrayLike) -> FloatArray:
        """Steady-state outlet temperature for the heating signal ``u`` (vectorised)."""
        u = np.asarray(u, dtype=float)
        base = np.linalg.solve(-self._A, self._c)[self._outlet]
        gain = np.linalg.solve(-self._A, self._b_q)[self._outlet]
        return np.asarray(base + gain * self.heating_power(u), dtype=float)

    def reset(self, u: float = 0.0) -> float:
        """Put the process in the steady state of the heating signal ``u``; return the output."""
        self.state = self.steady_state(u)
        self._pending: deque[float] = deque([float(u)] * self._n_delay)
        return self.output

    @property
    def output(self) -> float:
        return float(self.state[self._outlet])

    def step(self, u: float) -> float:
        """Apply ``u`` for one sampling period and return the new outlet temperature.

        Values outside ``[0, 1]`` are clipped, as the actuator would do.
        """
        self._pending.append(float(np.clip(u, 0.0, 1.0)))
        delayed = self._pending.popleft()
        self.state = (
            self._Ad @ self.state + self._Bd * float(self.heating_power(delayed)) + self._Cd
        )
        return self.output

    def simulate(self, u: ArrayLike) -> FloatArray:
        """Apply the input sequence ``u`` and return the outlet temperature series.

        ``y[k]`` is the temperature at the instant ``u[k]`` is applied, so
        ``y[0]`` is the output before the call and the two series are aligned
        like measured data.  The process is left at the end of the sequence.
        """
        u = np.asarray(u, dtype=float).ravel()
        y = np.empty(u.shape[0])
        for k, value in enumerate(u):
            y[k] = self.output
            self.step(value)
        return y


class PHProcess:
    """Neutralisation of acetic acid with sodium hydroxide in a stirred tank.

    A stream of acetic acid and a stream of NaOH enter a tank of constant
    volume.  The manipulated variable is the flow rate of NaOH and the output
    is the pH of the tank.  The balances of sodium and of total acetate are
    linear; the pH follows from them through the acid-base equilibrium and
    electroneutrality, a cubic equation in the hydrogen ion concentration.
    The result is the classical titration curve: flat far from the
    equivalence point and very steep around it, so the gain of the process
    changes by orders of magnitude over a few litres per minute.

    The model and its parameters are those of Bhat and McAvoy (1990), as used
    by Kenesei and Abonyi (2015).

    Parameters
    ----------
    acid_flow : float, default=81.0
        Flow rate of acetic acid in litres per minute.
    volume : float, default=1000.0
        Volume of the tank in litres.
    acid_concentration, base_concentration : float, default=0.32, 0.05
        Inlet concentrations in mol per litre.
    sample_time : float, default=0.2
        Sampling period in minutes.

    Attributes
    ----------
    state : ndarray of shape (2,)
        Concentrations of sodium and of total acetate in the tank.
    output : float
        Current pH.
    """

    KA = 1.753e-5
    KW = 1e-14

    def __init__(
        self,
        acid_flow: float = 81.0,
        *,
        volume: float = 1000.0,
        acid_concentration: float = 0.32,
        base_concentration: float = 0.05,
        sample_time: float = 0.2,
    ) -> None:
        self.acid_flow = float(acid_flow)
        self.volume = float(volume)
        self.acid_concentration = float(acid_concentration)
        self.base_concentration = float(base_concentration)
        self.sample_time = float(sample_time)
        self.state = np.zeros(2)
        self.reset(515.0)

    def _targets(self, base_flow: float) -> tuple[FloatArray, float]:
        total = self.acid_flow + base_flow
        steady = (
            np.array(
                [base_flow * self.base_concentration, self.acid_flow * self.acid_concentration]
            )
            / total
        )
        return steady, total / self.volume

    def ph(self, sodium: ArrayLike, acetate: ArrayLike) -> FloatArray:
        """pH for given concentrations of sodium and total acetate (vectorised)."""
        sodium, acetate = np.broadcast_arrays(
            np.asarray(sodium, dtype=float), np.asarray(acetate, dtype=float)
        )
        out = np.empty(sodium.shape)
        for index in np.ndindex(sodium.shape):
            na, ac = float(sodium[index]), float(acetate[index])
            roots = np.roots(
                [1.0, self.KA + na, na * self.KA - ac * self.KA - self.KW, -self.KW * self.KA]
            )
            real = roots[np.abs(roots.imag) < 1e-9 * np.maximum(1.0, np.abs(roots.real))].real
            out[index] = -np.log10(real[real > 0].max())
        return out

    def static_output(self, base_flow: ArrayLike) -> FloatArray:
        """Steady-state pH for the NaOH flow rate ``base_flow`` (vectorised)."""
        flow = np.asarray(base_flow, dtype=float)
        total = self.acid_flow + flow
        return self.ph(
            flow * self.base_concentration / total, self.acid_flow * self.acid_concentration / total
        )

    def reset(self, base_flow: float = 515.0) -> float:
        """Put the tank in the steady state of ``base_flow``; return the pH."""
        self.state, _ = self._targets(float(base_flow))
        return self.output

    @property
    def output(self) -> float:
        return float(self.ph(self.state[0], self.state[1]))

    def step(self, base_flow: float) -> float:
        """Apply ``base_flow`` for one sampling period and return the new pH."""
        steady, rate = self._targets(float(base_flow))
        # Both balances are first-order with the same rate; the step is exact.
        self.state = steady + (self.state - steady) * np.exp(-rate * self.sample_time)
        return self.output

    def simulate(self, base_flow: ArrayLike) -> FloatArray:
        """Apply the sequence of flow rates and return the pH series."""
        return np.array([self.step(float(f)) for f in np.asarray(base_flow, dtype=float)])
