"""Synthetic data generators for examples, tests and benchmarks."""

from __future__ import annotations

import numpy as np
from sklearn.utils import Bunch, check_random_state

from .._utils import FloatArray

__all__ = [
    "make_hammerstein",
    "make_hinge",
    "make_ph_process",
    "make_piecewise_classes",
    "make_sinc_surface",
    "make_sine_product",
    "make_water_heater",
]


def make_hinge(
    n_samples: int = 200,
    *,
    noise: float = 0.1,
    random_state: int | np.random.RandomState | None = None,
) -> tuple[FloatArray, FloatArray]:
    """One-input data from a single hinge, ``y = max(0.8 x, -1.2 x + 1)`` plus noise.

    The hinge is located at ``x = 0.5``.
    """
    rng = check_random_state(random_state)
    X = rng.uniform(-2.0, 3.0, size=(n_samples, 1))
    y = np.maximum(0.8 * X[:, 0], -1.2 * X[:, 0] + 1.0) + noise * rng.standard_normal(n_samples)
    return X, y


def make_sinc_surface(
    n_samples: int = 2000,
    *,
    limit: float = 8.0,
    noise: float = 0.0,
    random_state: int | np.random.RandomState | None = None,
) -> tuple[FloatArray, FloatArray]:
    r"""Two-input radial sinc surface, :math:`y = \sin(r)/r` with :math:`r = \sqrt{x_1^2 + x_2^2}`.

    Inputs are drawn uniformly from ``[-limit, limit]^2``.
    """
    rng = check_random_state(random_state)
    X = rng.uniform(-limit, limit, size=(n_samples, 2))
    r = np.sqrt((X**2).sum(axis=1) + 1e-12)
    y = np.sin(r) / r + noise * rng.standard_normal(n_samples)
    return X, y


def make_hammerstein(
    n_samples: int = 500,
    *,
    hold: int = 5,
    amplitude: float = 2.0,
    random_state: int | np.random.RandomState | None = None,
) -> Bunch:
    """Hammerstein system: a static nonlinearity followed by linear dynamics.

    ``v(k) = u(k)**2`` feeds the first-order system
    ``y(k+1) = 0.9 y(k) + 0.1 v(k)``.  The input is a random signal, uniform on
    ``[-amplitude, amplitude]``, held for ``hold`` samples.

    Returns
    -------
    Bunch with the series ``u`` and ``y`` of shape (n_samples,).
    """
    if n_samples < 1 or hold < 1:
        raise ValueError(f"n_samples and hold must be at least 1, got {n_samples} and {hold}.")
    rng = check_random_state(random_state)
    levels = rng.uniform(-amplitude, amplitude, size=int(np.ceil(n_samples / hold)))
    u = np.repeat(levels, hold)[:n_samples]
    y = np.zeros(n_samples)
    for k in range(n_samples - 1):
        y[k + 1] = 0.9 * y[k] + 0.1 * u[k] ** 2
    return Bunch(u=u, y=y, DESCR=make_hammerstein.__doc__)


def make_water_heater(
    n_samples: int = 1000,
    *,
    flow: float = 70.0,
    max_hold: int = 11,
    random_state: int | np.random.RandomState | None = None,
) -> Bunch:
    """Identification record of the simulated electrical water heater.

    The heating signal is a random staircase: every level is held for 1 to
    ``max_hold`` samples and drawn so that a quarter of the levels sit at each
    end of the range, which excites the low-gain regions as well as the middle
    one.  The record starts from the steady state of the first level.  See
    :class:`hingekit.processes.WaterHeater` for the process.

    Returns
    -------
    Bunch with the heating signal ``u`` and the outlet temperature ``y`` in
    degrees Celsius, both of shape (n_samples,), and ``sample_time`` in seconds.
    """
    from ..processes import WaterHeater

    if n_samples < 1 or max_hold < 1:
        raise ValueError(
            f"n_samples and max_hold must be at least 1, got {n_samples} and {max_hold}."
        )
    rng = check_random_state(random_state)
    u = np.empty(n_samples)
    k = 0
    while k < n_samples:
        hold = int(rng.randint(1, max_hold + 1))
        u[k : k + hold] = np.clip(2.0 * rng.uniform() - 0.5, 0.0, 1.0)
        k += hold
    heater = WaterHeater(flow)
    heater.reset(float(u[0]))
    y = heater.simulate(u)
    return Bunch(u=u, y=y, sample_time=heater.sample_time, DESCR=make_water_heater.__doc__)


def make_sine_product(
    n_samples: int = 3000,
    *,
    noise: float = 0.0,
    random_state: int | np.random.RandomState | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Two-input benchmark ``y = 3 sin(x1) sin(x2)`` on ``[-3, 3]^2`` ("3DSin").

    One of the synthetic sets of Kenesei and Abonyi (2013).
    """
    rng = check_random_state(random_state)
    X = rng.uniform(-3.0, 3.0, size=(n_samples, 2))
    y = 3.0 * np.sin(X[:, 0]) * np.sin(X[:, 1]) + noise * rng.standard_normal(n_samples)
    return X, y


def make_piecewise_classes(
    n_samples: int = 600,
    *,
    n_classes: int = 2,
    noise: float = 0.15,
    random_state: int | np.random.RandomState | None = None,
) -> tuple[FloatArray, np.ndarray]:
    """Two-input classification data with a piecewise-linear class boundary.

    The score ``g(x) = max(x1 + x2, 0.5 - x1 + 0.5 x2) - 1`` plus noise is cut
    into ``n_classes`` classes at its quantiles, so the boundaries between the
    classes are level lines of a hinge: bent lines that no single hyperplane
    follows.
    """
    rng = check_random_state(random_state)
    X = rng.uniform(-2.0, 2.0, size=(n_samples, 2))
    score = np.maximum(X[:, 0] + X[:, 1], 0.5 - X[:, 0] + 0.5 * X[:, 1]) - 1.0
    score = score + noise * rng.standard_normal(n_samples)
    edges = np.quantile(score, np.linspace(0.0, 1.0, n_classes + 1)[1:-1])
    return X, np.searchsorted(edges, score)


def make_ph_process(
    n_samples: int = 1500,
    *,
    flow_range: tuple[float, float] = (505.0, 525.0),
    max_hold: int = 30,
    random_state: int | np.random.RandomState | None = None,
) -> Bunch:
    """Identification record of the simulated pH process.

    The NaOH flow rate is a random staircase inside ``flow_range`` (litres per
    minute); every level is held for 1 to ``max_hold`` samples.  See
    :class:`hingekit.processes.PHProcess`.

    Returns
    -------
    Bunch with the flow rate ``u`` and the pH ``y``, both of shape
    (n_samples,), and ``sample_time`` in minutes.
    """
    from ..processes import PHProcess

    rng = check_random_state(random_state)
    u = np.empty(n_samples)
    k = 0
    while k < n_samples:
        hold = int(rng.randint(1, max_hold + 1))
        u[k : k + hold] = rng.uniform(*flow_range)
        k += hold
    process = PHProcess()
    process.reset(float(u[0]))
    y = process.simulate(u)
    return Bunch(u=u, y=y, sample_time=process.sample_time, DESCR=make_ph_process.__doc__)
