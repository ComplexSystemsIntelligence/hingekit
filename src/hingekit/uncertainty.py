"""How far can a prediction be trusted?  Intervals and error monitoring by region.

A hinge model has a finite number of linear regions, and its error is rarely
the same in all of them.  The tools of this module use the regions as the
natural groups:

* :class:`ConformalIntervals` turns the residuals of a calibration set into
  prediction intervals with a finite-sample coverage guarantee (split conformal
  prediction), calibrated separately in every region that holds enough data;
* :func:`local_confidence_band` gives the classical confidence band of the
  local linear model in every region;
* :class:`PerformanceMonitor` compares the error of new labelled data with the
  reference error region by region, and watches a stream of errors for a
  sustained increase with the Page-Hinkley test.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from ._utils import FloatArray
from .analysis import region_ids

__all__ = ["ConformalIntervals", "PerformanceMonitor", "local_confidence_band"]


def _quantile(scores: FloatArray, alpha: float) -> float:
    """The conformal quantile: the ceil((n+1)(1-alpha))-th smallest score."""
    n = scores.size
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    return float(np.sort(scores)[k - 1]) if k <= n else float("inf")


class ConformalIntervals:
    """Prediction intervals of a fitted model by split conformal prediction.

    The absolute residuals of a calibration set that the model has not seen
    give the half-width of the interval.  With ``by_region=True`` every linear
    region with at least ``min_region`` calibration samples gets its own
    half-width, so the intervals are wide where the model is poor and narrow
    where it is good; the other regions use the half-width of all data.

    For exchangeable data the interval contains a new observation with
    probability at least ``1 - alpha``, overall or, with ``by_region``, within
    every region that was calibrated on its own.

    Parameters
    ----------
    model : fitted estimator with ``predict``
    alpha : float, default=0.1
        Miscoverage level; ``0.1`` asks for 90 % intervals.
    by_region : bool, default=True
    min_region : int, default=30

    Attributes
    ----------
    width_ : float
        Half-width from all calibration data.
    region_width_ : dict
        Half-width of every region calibrated on its own.
    """

    def __init__(
        self, model: Any, *, alpha: float = 0.1, by_region: bool = True, min_region: int = 30
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie between 0 and 1.")
        self.model, self.alpha = model, float(alpha)
        self.by_region, self.min_region = bool(by_region), int(min_region)

    def fit(self, X_cal: ArrayLike, y_cal: ArrayLike) -> ConformalIntervals:
        """Calibrate on data that was not used to fit the model."""
        X = np.asarray(X_cal, dtype=float)
        scores = np.abs(np.asarray(y_cal, dtype=float) - self.model.predict(X))
        self.width_ = _quantile(scores, self.alpha)
        self.region_width_: dict[str, float] = {}
        if self.by_region:
            ids = region_ids(self.model, X)
            for key in np.unique(ids):
                part = scores[ids == key]
                if part.size >= self.min_region:
                    width = _quantile(part, self.alpha)
                    if np.isfinite(width):
                        self.region_width_[str(key)] = width
        return self

    def widths(self, X: ArrayLike) -> FloatArray:
        """Half-width of the interval at every row of ``X``."""
        X = np.asarray(X, dtype=float)
        out = np.full(X.shape[0], self.width_)
        if self.region_width_:
            ids = region_ids(self.model, X)
            for key, width in self.region_width_.items():
                out[ids == key] = width
        return out

    def predict(self, X: ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return ``(prediction, lower, upper)``."""
        centre = np.asarray(self.model.predict(X), dtype=float)
        half = self.widths(X)
        return centre, centre - half, centre + half

    def coverage(self, X: ArrayLike, y: ArrayLike) -> float:
        """Share of the observations ``y`` that fall inside their intervals."""
        _, low, high = self.predict(X)
        yv = np.asarray(y, dtype=float)
        return float(np.mean((yv >= low) & (yv <= high)))


def local_confidence_band(
    model: Any, X_train: ArrayLike, y_train: ArrayLike, X: ArrayLike, *, level: float = 0.95
) -> FloatArray:
    """Half-width of the confidence band of the local linear model at ``X``.

    Within a region the model is a linear regression on the training samples
    of that region.  With the residual variance ``s^2`` of the region and its
    extended regressors ``X_e``, the mean prediction at ``x`` has the standard
    error ``s sqrt(x_e^T (X_e^T X_e)^-1 x_e)``, and the band is that times the
    Student quantile.  The band treats the hinges as fixed, so it describes
    the uncertainty of the local planes and not that of the region boundaries.

    Returns
    -------
    ndarray of shape (n_samples,)
        ``nan`` where the region of the row holds fewer training samples than
        two more than the number of parameters of a plane.
    """
    Xt, yt = np.asarray(X_train, dtype=float), np.asarray(y_train, dtype=float)
    Xq = np.asarray(X, dtype=float)
    train_ids, query_ids = region_ids(model, Xt), region_ids(model, Xq)
    residual = yt - model.predict(Xt)
    p = Xt.shape[1] + 1
    out = np.full(Xq.shape[0], np.nan)
    for key in np.unique(query_ids):
        members = train_ids == key
        n = int(members.sum())
        if n < p + 2:
            continue
        Xe = np.column_stack([Xt[members], np.ones(n)])
        s2 = float(residual[members] @ residual[members]) / (n - p)
        inverse = np.linalg.pinv(Xe.T @ Xe)
        rows = query_ids == key
        Qe = np.column_stack([Xq[rows], np.ones(int(rows.sum()))])
        leverage = np.einsum("ij,jk,ik->i", Qe, inverse, Qe)
        out[rows] = stats.t.ppf(0.5 + level / 2.0, n - p) * np.sqrt(s2 * leverage)
    return out


class PerformanceMonitor:
    """Watch the prediction error of a model in use, region by region.

    :class:`~hingekit.mlops.DriftMonitor` watches the inputs and needs no
    labels.  When the true outputs arrive, this monitor answers the next
    question: has the model become worse, and where?

    Parameters
    ----------
    model : fitted estimator
    ratio_threshold : float, default=1.5
        A region is flagged when its RMSE on new data exceeds this multiple
        of its reference RMSE.
    delta, threshold : float
        Tolerance and alarm level of the Page-Hinkley test on the stream of
        absolute errors, both in units of the reference standard deviation of
        the absolute error.
    min_region : int, default=20
        Regions with fewer new samples are reported but not flagged.

    Attributes
    ----------
    reference_rmse_ : float
    region_rmse_ : dict
    """

    def __init__(
        self,
        model: Any,
        *,
        ratio_threshold: float = 1.5,
        delta: float = 0.5,
        threshold: float = 25.0,
        min_region: int = 20,
    ) -> None:
        self.model = model
        self.ratio_threshold, self.min_region = float(ratio_threshold), int(min_region)
        self.delta, self.threshold = float(delta), float(threshold)

    def fit(self, X: ArrayLike, y: ArrayLike) -> PerformanceMonitor:
        """Store the reference errors, ideally from held-out data."""
        X = np.asarray(X, dtype=float)
        error = np.asarray(y, dtype=float) - self.model.predict(X)
        ids = region_ids(self.model, X)
        self.reference_rmse_ = float(np.sqrt(np.mean(error**2)))
        self.region_rmse_ = {
            str(k): float(np.sqrt(np.mean(error[ids == k] ** 2))) for k in np.unique(ids)
        }
        absolute = np.abs(error)
        self._mean, self._scale = float(absolute.mean()), float(absolute.std() + 1e-12)
        self.reset()
        return self

    def reset(self) -> None:
        """Restart the Page-Hinkley statistic, for example after a model update."""
        self._cumulative, self._minimum, self.n_seen_ = 0.0, 0.0, 0
        self.alarm_at_: int | None = None

    def update(self, X: ArrayLike, y: ArrayLike) -> bool:
        """Feed new labelled samples to the Page-Hinkley test; return the alarm state."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        absolute = np.abs(np.atleast_1d(np.asarray(y, dtype=float)) - self.model.predict(X))
        for value in absolute:
            self.n_seen_ += 1
            self._cumulative += (value - self._mean) / self._scale - self.delta
            self._minimum = min(self._minimum, self._cumulative)
            if self.alarm_at_ is None and self._cumulative - self._minimum > self.threshold:
                self.alarm_at_ = self.n_seen_
        return self.alarm_at_ is not None

    def check(self, X: ArrayLike, y: ArrayLike) -> dict[str, Any]:
        """Compare a batch of new labelled data with the reference, region by region."""
        X = np.asarray(X, dtype=float)
        error = np.asarray(y, dtype=float) - self.model.predict(X)
        ids = region_ids(self.model, X)
        rows = []
        for key in np.unique(ids):
            part = error[ids == key]
            reference = self.region_rmse_.get(str(key))
            new = float(np.sqrt(np.mean(part**2)))
            ratio = new / reference if reference else float("nan")
            rows.append(
                {
                    "region": str(key),
                    "n_samples": int(part.size),
                    "reference_rmse": reference,
                    "rmse": new,
                    "ratio": ratio,
                    "flag": bool(
                        part.size >= self.min_region
                        and (reference is None or ratio > self.ratio_threshold)
                    ),
                }
            )
        overall = float(np.sqrt(np.mean(error**2)))
        return {
            "rmse": overall,
            "reference_rmse": self.reference_rmse_,
            "ratio": overall / self.reference_rmse_,
            "degraded": bool(overall > self.ratio_threshold * self.reference_rmse_),
            "regions": rows,
            "flagged_regions": [r["region"] for r in rows if r["flag"]],
        }
