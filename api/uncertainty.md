> How far can a prediction be trusted? Intervals and error monitoring by region. A hinge model has a finite number of linear regions, and its error is rarely the same in all of them.

Source: https://complexsystemsintelligence.github.io/hingekit/api/uncertainty.html

# Uncertainty

How far can a prediction be trusted? Intervals and error monitoring by region.

A hinge model has a finite number of linear regions, and its error is rarely the same in all of them. The tools of this module use the regions as the natural groups:

- [`ConformalIntervals`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html#hingekit.uncertainty.ConformalIntervals) turns the residuals of a calibration set into prediction intervals with a finite-sample coverage guarantee (split conformal prediction), calibrated separately in every region that holds enough data;

- [`local_confidence_band()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.local_confidence_band.html#hingekit.uncertainty.local_confidence_band) gives the classical confidence band of the local linear model in every region;

- [`PerformanceMonitor`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.PerformanceMonitor.html#hingekit.uncertainty.PerformanceMonitor) compares the error of new labelled data with the reference error region by region, and watches a stream of errors for a sustained increase with the Page-Hinkley test.

Conformal intervals by region, confidence bands, monitoring of the prediction error.

## Classes

| [`ConformalIntervals`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html#hingekit.uncertainty.ConformalIntervals)(model, *[, alpha, ...]) | Prediction intervals of a fitted model by split conformal prediction. |
|---|---|
| [`PerformanceMonitor`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.PerformanceMonitor.html#hingekit.uncertainty.PerformanceMonitor)(model, *[, ...]) | Watch the prediction error of a model in use, region by region. |

## Functions

| [`local_confidence_band`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.local_confidence_band.html#hingekit.uncertainty.local_confidence_band)(model, X_train, ...[, ...]) | Half-width of the confidence band of the local linear model at `X`. |
|---|---|
