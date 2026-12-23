> Helpers for identifying and simulating NARX models of dynamic systems. A nonlinear autoregressive model with exogenous input predicts the next output from past outputs and inputs,

Source: https://complexsystemsintelligence.github.io/hingekit/api/dynamics.html

# Dynamic models

Helpers for identifying and simulating NARX models of dynamic systems.

A nonlinear autoregressive model with exogenous input predicts the next output from past outputs and inputs,

y(k) = f(y(k-1), …, y(k-n_y), u(k-d), …, u(k-d-n_u+1)),

so any static regressor in this package becomes a dynamic model once the data are arranged into lagged regressors.

NARX regressors, free-run simulation, local ARX properties, order selection.

## Classes

| [`NARXModel`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel)(estimator, *[, n_y, n_u, delay, ...]) | A static regressor used as a dynamic model. |
|---|---|

## Functions

| [`arx_properties`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.arx_properties.html#hingekit.dynamics.arx_properties)(a, b[, sample_time]) | Gain, poles and time constants of `y(k)=suma_iy(k-i)+sumb_ju(k-d-j+1)`. |
|---|---|
| [`free_run`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.free_run.html#hingekit.dynamics.free_run)(predict, y_init[, u, n_y, n_u, ...]) | Simulate a NARX model on its own predictions (free run, parallel model). |
| [`narx_regressors`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.narx_regressors.html#hingekit.dynamics.narx_regressors)(y[, u, n_y, n_u, delay]) | Arrange a measured series into NARX regressors and targets. |
| [`select_orders`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.select_orders.html#hingekit.dynamics.select_orders)(make_estimator, y_train, ...) | Compare model orders by the free-run error on a validation record. |
