> Dynamic models with a structure: Hammerstein, Wiener, and fitting to the free run. A NARX model built on a hinge model (NARXModel) is general, and it is fitted to the one-step-ahead error.

Source: https://complexsystemsintelligence.github.io/hingekit/api/structured.html

# Structured dynamics

Dynamic models with a structure: Hammerstein, Wiener, and fitting to the free run.

A NARX model built on a hinge model ([`NARXModel`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html#hingekit.dynamics.NARXModel)) is general, and it is fitted to the one-step-ahead error. This module adds what a process engineer often knows or wants beyond that:

- [`HammersteinModel`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.HammersteinModel.html#hingekit.structured.HammersteinModel): a static piecewise-linear curve of the input, followed by linear dynamics;

- [`WienerModel`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.WienerModel.html#hingekit.structured.WienerModel): linear dynamics followed by a static piecewise-linear curve of its output;

- [`fit_simulation()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.fit_simulation.html#hingekit.structured.fit_simulation): re-estimation of the planes of a NARX hinge model so that the *free run* follows the record, not only the next sample.

The static curves are sums of one-input hinges, `f(v)=w_0v+sum_mw_mmax(0,v-kappa_m)`, with knots `kappa_m`.

Hammerstein and Wiener models; fitting a model to its free run.

## Classes

| [`HammersteinModel`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.HammersteinModel.html#hingekit.structured.HammersteinModel)([n_knots, n_y, n_u, delay, ...]) | Static piecewise-linear nonlinearity of the input, then linear dynamics. |
|---|---|
| [`WienerModel`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.WienerModel.html#hingekit.structured.WienerModel)([n_knots, n_y, n_u, delay, ...]) | Linear dynamics, then a static piecewise-linear nonlinearity of its output. |

## Functions

| [`fit_simulation`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.fit_simulation.html#hingekit.structured.fit_simulation)(model, y, u, *[, max_nfev, ...]) | Re-estimate the planes of a fitted NARX hinge model on the free-run error. |
|---|---|
