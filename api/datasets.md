> Synthetic data generators for examples, tests and benchmarks. Synthetic benchmark data. make_hammerstein ([n_samples, hold,...]) Hammerstein system: a static nonlinearity followed by linear dynamics.

Source: https://complexsystemsintelligence.github.io/hingekit/api/datasets.html

# Data sets

Synthetic data generators for examples, tests and benchmarks.

Synthetic benchmark data.

## Functions

| [`make_hammerstein`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_hammerstein.html#hingekit.datasets.make_hammerstein)([n_samples, hold, ...]) | Hammerstein system: a static nonlinearity followed by linear dynamics. |
|---|---|
| [`make_hinge`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_hinge.html#hingekit.datasets.make_hinge)([n_samples, noise, random_state]) | One-input data from a single hinge, `y=max(0.8x,-1.2x+1)` plus noise. |
| [`make_ph_process`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_ph_process.html#hingekit.datasets.make_ph_process)([n_samples, flow_range, ...]) | Identification record of the simulated pH process. |
| [`make_piecewise_classes`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_piecewise_classes.html#hingekit.datasets.make_piecewise_classes)([n_samples, ...]) | Two-input classification data with a piecewise-linear class boundary. |
| [`make_sinc_surface`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_sinc_surface.html#hingekit.datasets.make_sinc_surface)([n_samples, limit, noise, ...]) | Two-input radial sinc surface, $y = \sin(r)/r$ with $r = \sqrt{x_1^2 + x_2^2}$. |
| [`make_sine_product`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_sine_product.html#hingekit.datasets.make_sine_product)([n_samples, noise, ...]) | Two-input benchmark `y=3sin(x1)sin(x2)` on `[-3,3]^2` ("3DSin"). |
| [`make_water_heater`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_water_heater.html#hingekit.datasets.make_water_heater)([n_samples, flow, ...]) | Identification record of the simulated electrical water heater. |
