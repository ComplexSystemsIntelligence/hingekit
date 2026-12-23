> Gain, poles and time constants of y(k) = sum a_i y(k-i) + sum b_j u(k-d-j+1). unit circle, the slowest first, Explained in Chapter 10, Dynamic systems, local linear models and predictive control.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.arx_properties.html

# hingekit.dynamics.arx_properties

hingekit.dynamics.arx_properties(*a*, *b*, *sample_time=1.0*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/dynamics.html#arx_properties)

Gain, poles and time constants of `y(k)=suma_iy(k-i)+sumb_ju(k-d-j+1)`.

Returns:

dict with

- `gain`: steady-state gain `sum(b)/(1-sum(a))` (`inf` if the

model integrates),

- `poles`: roots of `z^n-a_1z^(n-1)-...-a_n`,

- `stable`: whether all poles lie inside the unit circle,

- `time_constants`: `-sample_time/ln|p|` for the poles inside the

unit circle, the slowest first,

- `oscillatory`: whether a pole has an imaginary part or is negative.

In the book

Explained in [Chapter 10, Dynamic systems, local linear models and predictive control](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).
