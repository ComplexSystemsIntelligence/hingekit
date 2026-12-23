> Step response of the linear difference equation behind a NARX regressor. For y(k) = Σ_i=1^n_y a_i,y(k-i) + Σ_j=0^n_u-1 b_j,u(k-d-j) the function returns s_1, …, s_H, where s_i is the change of y(k+i) caused by a unit step of the…

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.arx_step_response.html

# hingekit.control.arx_step_response

hingekit.control.arx_step_response(*a*, *b*, *delay*, *horizon*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/control.html#arx_step_response)

Step response of the linear difference equation behind a NARX regressor.

For $y(k) = \sum_{i=1}^{n_y} a_i\,y(k-i) + \sum_{j=0}^{n_u-1} b_j\,u(k-d-j)$ the function returns $s_1, \ldots, s_H$, where $s_i$ is the change of $y(k+i)$ caused by a unit step of the input at time $k$. The first `delay-1` coefficients are zero.

Parameters:

**a**array-like of shape (n_y,)

Coefficients of the lagged outputs, newest first.

**b**array-like of shape (n_u,)

Coefficients of the lagged inputs, newest first.

**delay**int

Dead time `d` in samples, at least 1.

**horizon**int

Number of coefficients `H`.

In the book

Explained in [Chapter 10, Dynamic systems, local linear models and predictive control](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).
