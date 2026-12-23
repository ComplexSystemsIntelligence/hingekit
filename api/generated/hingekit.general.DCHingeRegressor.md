> Difference of two convex piecewise-linear functions. f(x) = max_j (plane_j) - max_l (plane_l).

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.DCHingeRegressor.html

# hingekit.general.DCHingeRegressor

classhingekit.general.DCHingeRegressor(*n_convex=3*, *n_concave=3*, ***, *n_restarts=5*, *alternations=30*, *max_nfev=300*, *ridge=0.0*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/general.html#DCHingeRegressor)

Bases: `_GHHBase`

Difference of two convex piecewise-linear functions.

`f(x)=max_j(plane_j)-max_l(plane_l)`. Every continuous piecewise-linear function can be written this way, and the two parts can be read separately: what pushes the output up, and what holds it back.

Parameters:

**n_convex, n_concave**int, default=3

Planes in the convex part and in the part that is subtracted.

**n_restarts, alternations, max_nfev, ridge, random_state**

As in [`GeneralizedHingeRegressor`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.GeneralizedHingeRegressor.html#hingekit.general.GeneralizedHingeRegressor).

Attributes:

**convex_, concave_**ndarray

Planes of the two parts. The model is `max(convex_@x_e)+min(concave_@x_e)`.

In the book

Explained in [Chapter 4, Sums, maxima and shared hinges](https://complexsystemsintelligence.github.io/hingekit/book/04-sums-maxima-and-shared-hinges.html). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use DCHingeRegressor

!

[Beyond the two-plane hinge: convex, difference-of-convex and adaptive models](https://complexsystemsintelligence.github.io/hingekit/auto_examples/06_generalised_and_adaptive.html)

Beyond the two-plane hinge: convex, difference-of-convex and adaptive models
