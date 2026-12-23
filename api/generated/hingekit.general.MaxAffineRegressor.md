> Convex (or concave) piecewise-linear regression: the maximum of n_pieces planes. Use it when the relation is known to be convex, such as a cost curve, or concave, such as a saturating yield.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.MaxAffineRegressor.html

# hingekit.general.MaxAffineRegressor

classhingekit.general.MaxAffineRegressor(*n_pieces=4*, ***, *convex=True*, *n_restarts=5*, *alternations=50*, *max_nfev=300*, *ridge=0.0*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/general.html#MaxAffineRegressor)

Bases: `_GHHBase`

Convex (or concave) piecewise-linear regression: the maximum of `n_pieces` planes.

Use it when the relation is known to be convex, such as a cost curve, or concave, such as a saturating yield. The shape then holds everywhere, by construction, also outside the data.

Parameters:

**n_pieces**int, default=4

**convex**bool, default=True

`False` fits the minimum of the planes, a concave function.

**n_restarts, alternations, max_nfev, ridge, random_state**

As in [`GeneralizedHingeRegressor`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.GeneralizedHingeRegressor.html#hingekit.general.GeneralizedHingeRegressor).

Attributes:

**planes_**ndarray of shape (n_pieces, n_features + 1)

In the book

Explained in [Chapter 4, Sums, maxima and shared hinges](https://complexsystemsintelligence.github.io/hingekit/book/04-sums-maxima-and-shared-hinges.html). Worked examples with parameter studies: [A sum of hinges from the first fit to the choice of its size](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch04_sums.html#sphx-glr-auto-examples-book-ch04-sums-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use MaxAffineRegressor

!

[Beyond the two-plane hinge: convex, difference-of-convex and adaptive models](https://complexsystemsintelligence.github.io/hingekit/auto_examples/06_generalised_and_adaptive.html)

Beyond the two-plane hinge: convex, difference-of-convex and adaptive models

!

[A sum of hinges from the first fit to the choice of its size](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch04_sums.html)

A sum of hinges from the first fit to the choice of its size
