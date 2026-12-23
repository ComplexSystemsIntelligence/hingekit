> Sum of generalised hinges: every unit is the max or min of several planes. Planes per unit. order=2 gives ordinary hinges; n_features + 1 is enough to represent every continuous piecewise-linear function.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.GeneralizedHingeRegressor.html

# hingekit.general.GeneralizedHingeRegressor

classhingekit.general.GeneralizedHingeRegressor(*n_units=2*, ***, *order=3*, *signs='alternate'*, *n_restarts=5*, *alternations=30*, *max_nfev=300*, *ridge=0.0*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/general.html#GeneralizedHingeRegressor)

Bases: `_GHHBase`

Sum of generalised hinges: every unit is the max or min of several planes.

Parameters:

**n_units**int, default=2

Number of units `M`.

**order**int, default=3

Planes per unit. `order=2` gives ordinary hinges; `n_features+1` is enough to represent every continuous piecewise-linear function.

**signs**{“auto”, “alternate”} or sequence of +1/-1, default=”alternate”

`"alternate"` makes the units convex, concave, convex, …; `"auto"` draws the signs anew at every start.

**n_restarts**int, default=5

**alternations**int, default=30

Alternating least-squares steps before the joint refinement.

**max_nfev**int, default=300

Residual evaluations of the joint refinement per start.

**ridge**float, default=0.0

Ridge penalty on all parameters, in standardised variables. A tiny value is always added: planes can be shifted between units without changing the function, and the penalty picks one of the equal fits.

**random_state**int, RandomState instance or None, default=None

Attributes:

**pieces_**list of ndarray of shape (order, n_features + 1)

The planes of every unit, intercept last.

**signs_**ndarray of shape (n_units,)

+1 for a unit that is a maximum, -1 for a minimum.

**cost_**float

Sum of squared errors of the fit that was kept.

References

S. Wang, X. Sun, “Generalization of hinging hyperplanes”, IEEE Trans. Information Theory 51(12), 4425-4431, 2005.

In the book

Explained in [Chapter 4, Sums, maxima and shared hinges](https://complexsystemsintelligence.github.io/hingekit/book/04-sums-maxima-and-shared-hinges.html). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).
