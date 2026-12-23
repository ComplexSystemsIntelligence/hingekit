> A sum of hinges for several outputs that share the hinges. y_o(x) = x_e^T theta_o + sum_k c_ok max(0, x_e^T w_k) for every output o.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.MultiOutputHingeRegressor.html

# hingekit.lattice.MultiOutputHingeRegressor

classhingekit.lattice.MultiOutputHingeRegressor(*n_hinges=4*, ***, *n_restarts=3*, *max_nfev=200*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/lattice.html#MultiOutputHingeRegressor)

Bases: `MultiOutputMixin`, [`RegressorMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.RegressorMixin.html#sklearn.base.RegressorMixin), [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

A sum of hinges for several outputs that share the hinges.

`y_o(x)=x_e^Ttheta_o+sum_kc_okmax(0,x_e^Tw_k)` for every output `o`. The hinges `w_k` are common, so all outputs change their local model at the same boundaries and the model has one set of linear regions; only the weights `c_ok` and the linear parts differ. For fixed hinges the weights follow from least squares, so only the hinges are searched (variable projection).

Parameters:

**n_hinges**int, default=4

**n_restarts**int, default=3

**max_nfev**int, default=200

**random_state**int, RandomState instance or None, default=None

Attributes:

**hinges_**ndarray of shape (n_hinges, n_features + 1)

**coef_**ndarray of shape (n_outputs, n_features + 1 + n_hinges)

Per output: the linear part (intercept last), then the hinge weights.

**cost_**float

active(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/lattice.html#MultiOutputHingeRegressor.active)

Boolean matrix of shape `(n_samples,n_hinges)`: which hinges are active.

local_models(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/lattice.html#MultiOutputHingeRegressor.local_models)

Local models of all outputs.

Returns `(coef,intercept)` with shapes `(n_samples,n_outputs,n_features)` and `(n_samples,n_outputs)`.

In the book

Explained in [Chapter 4, Sums, maxima and shared hinges](https://complexsystemsintelligence.github.io/hingekit/book/04-sums-maxima-and-shared-hinges.html). Worked examples with parameter studies: [A sum of hinges from the first fit to the choice of its size](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch04_sums.html#sphx-glr-auto-examples-book-ch04-sums-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use MultiOutputHingeRegressor

!

[Three more members of the family: EHH networks, PARC, and shared hinges](https://complexsystemsintelligence.github.io/hingekit/auto_examples/14_ehh_parc_multioutput.html)

Three more members of the family: EHH networks, PARC, and shared hinges

!

[A sum of hinges from the first fit to the choice of its size](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch04_sums.html)

A sum of hinges from the first fit to the choice of its size
