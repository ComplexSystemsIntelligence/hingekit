> Identify one hinging hyperplane by constrained fuzzy c-regression. The functional Σ_i=1^2Σ_k μ_ik^m (y_k - x_e,k^Tθ_i)^2 guides the search, which alternates between a quadratic programme for the plane parameters and an update of…

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.fit_hinge.html

# hingekit.hinge.fit_hinge

hingekit.hinge.fit_hinge(*X*, *y*, ***, *m=2.0*, *max_iter=50*, *tol=1e-06*, *n_init=3*, *init='gk'*, *estimation='local'*, *orientation='objective'*, *refine_steps=5*, *min_side=None*, *constraints=None*, *equality_constraints=None*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/hinge.html#fit_hinge)

Identify one hinging hyperplane by constrained fuzzy c-regression.

The functional $\sum_{i=1}^{2}\sum_k \mu_{ik}^m (y_k - x_{e,k}^T\theta_i)^2$ guides the search, which alternates between a quadratic programme for the plane parameters and an update of the memberships. The programme carries the *crossing constraint*: the membership-weighted centres of the two clusters must lie on opposite sides of the hinge, which forces the planes to intersect inside the data.

The memberships are proportional to $e_{ik}^{-2/(m-1)}$, where $e_{ik}$ is the *squared* error of plane `i` at sample `k`. This is sharper than the minimiser of the functional, whose exponent is $1/(m-1)$: it is the partition that is optimal for the fuzziness `(m+1)/2`. It keeps the planes of a constrained fit from collapsing into one.

Parameters:

**X**array-like of shape (n_samples, n_features)

**y**array-like of shape (n_samples,)

**m**float, default=2.0

Fuzziness exponent, `m>1`.

**max_iter**int, default=50

Maximum number of alternating-optimisation steps per start. The clustering can need more steps to settle; the crisp steps that follow (`refine_steps`) finish the work, so a higher limit costs time and was not found to give better or more reproducible trees.

**tol**float, default=1e-6

The iteration stops when no membership changes by more than `tol`.

**n_init**int, default=3

Number of starts; the hinge with the smallest squared error is kept.

**init**{“gk”, “random”}, default=”gk”

`"gk"` starts from a two-cluster Gustafson-Kessel partition of the joint input-output data; `"random"` from a random fuzzy partition.

**estimation**{“local”, “global”, “tls”}, default=”local”

`"local"` fits each plane by membership-weighted least squares. `"global"` fits the membership-weighted blend of both planes to the data. `"tls"` fits each plane by membership-weighted *total* least squares, which allows for errors in the regressors as well as in the output; it has no quadratic programme, so the crossing constraint is not imposed and neither kind of user constraint is available.

**orientation**{“objective”, “error”}, default=”objective”

The crossing constraint can hold in two orientations, and both are solved. `"objective"` keeps the one with the smaller clustering objective, which cannot end in two coincident planes unless a single plane is optimal. `"error"` keeps the one whose hinge has the smaller squared error; it can settle on two coincident planes.

**refine_steps**int, default=5

Number of additional hinge-finding steps on the *crisp* partition that the hinge induces (least squares on each side, as in Breiman’s algorithm), applied after the fuzzy clustering and kept only while the squared error decreases. The fuzzy clustering locates the hinge; these steps polish the planes for the hinge function that is finally used. `0` switches the polish off.

**min_side**int, optional

Smallest number of samples for which each plane of the hinge has to be the active one. A plane that rests on one or two samples can point almost anywhere, so a hinge with fewer samples on one side is not accepted; if no start gives an accepted hinge, one plane is fitted to all samples and the result is a linear model. Defaults to `2*(n_features+1)`, twice the number of parameters of a plane.

**constraints**tuple (A, b), optional

Additional linear inequality constraints `A@theta<=b` on the stacked parameter vector `theta=[theta_1,theta_2]`, each block holding `n_features` coefficients followed by the intercept. Use them to encode prior knowledge such as sign or gain bounds; the functions in [`hingekit.constraints`](https://complexsystemsintelligence.github.io/hingekit/api/constraints.html#module-hingekit.constraints) build them. A constraint that is not the same for both planes holds for the planes in the order in which they are returned; the fit tries both ways of numbering them, so the result does not depend on how a start happened to number them. With constraints that are the same for both planes, and without constraints, the planes are numbered so that the first one is the active plane at the first sample.

**equality_constraints**tuple (A, b), optional

Linear equality constraints `A@theta==b` on the same stacked vector. Requiring some coefficients of the two planes to be equal gives both local models the same behaviour in those regressors; with the lagged outputs of a NARX model this yields a Hammerstein-type structure, in which only the input nonlinearity changes between the operating regions.

**random_state**int, RandomState instance or None, default=None

Returns:

HingeFit

In the book

Explained in [Chapter 2, Finding one hinge](https://complexsystemsintelligence.github.io/hingekit/book/02-finding-one-hinge.html); also used in [Chapter 3](https://complexsystemsintelligence.github.io/hingekit/book/03-hinge-trees.html). Worked examples with parameter studies: [Finding one hinge, step by step](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch02_one_hinge.html#sphx-glr-auto-examples-book-ch02-one-hinge-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use fit_hinge

!

[Hinging hyperplane tree: from one hinge to a piecewise-linear surface](https://complexsystemsintelligence.github.io/hingekit/auto_examples/01_quickstart.html)

Hinging hyperplane tree: from one hinge to a piecewise-linear surface

!

[Finding one hinge, step by step](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch02_one_hinge.html)

Finding one hinge, step by step
