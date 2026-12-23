> Find one hinge by the hinge-finding algorithm or its damped Newton form. "hfa" takes the full alternating step of Breiman.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hingefinding.fit_hinge_classical.html

# hingekit.hingefinding.fit_hinge_classical

hingekit.hingefinding.fit_hinge_classical(*X*, *y*, ***, *method='newton'*, *max_iter=100*, *tol=1e-10*, *n_init=3*, *ridge=0.0*, *min_side=None*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/hingefinding.html#fit_hinge_classical)

Find one hinge by the hinge-finding algorithm or its damped Newton form.

Parameters:

**X**array-like of shape (n_samples, n_features)

**y**array-like of shape (n_samples,)

**method**{“newton”, “hfa”}, default=”newton”

`"hfa"` takes the full alternating step of Breiman. `"newton"` takes the same direction with a backtracking line search, so that the squared error never increases.

**max_iter**int, default=100

**tol**float, default=1e-10

Relative decrease of the squared error at which the search stops.

**n_init**int, default=3

Starts; each begins from a two-cluster partition of the joint data. Both a convex (`max`) and a concave (`min`) hinge are tried.

**ridge**float, default=0.0

Ridge penalty on the slopes (not the intercepts) of each plane, in standardised inputs.

**min_side**int, optional

Smallest number of samples each plane has to be active for. Defaults to `2*(n_features+1)`.

**random_state**int, RandomState instance or None, default=None

Returns:

HingeFit

`membership` holds the crisp partition; `condition` is 1.

In the book

Explained in [Chapter 2, Finding one hinge](https://complexsystemsintelligence.github.io/hingekit/book/02-finding-one-hinge.html). Worked examples with parameter studies: [Finding one hinge, step by step](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch02_one_hinge.html#sphx-glr-auto-examples-book-ch02-one-hinge-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use fit_hinge_classical

!

[Finding one hinge, step by step](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch02_one_hinge.html)

Finding one hinge, step by step
