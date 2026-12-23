> Fit a plane plus a sum of hinges by minimising the sum of absolute errors. One entry per hinge: +1 adds max(0,.) (the surface bends up), -1 subtracts it.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.globalfit.fit_hinges_global.html

# hingekit.globalfit.fit_hinges_global

hingekit.globalfit.fit_hinges_global(*X*, *y*, ***, *signs=(1.0,)*, *big_m=20.0*, *parameter_bound=10.0*, *time_limit=60.0*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/globalfit.html#fit_hinges_global)

Fit a plane plus a sum of hinges by minimising the sum of absolute errors.

Parameters:

**X**array-like of shape (n_samples, n_features)

**y**array-like of shape (n_samples,)

**signs**sequence of +1/-1, default=(1.0,)

One entry per hinge: +1 adds `max(0,.)` (the surface bends up), -1 subtracts it.

**big_m**float, default=20.0

Bound on the value of a hinge argument, in standardised units; it has to exceed the largest value the argument takes on the data.

**parameter_bound**float, default=10.0

Bound on the absolute value of every parameter, in standardised units.

**time_limit**float, default=60.0

Seconds the solver may use.

Returns:

GlobalHingeFit

In the book

Explained in [Chapter 2, Finding one hinge](https://complexsystemsintelligence.github.io/hingekit/book/02-finding-one-hinge.html). Worked examples with parameter studies: [Finding one hinge, step by step](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch02_one_hinge.html#sphx-glr-auto-examples-book-ch02-one-hinge-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use fit_hinges_global

!

[Finding one hinge, step by step](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch02_one_hinge.html)

Finding one hinge, step by step
