> Result of fit_hinges_global(). The model is x_e @ linear + sum_k signs[k] * max(0, x_e @ hinges[k]). Sum of absolute errors on the data. Whether the solver proved the solution optimal within its limits.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.globalfit.GlobalHingeFit.html

# hingekit.globalfit.GlobalHingeFit

classhingekit.globalfit.GlobalHingeFit(*linear*, *hinges*, *signs*, *sae*, *optimal*, *gap*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/globalfit.html#GlobalHingeFit)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Result of [`fit_hinges_global()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.globalfit.fit_hinges_global.html#hingekit.globalfit.fit_hinges_global).

Attributes:

**linear**ndarray of shape (n_features + 1,)

**hinges**ndarray of shape (n_hinges, n_features + 1)

**signs**ndarray of shape (n_hinges,)

The model is `x_e@linear+sum_ksigns[k]*max(0,x_e@hinges[k])`.

**sae**float

Sum of absolute errors on the data.

**optimal**bool

Whether the solver proved the solution optimal within its limits.

**gap**float

Relative gap between the solution and the best bound.

In the book

Described in Appendix A of the [book](https://complexsystemsintelligence.github.io/hingekit/book/index.html). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use GlobalHingeFit

!

[Finding one hinge, step by step](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch02_one_hinge.html)

Finding one hinge, step by step
