> Error reduction ratio of every column, orthogonalised in the given order. With the decomposition P = W A (W orthogonal columns, A unit upper triangular) and g = (W^T W)^-1 W^T y,

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ols.error_reduction_ratios.html

# hingekit.ols.error_reduction_ratios

hingekit.ols.error_reduction_ratios(*P*, *y*, ***, *center=False*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/ols.html#error_reduction_ratios)

Error reduction ratio of every column, orthogonalised in the given order.

With the decomposition $P = W A$ ($W$ orthogonal columns, $A$ unit upper triangular) and $g = (W^T W)^{-1} W^T y$,

$$
\varrho_i = \frac{g_i^2\, w_i^T w_i}{y^T y}.
$$

The values depend on the column order, because each column is credited only with what the columns before it left unexplained. Use [`forward_selection()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ols.forward_selection.html#hingekit.ols.forward_selection) for an order-independent ranking.

Parameters:

**P**array-like of shape (n_samples, n_regressors)

**y**array-like of shape (n_samples,)

**center**bool, default=False

Remove the mean of `y` and of every column first, so that the ratios measure explained *variance* and a constant term is not rewarded.

In the book

Explained in [Chapter 8, Reading and questioning a fitted model](https://complexsystemsintelligence.github.io/hingekit/book/08-reading-and-questioning-a-fitted.html). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).
