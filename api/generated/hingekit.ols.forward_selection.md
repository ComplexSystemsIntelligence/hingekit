> Rank regressors by greedy forward OLS. At every step the column with the largest error reduction ratio, given the columns already chosen, is selected and the remaining columns are orthogonalised against it (modified Gram-Schmidt).

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ols.forward_selection.html

# hingekit.ols.forward_selection

hingekit.ols.forward_selection(*P*, *y*, *n_select=None*, ***, *center=False*, *tol=1e-10*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/ols.html#forward_selection)

Rank regressors by greedy forward OLS.

At every step the column with the largest error reduction ratio, given the columns already chosen, is selected and the remaining columns are orthogonalised against it (modified Gram-Schmidt).

Parameters:

**P**array-like of shape (n_samples, n_regressors)

**y**array-like of shape (n_samples,)

**n_select**int, optional

Number of regressors to select. All of them by default; fewer are returned when the remaining columns are linearly dependent on the selected ones.

**center**bool, default=False

Remove the means first (see [`error_reduction_ratios()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ols.error_reduction_ratios.html#hingekit.ols.error_reduction_ratios)).

**tol**float, default=1e-10

A column whose remaining squared norm falls below `tol` times its original squared norm is treated as dependent and skipped.

In the book

Explained in [Chapter 8, Reading and questioning a fitted model](https://complexsystemsintelligence.github.io/hingekit/book/08-reading-and-questioning-a-fitted.html). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).
