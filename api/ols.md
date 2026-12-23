> Orthogonal least squares (OLS) for ranking and selecting regressors. For a model that is linear in its parameters, y = P @ theta + e, OLS orthogonalises the columns of P so that the share of the output energy explained by each…

Source: https://complexsystemsintelligence.github.io/hingekit/api/ols.html

# Orthogonal least squares

Orthogonal least squares (OLS) for ranking and selecting regressors.

For a model that is linear in its parameters, `y=P@theta+e`, OLS orthogonalises the columns of `P` so that the share of the output energy explained by each column can be read off individually. That share is the *error reduction ratio* (ERR); ordering by it ranks hidden neurons or fuzzy rules by importance (Chen, Billings and Luo, 1989).

Error reduction ratios and forward selection.

## Classes

| [`OLSResult`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ols.OLSResult.html#hingekit.ols.OLSResult)(order, err) | Outcome of an OLS forward selection. |
|---|---|

## Functions

| [`error_reduction_ratios`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ols.error_reduction_ratios.html#hingekit.ols.error_reduction_ratios)(P, y, *[, center]) | Error reduction ratio of every column, orthogonalised in the given order. |
|---|---|
| [`forward_selection`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ols.forward_selection.html#hingekit.ols.forward_selection)(P, y[, n_select, center, tol]) | Rank regressors by greedy forward OLS. |
