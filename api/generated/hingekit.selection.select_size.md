> Compare model sizes by cross-validation. make_estimator(size) returns an unfitted estimator of that size, for example lambda k: AdditiveHingeRegressor(k, random_state=0).

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.select_size.html

# hingekit.selection.select_size

hingekit.selection.select_size(*make_estimator*, *X*, *y*, *sizes*, ***, *cv=5*, *random_state=0*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/selection.html#select_size)

Compare model sizes by cross-validation.

Parameters:

**make_estimator**callable

`make_estimator(size)` returns an unfitted estimator of that size, for example `lambdak:AdditiveHingeRegressor(k,random_state=0)`.

**sizes**sequence

The sizes to compare, ordered from the smallest model to the largest.

**cv**int, default=5

Number of folds.

Returns:

dict

`sizes`, `mean` and `std` (RMSE over the folds), `best` (the size with the smallest mean) and `best_one_se` (the smallest size whose mean is within one standard error of the best).

In the book

Explained in [Chapter 4, Sums, maxima and shared hinges](https://complexsystemsintelligence.github.io/hingekit/book/04-sums-maxima-and-shared-hinges.html). Worked examples with parameter studies: [A sum of hinges from the first fit to the choice of its size](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch04_sums.html#sphx-glr-auto-examples-book-ch04-sums-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use select_size

!

[How large should the model be: pruning a tree and choosing the number of hinges](https://complexsystemsintelligence.github.io/hingekit/auto_examples/11_model_size.html)

How large should the model be: pruning a tree and choosing the number of hinges

!

[A sum of hinges from the first fit to the choice of its size](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch04_sums.html)

A sum of hinges from the first fit to the choice of its size
