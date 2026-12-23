> Outcome of an OLS forward selection. Column indices of the regressor matrix, most important first. Error reduction ratio of each selected column, aligned with order.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ols.OLSResult.html

# hingekit.ols.OLSResult

classhingekit.ols.OLSResult(*order*, *err*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/ols.html#OLSResult)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Outcome of an OLS forward selection.

Attributes:

**order**ndarray of int

Column indices of the regressor matrix, most important first.

**err**ndarray of float

Error reduction ratio of each selected column, aligned with `order`.

propertycumulative

Cumulative explained share of the output energy.

In the book

Described in Appendix A of the [book](https://complexsystemsintelligence.github.io/hingekit/book/index.html). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use OLSResult

!

[Reading a hinge model: regions, exact checks, ranking, merging, and fuzzy rules](https://complexsystemsintelligence.github.io/hingekit/auto_examples/08_reading_the_model.html)

Reading a hinge model: regions, exact checks, ranking, merging, and fuzzy rules

!

[Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html)

Questioning a fitted model: regions, exact answers and the hinges that matter
