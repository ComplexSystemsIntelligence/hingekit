> Compare model orders by the free-run error on a validation record. make_estimator returns a new, unfitted estimator at every call. The result lists one record per combination, the best first.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.select_orders.html

# hingekit.dynamics.select_orders

hingekit.dynamics.select_orders(*make_estimator*, *y_train*, *u_train*, *y_valid*, *u_valid*, ***, *n_y=(1,2,3)*, *n_u=(1,2)*, *delay=(1,)*, *clip=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/dynamics.html#select_orders)

Compare model orders by the free-run error on a validation record.

`make_estimator` returns a new, unfitted estimator at every call. The result lists one record per combination, the best first.

In the book

Explained in [Chapter 10, Dynamic systems, local linear models and predictive control](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html). Worked examples with parameter studies: [A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html#sphx-glr-auto-examples-book-ch10-dynamics-control-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use select_orders

!

[A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html)

A process model from the record to the controller
