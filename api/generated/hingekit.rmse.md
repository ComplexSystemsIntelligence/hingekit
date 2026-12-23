> Explained in Chapter 13, Benchmarks and honest limits; also used in Chapter 2, Chapter 3, Chapter 4, Chapter 5, Chapter 6, Chapter 8, Chapter 9, Chapter 10, Chapter 11, Chapter 12.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html

# hingekit.rmse

hingekit.rmse(*y_true*, *y_pred*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/_utils.html#rmse)

Root mean squared error.

In the book

Explained in [Chapter 13, Benchmarks and honest limits](https://complexsystemsintelligence.github.io/hingekit/book/13-benchmarks-and-honest-limits.html); also used in [Chapter 2](https://complexsystemsintelligence.github.io/hingekit/book/02-finding-one-hinge.html), [Chapter 3](https://complexsystemsintelligence.github.io/hingekit/book/03-hinge-trees.html), [Chapter 4](https://complexsystemsintelligence.github.io/hingekit/book/04-sums-maxima-and-shared-hinges.html), [Chapter 5](https://complexsystemsintelligence.github.io/hingekit/book/05-models-that-find-their-own.html), [Chapter 6](https://complexsystemsintelligence.github.io/hingekit/book/06-telling-the-model-what-is.html), [Chapter 8](https://complexsystemsintelligence.github.io/hingekit/book/08-reading-and-questioning-a-fitted.html), [Chapter 9](https://complexsystemsintelligence.github.io/hingekit/book/09-the-model-as-a-fuzzy.html), [Chapter 10](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html), [Chapter 11](https://complexsystemsintelligence.github.io/hingekit/book/11-how-far-to-trust-a.html), [Chapter 12](https://complexsystemsintelligence.github.io/hingekit/book/12-from-a-fitted-model-to.html). Worked examples with parameter studies: [Finding one hinge, step by step](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch02_one_hinge.html#sphx-glr-auto-examples-book-ch02-one-hinge-py), [Growing, reading and pruning a hinge tree](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch03_trees.html#sphx-glr-auto-examples-book-ch03-trees-py), [A sum of hinges from the first fit to the choice of its size](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch04_sums.html#sphx-glr-auto-examples-book-ch04-sums-py), [Selecting inputs and interactions on Friedman’s function](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch05_structure.html#sphx-glr-auto-examples-book-ch05-structure-py), [Prior knowledge as constraints, from a matrix to a safer model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html#sphx-glr-auto-examples-book-ch06-constraints-py), [Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html#sphx-glr-auto-examples-book-ch08-reading-py), [From a hinge tree to a rule base and a tree without jumps](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch09_fuzzy.html#sphx-glr-auto-examples-book-ch09-fuzzy-py), [A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html#sphx-glr-auto-examples-book-ch10-dynamics-control-py), [Intervals and error monitoring on a process model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch11_trust.html#sphx-glr-auto-examples-book-ch11-trust-py), [A model in use: file, card, export, optimisation, monitoring and updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html#sphx-glr-auto-examples-book-ch12-use-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use rmse

!

[Hinging hyperplane tree: from one hinge to a piecewise-linear surface](https://complexsystemsintelligence.github.io/hingekit/auto_examples/01_quickstart.html)

Hinging hyperplane tree: from one hinge to a piecewise-linear surface

!

[The additive hinge model is a ReLU network, and a hinge tree can start it](https://complexsystemsintelligence.github.io/hingekit/auto_examples/02_relu_network.html)

The additive hinge model is a ReLU network, and a hinge tree can start it

!

[Prior knowledge as constraints on the local linear models](https://complexsystemsintelligence.github.io/hingekit/auto_examples/03_constraints.html)

Prior knowledge as constraints on the local linear models

!

[Identifying a nonlinear dynamic model: one-step prediction and free run](https://complexsystemsintelligence.github.io/hingekit/auto_examples/04_dynamic_model.html)

Identifying a nonlinear dynamic model: one-step prediction and free run

!

[Beyond the two-plane hinge: convex, difference-of-convex and adaptive models](https://complexsystemsintelligence.github.io/hingekit/auto_examples/06_generalised_and_adaptive.html)

Beyond the two-plane hinge: convex, difference-of-convex and adaptive models

!

[Reading a hinge model: regions, exact checks, ranking, merging, and fuzzy rules](https://complexsystemsintelligence.github.io/hingekit/auto_examples/08_reading_the_model.html)

Reading a hinge model: regions, exact checks, ranking, merging, and fuzzy rules

!

[A model in use: file, ONNX, optimisation, drift monitoring and recursive updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/09_deployment.html)

A model in use: file, ONNX, optimisation, drift monitoring and recursive updating

!

[How large should the model be: pruning a tree and choosing the number of hinges](https://complexsystemsintelligence.github.io/hingekit/auto_examples/11_model_size.html)

How large should the model be: pruning a tree and choosing the number of hinges

!

[Three more members of the family: EHH networks, PARC, and shared hinges](https://complexsystemsintelligence.github.io/hingekit/auto_examples/14_ehh_parc_multioutput.html)

Three more members of the family: EHH networks, PARC, and shared hinges

!

[Growing, reading and pruning a hinge tree](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch03_trees.html)

Growing, reading and pruning a hinge tree

!

[A sum of hinges from the first fit to the choice of its size](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch04_sums.html)

A sum of hinges from the first fit to the choice of its size

!

[Selecting inputs and interactions on Friedman’s function](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch05_structure.html)

Selecting inputs and interactions on Friedman's function

!

[Prior knowledge as constraints, from a matrix to a safer model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html)

Prior knowledge as constraints, from a matrix to a safer model

!

[Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html)

Questioning a fitted model: regions, exact answers and the hinges that matter

!

[From a hinge tree to a rule base and a tree without jumps](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch09_fuzzy.html)

From a hinge tree to a rule base and a tree without jumps

!

[A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html)

A process model from the record to the controller

!

[A model in use: file, card, export, optimisation, monitoring and updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html)

A model in use: file, card, export, optimisation, monitoring and updating
