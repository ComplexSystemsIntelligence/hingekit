> Write a hinge model as mixed-integer linear constraints over a box. A sum of hinges gets one binary variable per hinge (the unit is on or off); a tree gets one per linear piece (the point lies in that piece).

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.to_milp.html

# hingekit.mlops.to_milp

hingekit.mlops.to_milp(*model*, *bounds*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/mlops.html#to_milp)

Write a hinge model as mixed-integer linear constraints over a box.

A sum of hinges gets one binary variable per hinge (the unit is on or off); a tree gets one per linear piece (the point lies in that piece). The big-M constants are computed from `bounds` by interval arithmetic, so they are as small as the box allows.

Parameters:

**model**fitted HingingHyperplaneTree or AdditiveHingeRegressor

**bounds**array-like of shape (n_features, 2)

Lower and upper limit of every input.

In the book

Explained in [Chapter 12, From a fitted model to a model in use](https://complexsystemsintelligence.github.io/hingekit/book/12-from-a-fitted-model-to.html); also used in [Chapter 13](https://complexsystemsintelligence.github.io/hingekit/book/13-benchmarks-and-honest-limits.html). Worked examples with parameter studies: [A model in use: file, card, export, optimisation, monitoring and updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html#sphx-glr-auto-examples-book-ch12-use-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use to_milp

!

[A model in use: file, ONNX, optimisation, drift monitoring and recursive updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/09_deployment.html)

A model in use: file, ONNX, optimisation, drift monitoring and recursive updating

!

[A model in use: file, card, export, optimisation, monitoring and updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html)

A model in use: file, card, export, optimisation, monitoring and updating
