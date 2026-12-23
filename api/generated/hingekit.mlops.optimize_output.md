> Find the input at which a hinge model is smallest (or largest) on a box. The model is written as a mixed-integer linear programme (to_milp()) and solved to proven optimality.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.optimize_output.html

# hingekit.mlops.optimize_output

hingekit.mlops.optimize_output(*model*, *bounds*, ***, *maximize=False*, *constraints=None*, *time_limit=60.0*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/mlops.html#optimize_output)

Find the input at which a hinge model is smallest (or largest) on a box.

The model is written as a mixed-integer linear programme ([`to_milp()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.to_milp.html#hingekit.mlops.to_milp)) and solved to proven optimality. `constraints=(A,b)` adds linear conditions `A@x<=b` on the inputs, for example a budget.

Returns:

dict with `x`, `y` (the optimal value), `optimal` and the number of

binary variables `n_binaries`. The optimum of a tree can lie on the

boundary between two leaves, where the tree jumps: `y` is then the value

of the better of the two pieces, which `predict` returns on one side of

the boundary only.

In the book

Explained in [Chapter 12, From a fitted model to a model in use](https://complexsystemsintelligence.github.io/hingekit/book/12-from-a-fitted-model-to.html). Worked examples with parameter studies: [A model in use: file, card, export, optimisation, monitoring and updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html#sphx-glr-auto-examples-book-ch12-use-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use optimize_output

!

[A model in use: file, ONNX, optimisation, drift monitoring and recursive updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/09_deployment.html)

A model in use: file, ONNX, optimisation, drift monitoring and recursive updating

!

[A model in use: file, card, export, optimisation, monitoring and updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html)

A model in use: file, card, export, optimisation, monitoring and updating
