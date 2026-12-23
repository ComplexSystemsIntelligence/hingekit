> A hinge model as the constraints of a mixed-integer linear programme. The variables are [x_1.. x_n, y, auxiliary...].

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.MILPModel.html

# hingekit.mlops.MILPModel

classhingekit.mlops.MILPModel(*A*, *lower*, *upper*, *lb*, *ub*, *integrality*, *n_features*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/mlops.html#MILPModel)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A hinge model as the constraints of a mixed-integer linear programme.

The variables are `[x_1..x_n,y,auxiliary...]`. Every point `(x,y)` that satisfies `lower<=A@v<=upper` and the bounds, with the variables marked in `integrality` taking the values 0 or 1, has `y=model.predict(x)`. The arrays can be handed to any solver; SciPy’s is used by [`optimize_output()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.optimize_output.html#hingekit.mlops.optimize_output).

In the book

Described in Appendix A of the [book](https://complexsystemsintelligence.github.io/hingekit/book/index.html). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use MILPModel

!

[A model in use: file, ONNX, optimisation, drift monitoring and recursive updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/09_deployment.html)

A model in use: file, ONNX, optimisation, drift monitoring and recursive updating

!

[A model in use: file, card, export, optimisation, monitoring and updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html)

A model in use: file, card, export, optimisation, monitoring and updating
