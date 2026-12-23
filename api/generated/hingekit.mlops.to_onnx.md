> Export the prediction of a hinge model as an ONNX graph. Supported: HingingHyperplaneTree, AdditiveHingeRegressor, the generalised hinge models and AdditiveHingeClassifier (whose graph returns the class probabilities).

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.to_onnx.html

# hingekit.mlops.to_onnx

hingekit.mlops.to_onnx(*model*, *path=None*, ***, *opset=18*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/mlops.html#to_onnx)

Export the prediction of a hinge model as an ONNX graph.

Supported: `HingingHyperplaneTree`, `AdditiveHingeRegressor`, the generalised hinge models and `AdditiveHingeClassifier` (whose graph returns the class probabilities). The graph takes a float32 tensor `X` of shape `(n_samples,n_features)` and returns `Y`; it computes in single precision, so its output agrees with `predict` to about six digits.

Needs the optional dependency `onnx` (`pipinstallhingekit[onnx]`).

Returns:

The `onnx.ModelProto`; it is also written to `path` if one is given.

In the book

Explained in [Chapter 12, From a fitted model to a model in use](https://complexsystemsintelligence.github.io/hingekit/book/12-from-a-fitted-model-to.html). Worked examples with parameter studies: [A model in use: file, card, export, optimisation, monitoring and updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html#sphx-glr-auto-examples-book-ch12-use-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use to_onnx

!

[A model in use: file, ONNX, optimisation, drift monitoring and recursive updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/09_deployment.html)

A model in use: file, ONNX, optimisation, drift monitoring and recursive updating

!

[A model in use: file, card, export, optimisation, monitoring and updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html)

A model in use: file, card, export, optimisation, monitoring and updating
