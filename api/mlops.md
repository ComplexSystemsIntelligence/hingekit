> From a fitted model to a model in use. A model that leaves the notebook needs four things that the fit itself does not give. A stable file format.

Source: https://complexsystemsintelligence.github.io/hingekit/api/mlops.html

# Deployment

From a fitted model to a model in use.

A model that leaves the notebook needs four things that the fit itself does not give.

- **A stable file format.**[`save_model()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.save_model.html#hingekit.mlops.save_model) writes a hinge model as plain JSON with a schema number: readable without Python, safe to load (no code is executed, unlike with pickle), and diffable in version control.

- **A way to run elsewhere.**[`to_onnx()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.to_onnx.html#hingekit.mlops.to_onnx) exports the prediction as an ONNX graph; [`to_milp()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.to_milp.html#hingekit.mlops.to_milp) writes the model as the constraints of a mixed-integer linear programme, so that an optimiser can search over its inputs ([`optimize_output()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.optimize_output.html#hingekit.mlops.optimize_output)).

- **A watch on its inputs.** A piecewise-linear model knows which of its regions a sample falls into. [`DriftMonitor`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.DriftMonitor.html#hingekit.mlops.DriftMonitor) compares how new data fill the regions with how the training data did, and flags samples outside the range the model has seen.

- **A way to follow the process.**[`RecursiveUpdater`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.RecursiveUpdater.html#hingekit.mlops.RecursiveUpdater) re-estimates the local linear models sample by sample with recursive least squares, without moving the structure of the model.

[`model_card()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.model_card.html#hingekit.mlops.model_card) writes down what was fitted, on what, and how it behaves.

JSON and ONNX export, mixed-integer export, drift monitor, recursive update, model card.

## Classes

| [`DriftMonitor`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.DriftMonitor.html#hingekit.mlops.DriftMonitor)(model, *[, psi_threshold, margin]) | Watch how new data fill the regions of a piecewise-linear model. |
|---|---|
| [`MILPModel`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.MILPModel.html#hingekit.mlops.MILPModel)(A, lower, upper, lb, ub, ...) | A hinge model as the constraints of a mixed-integer linear programme. |
| [`RecursiveUpdater`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.RecursiveUpdater.html#hingekit.mlops.RecursiveUpdater)(model, *[, forgetting, ...]) | Follow a slowly changing process by recursive least squares. |

## Functions

| [`from_dict`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.from_dict.html#hingekit.mlops.from_dict)(data) | Rebuild a model from the dictionary [`to_dict()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.to_dict.html#hingekit.mlops.to_dict)wrote. |
|---|---|
| [`load_model`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.load_model.html#hingekit.mlops.load_model)(path) | Read a model that [`save_model()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.save_model.html#hingekit.mlops.save_model) wrote. |
| [`model_card`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.model_card.html#hingekit.mlops.model_card)(model, X, y, *[, name, ...]) | A short description of a fitted regression model, as Markdown. |
| [`optimize_output`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.optimize_output.html#hingekit.mlops.optimize_output)(model, bounds, *[, ...]) | Find the input at which a hinge model is smallest (or largest) on a box. |
| [`save_model`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.save_model.html#hingekit.mlops.save_model)(model, path) | Write a fitted hinge model as JSON; returns the path. |
| [`to_dict`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.to_dict.html#hingekit.mlops.to_dict)(model) | A fitted hinge model as a dictionary of plain numbers, lists and strings. |
| [`to_milp`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.to_milp.html#hingekit.mlops.to_milp)(model, bounds) | Write a hinge model as mixed-integer linear constraints over a box. |
| [`to_onnx`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.to_onnx.html#hingekit.mlops.to_onnx)(model[, path, opset]) | Export the prediction of a hinge model as an ONNX graph. |
