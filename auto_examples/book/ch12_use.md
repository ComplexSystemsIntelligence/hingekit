> One model is taken through every step of Chapter 12 of the book: cross-validated choice of its settings inside scikit-learn, storage and documentation, export to ONNX, optimisation of its inputs under constraints, monitoring of…

Source: https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html

# A model in use: file, card, export, optimisation, monitoring and updating

One model is taken through every step of [Chapter 12 of the book](https://complexsystemsintelligence.github.io/hingekit/book/12-from-a-fitted-model-to.html): cross-validated choice of its settings inside scikit-learn, storage and documentation, export to ONNX, optimisation of its inputs under constraints, monitoring of the inputs, and recursive updating while the process drifts.

In the book

This page is the worked example of [Chapter 12 of the book](https://complexsystemsintelligence.github.io/hingekit/book/12-from-a-fitted-model-to.html), *From a fitted model to a model in use*, which gives the theory, the algorithms and the parameters behind it. The same code and output close the chapter in the [web edition](https://complexsystemsintelligence.github.io/hingekit/book/12-from-a-fitted-model-to.html#worked-example) and in the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf). Every function used below links to its page in the API reference.

## Choosing the settings with scikit-learn

The estimators work with the model-selection tools of scikit-learn. A grid search over the depth and the leaf size of a tree, inside a pipeline, is the usual five lines. The data are Friedman’s function with five inputs.

```Python
import json
import pathlib
import tempfile

import numpy as np
from sklearn.datasets import [make_friedman1](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_friedman1.html#sklearn.datasets.make_friedman1)
from sklearn.model_selection import [GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html#sklearn.model_selection.GridSearchCV)
from sklearn.pipeline import [make_pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html#sklearn.pipeline.make_pipeline)
from sklearn.preprocessing import [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html#sklearn.preprocessing.StandardScaler)

import hingekit as hk

[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [make_friedman1](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_friedman1.html#sklearn.datasets.make_friedman1)(1600, noise=0.5, random_state=0)
[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, :5]
[names](https://docs.python.org/3/builtins/stdtypes.html#list) = ["x1", "x2", "x3", "x4", "x5"]
[X_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [X_new](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_new](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:1000], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:1000], [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[1000:], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[1000:]
[search](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html#sklearn.model_selection.GridSearchCV) = [GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html#sklearn.model_selection.GridSearchCV)(
    [make_pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html#sklearn.pipeline.make_pipeline)(
        [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html#sklearn.preprocessing.StandardScaler)(),
        [hk.HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(method="newton", random_state=0),
    ),
    {
        "hinginghyperplanetree__max_depth": [1, 2, 3],
        "hinginghyperplanetree__min_samples_leaf": [20, 40],
    },
    scoring="neg_root_mean_squared_error",
    cv=4,
).fit([X_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print(
    "best settings:",
    {k.split("__")[1]: v for k, v in [search](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html#sklearn.model_selection.GridSearchCV).best_params_.items()},
)
print(
    f"cross-validated RMSE {-[search.best_score_](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float64):.3f}, on new data "
    f"{[hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([y_new](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [search.predict](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html#sklearn.model_selection.GridSearchCV.predict)([X_new](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):.3f}"
)
[tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [hk.HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(2, random_state=0).fit([X_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[net](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor) = [hk.AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor)(6, n_restarts=2, random_state=0).fit(
    [X_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)
)

```

```
best settings: {'max_depth': 3, 'min_samples_leaf': 20}
cross-validated RMSE 0.753, on new data 0.724

```

## The file and the card

`save_model` writes plain JSON. The listing shows the top-level keys, the size of the file, and that the restored model predicts identically. `model_card` writes the documentation that travels with the file; its first lines are printed.

```Python
[folder](https://docs.python.org/3/library/pathlib.html#pathlib.PosixPath) = [pathlib.Path](https://docs.python.org/3/library/pathlib.html#pathlib.Path)([tempfile.mkdtemp](https://docs.python.org/3/library/tempfile.html#tempfile.mkdtemp)())
[path](https://docs.python.org/3/library/pathlib.html#pathlib.PosixPath) = hk.save_model([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [folder](https://docs.python.org/3/library/pathlib.html#pathlib.PosixPath) / "tree.json")
[stored](https://docs.python.org/3/builtins/stdtypes.html#dict) = [json.loads](https://docs.python.org/3/library/json.html#json.loads)([path.read_text](https://docs.python.org/3/library/pathlib.html#pathlib.Path.read_text)())
print(
    "keys:", list([stored](https://docs.python.org/3/builtins/stdtypes.html#dict)), f" size: {[path.stat](https://docs.python.org/3/library/pathlib.html#pathlib.Path.stat)().st_size / 1024:.1f} kB"
)
[restored](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = hk.load_model([path](https://docs.python.org/3/library/pathlib.html#pathlib.PosixPath))
print(
    "largest difference after reloading:",
    [np.abs](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)([restored.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([X_new](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)) - [tree.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([X_new](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))).max(),
)
[card](https://docs.python.org/3/builtins/stdtypes.html#str) = hk.model_card(
    [tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree),
    [X_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray),
    [y_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray),
    X_test=[X_new](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray),
    y_test=[y_new](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray),
    name="Demo tree",
    feature_names=[names](https://docs.python.org/3/builtins/stdtypes.html#list),
    intended_use="Illustration in the book.",
)
print("\n".join([card](https://docs.python.org/3/builtins/stdtypes.html#str).splitlines()[:14]))

```

```
keys: ['format', 'schema', 'hingekit_version', 'type', 'params', 'n_features_in', 'feature_names', 'state']  size: 4.4 kB
largest difference after reloading: 0.0
# Demo tree

- Model: `HingingHyperplaneTree` (hingekit 1.0.1), described 2026-12-23
- Target: y; inputs: x1, x2, x3, x4, x5
- Linear regions visited by the data: 8
- Intended use: Illustration in the book.

## Performance

| Data | Samples | RMSE | R² |
|---|---|---|---|
| training | 1000 | 0.841 | 0.973 |
| test | 600 | 0.9825 | 0.958 |

```

## Export to ONNX

`to_onnx` writes a graph of standard operators. The listing runs it in ONNX Runtime and compares with the Python model, for the tree and for the sum of hinges. The differences are those of single precision.

```Python
try:
    import onnxruntime as ort

    for [label](https://docs.python.org/3/builtins/stdtypes.html#str), [model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) in (("tree", [tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)), ("sum of hinges", [net](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor))):
        hk.to_onnx([model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [folder](https://docs.python.org/3/library/pathlib.html#pathlib.PosixPath) / "model.onnx")
        session = ort.InferenceSession(str([folder](https://docs.python.org/3/library/pathlib.html#pathlib.PosixPath) / "model.onnx"))
        out = session.run(
            None,
            {session.get_inputs()[0].name: [X_new](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray).astype([np.float32](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float32))},
        )[0]
        print(
            f"{[label](https://docs.python.org/3/builtins/stdtypes.html#str):14s} largest difference {[np.abs](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)(out.ravel() - [model.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([X_new](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))).max():.1e}"
        )
except ImportError:
    print(
        "onnx and onnxruntime are not installed; pip install hingekit[onnx] onnxruntime"
    )

```

```
onnx and onnxruntime are not installed; pip install hingekit[onnx] onnxruntime

```

## Optimising over the model

Which inputs maximise the predicted output? `optimize_output` writes the sum of hinges as a mixed-integer linear programme and solves it to proven optimality. Linear side constraints are added as rows: here a budget on the sum of the inputs, then a tighter one. The exact maximum from the region list confirms the unconstrained result. Without a budget, three of the five inputs of the optimum are at a bound of the box. An optimiser goes to the edge of what it is allowed, where a model has the least data, which is why the next cell matters.

```Python
[box](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.c_](https://numpy.org/doc/stable/reference/generated/numpy.c_.html#numpy.c_)[[np.zeros](https://numpy.org/doc/stable/reference/generated/numpy.zeros.html#numpy.zeros)(5), [np.ones](https://numpy.org/doc/stable/reference/generated/numpy.ones.html#numpy.ones)(5)]
[problem](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.MILPModel.html#hingekit.mlops.MILPModel) = hk.to_milp([net](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [box](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print(
    f"formulation: {[problem](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.MILPModel.html#hingekit.mlops.MILPModel).n_variables} variables, {[problem](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.MILPModel.html#hingekit.mlops.MILPModel).n_binaries} binary, "
    f"{[problem.A.shape](https://docs.python.org/3/builtins/stdtypes.html#tuple)[0]} constraints"
)
print("constraint          optimum   at the inputs")
for [label](https://docs.python.org/3/builtins/stdtypes.html#str), [cons](https://docs.python.org/3/builtins/stdtypes.html#tuple) in (
    ("none", None),
    ("sum of inputs <= 3", ([np.ones](https://numpy.org/doc/stable/reference/generated/numpy.ones.html#numpy.ones)((1, 5)), [3.0])),
    ("sum of inputs <= 2", ([np.ones](https://numpy.org/doc/stable/reference/generated/numpy.ones.html#numpy.ones)((1, 5)), [2.0])),
):
    [best](https://docs.python.org/3/builtins/stdtypes.html#dict) = hk.optimize_output([net](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [box](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), maximize=True, constraints=[cons](https://docs.python.org/3/builtins/stdtypes.html#tuple))
    print(f"{[label](https://docs.python.org/3/builtins/stdtypes.html#str):18s}  {[best](https://docs.python.org/3/builtins/stdtypes.html#dict)['y']:7.2f}   {[np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)([best](https://docs.python.org/3/builtins/stdtypes.html#dict)['x'], 2)}")
print(
    f"maximum from the list of regions: {hk.extrema([net](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [box](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))['max']:.2f}"
)

```

```
formulation: 18 variables, 6 binary, 19 constraints
constraint          optimum   at the inputs
none                  30.83   [ 0.93  0.52 -0.    1.    1.  ]
sum of inputs <= 3    28.53   [0.93 0.51 0.   1.   0.55]
sum of inputs <= 2    21.59   [0.65 0.35 0.   1.   0.  ]
maximum from the list of regions: 30.83

```

## Watching the inputs

`DriftMonitor` remembers how the training data were spread over the regions of the model and the range of every input. Three batches are checked: new data from the same source, a batch in which the first input has shifted upwards, and a batch in which it has left its range. The index reacts to the first shift although every sample is still inside the training ranges: the data have moved between regions. The third batch is caught by both measures.

Share of the samples in each region of the tree, for the training data and for the batch whose first input left its range.

```Python
from hingekit import plotting

[monitor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.DriftMonitor.html#hingekit.mlops.DriftMonitor) = [hk.DriftMonitor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.DriftMonitor.html#hingekit.mlops.DriftMonitor)([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)).fit([X_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[shifted](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [outside](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [X_new](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray).copy(), [X_new](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray).copy()
[shifted](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0] = 0.5 + 0.5 * [shifted](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0]
[outside](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0] = 0.6 + 0.6 * [outside](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0]
print(
    "batch                 PSI   alarm  outside the ranges  in unseen regions"
)
[reports](https://docs.python.org/3/builtins/stdtypes.html#dict) = {}
for [label](https://docs.python.org/3/builtins/stdtypes.html#str), [batch](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) in (
    ("same source", [X_new](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)),
    ("x1 shifted", [shifted](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)),
    ("x1 out of range", [outside](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)),
):
    [reports](https://docs.python.org/3/builtins/stdtypes.html#dict)[[label](https://docs.python.org/3/builtins/stdtypes.html#str)] = [monitor.check](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.DriftMonitor.html#hingekit.mlops.DriftMonitor.check)([batch](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    [r](https://docs.python.org/3/builtins/stdtypes.html#dict) = [reports](https://docs.python.org/3/builtins/stdtypes.html#dict)[[label](https://docs.python.org/3/builtins/stdtypes.html#str)]
    print(
        f"{[label](https://docs.python.org/3/builtins/stdtypes.html#str):19s}  {[r](https://docs.python.org/3/builtins/stdtypes.html#dict)['psi']:5.2f}  {[r](https://docs.python.org/3/builtins/stdtypes.html#dict)['drift']!s:5}  {[r](https://docs.python.org/3/builtins/stdtypes.html#dict)['out_of_range_share']:18.2f}"
        f"  {[r](https://docs.python.org/3/builtins/stdtypes.html#dict)['unseen_share']:17.2f}"
    )
with [plotting.style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html#hingekit.plotting.style)():
    [plotting.plot_drift](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_drift.html#hingekit.plotting.plot_drift)([reports](https://docs.python.org/3/builtins/stdtypes.html#dict)["x1 out of range"])

```

![ch12 use](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_ch12_use_001.png)

```
batch                 PSI   alarm  outside the ranges  in unseen regions
same source           0.02  False                0.00               0.00
x1 shifted            1.15  True                 0.00               0.00
x1 out of range       1.42  True                 0.25               0.00

```

## Following a drifting process

The gain of the process grows by forty per cent over a stream of 3000 samples. `RecursiveUpdater` keeps the hinges and updates the planes with recursive least squares. The forgetting factor sets the memory: a value near one averages over many samples and follows slowly, a smaller value follows faster. The table reports the error of the predictions made before each update, in the first and in the last third of the stream. Without updating the error more than triples. Here the drift is steady and the noise small, so the shortest memory follows best; with noisy data a short memory makes the planes themselves noisy, and the factor has to be chosen on recorded data.

```Python
[stream_X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.tile](https://numpy.org/doc/stable/reference/generated/numpy.tile.html#numpy.tile)([X_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), (3, 1))
[drift](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.linspace](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html#numpy.linspace)(1.0, 1.4, [stream_X.shape](https://docs.python.org/3/builtins/stdtypes.html#tuple)[0])
[stream_y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [drift](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) * [np.tile](https://numpy.org/doc/stable/reference/generated/numpy.tile.html#numpy.tile)([y_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), 3)
print("forgetting factor   RMSE, first third   RMSE, last third")
for [forgetting](https://docs.python.org/3/builtins/functions.html#float) in (None, 0.999, 0.995, 0.98):
    [model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [hk.HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(2, random_state=0).fit(
        [X_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)
    )
    [updater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.RecursiveUpdater.html#hingekit.mlops.RecursiveUpdater) = (
        None
        if [forgetting](https://docs.python.org/3/builtins/functions.html#float) is None
        else [hk.RecursiveUpdater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.RecursiveUpdater.html#hingekit.mlops.RecursiveUpdater)(
            [model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [forgetting](https://docs.python.org/3/builtins/functions.html#float)=[forgetting](https://docs.python.org/3/builtins/functions.html#float), X_reference=[X_fit](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)
        )
    )
    [errors](https://docs.python.org/3/builtins/stdtypes.html#list) = 
    for [start](https://docs.python.org/3/builtins/functions.html#int) in range(0, [stream_X.shape](https://docs.python.org/3/builtins/stdtypes.html#tuple)[0], 50):
        [xb](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [yb](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = (
            [stream_X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[start](https://docs.python.org/3/builtins/functions.html#int) : [start](https://docs.python.org/3/builtins/functions.html#int) + 50],
            [stream_y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[start](https://docs.python.org/3/builtins/functions.html#int) : [start](https://docs.python.org/3/builtins/functions.html#int) + 50],
        )
        [errors](https://docs.python.org/3/builtins/stdtypes.html#list).append([np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)(([yb](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) - [model.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([xb](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))) ** 2))
        if [updater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.RecursiveUpdater.html#hingekit.mlops.RecursiveUpdater) is not None:
            [updater.partial_fit](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.RecursiveUpdater.html#hingekit.mlops.RecursiveUpdater.partial_fit)([xb](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [yb](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    [third](https://docs.python.org/3/builtins/functions.html#int) = len([errors](https://docs.python.org/3/builtins/stdtypes.html#list)) // 3
    [label](https://docs.python.org/3/builtins/stdtypes.html#str) = "no update" if [forgetting](https://docs.python.org/3/builtins/functions.html#float) is None else f"{[forgetting](https://docs.python.org/3/builtins/functions.html#float)}"
    print(
        f"{[label](https://docs.python.org/3/builtins/stdtypes.html#str):17s}   {[np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)([np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)([errors](https://docs.python.org/3/builtins/stdtypes.html#list)[:[third](https://docs.python.org/3/builtins/functions.html#int)])):17.2f}   "
        f"{[np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)([np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)([errors](https://docs.python.org/3/builtins/stdtypes.html#list)[-[third](https://docs.python.org/3/builtins/functions.html#int):])):16.2f}"
    )

```

```
forgetting factor   RMSE, first third   RMSE, last third
no update                        1.43               5.12
0.999                            1.13               2.61
0.995                            1.11               2.12
0.98                             1.07               1.45

```

**Total running time of the script:** (0 minutes 8.970 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
