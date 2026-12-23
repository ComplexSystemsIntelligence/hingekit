# 12 From a fitted model to a model in use

> A model that is used has to be stored, moved to other software, embedded in decisions, watched, and kept up to date.

Source: https://complexsystemsintelligence.github.io/hingekit/book/12-from-a-fitted-model-to.html

## Chapter 12
From a fitted model to a model in use

A model that is used has to be stored, moved to other software, embedded in decisions, watched, and kept up to date. This chapter covers the steps for hinge models: integration with scikit-learn, a readable file format and a model card, export to ONNX, export as mixed-integer constraints for optimisation, monitoring of the inputs, and recursive updating of the local models. A table at the end says which tool works with which model.

### 12.1 The life cycle of a model

![Figure 12.1](https://complexsystemsintelligence.github.io/hingekit/book/main_web15x.svg)

Figure 12.1. The life cycle of a hinge model and the tools of the package for each step. Small changes of the process are followed by updating the planes; when the data move to regions the model never saw, the hinges are refitted.

Figure [12.1] places the tools of the book in the order in which a model meets them. Identification and the choice of size were the subject of chapters 2 to 5; checking uses the exact analysis of chapter [8] and the intervals of chapter [11]. This chapter covers the remaining boxes.

The lower row of the figure is what distinguishes a model in use from a model in a notebook. Two monitors run beside the model, one on its inputs and one on its errors. Their reports decide between two responses of different weight: a continuous, cheap adjustment of the planes, and a new identification of the hinges, which is the only step that needs a person to look at the result again.

### 12.2 Estimators that fit into scikit-learn

Every estimator of the package follows the scikit-learn conventions [[3]]. Hyperparameters are constructor arguments, fitted attributes end in an underscore, and fit, predict and score behave as they do elsewhere. The test suite of the package runs the estimator checks of scikit-learn on every estimator. A hinge model can therefore stand in a pipeline after a scaler, be cloned, be tuned by grid search, and be compared with other models by cross-validation:

```
from sklearn.model_selection import GridSearchCV
search = GridSearchCV(hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(random_state=0),
                      {"max_depth": [1, 2, 3], "min_samples_leaf": [10, 20, 40]},
                      scoring="neg_root_mean_squared_error", cv=5).fit(X, y)
```

The same holds for the dynamic wrappers. A [NARXModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html) accepts any scikit-learn regressor as its estimator, so a linear model, a hinge model and a gradient-boosting model can be compared as dynamic models with one line changed, as the tables of chapter [10] do.

### 12.3 Storing and moving a model

A fitted hinge model is a set of planes and a rule for choosing among them, and it is stored as such. [save_model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.save_model.html) writes a JSON file that contains the parameters in plain numbers and the version of the package; [load_model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.load_model.html) restores an estimator that predicts identically. The file can be read without the package and is safe to exchange, which a pickled Python object is not. The functions [to_dict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.to_dict.html) and [from_dict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.from_dict.html) give the same content as a dictionary, for storage in a database or a model registry. The file of a small tree is 1.8 kB and begins as follows:

```
{
 "format": "hingekit-model",
 "schema": 1,
 "hingekit_version": "1.0",
 "type": "HingingHyperplaneTree",
 "params": {"max_depth": 1, "growth": "balanced", "method": "fcrm", ...},
 "n_features_in": 2,
 "feature_names": null,
 "state": {"nodes": [{"depth": 0, "n_samples": 800, "kind": "min",
                      "theta": [[-0.809, 0.767, 1.007], [0.862, -0.820, 1.127]],
                      "rmse": 0.469, "left": 1, "right": 2}, ...]}
}
```

The schema number lets later versions of the package read older files, and refuse files written by a newer version than they understand.

For use outside Python the model is exported to ONNX. A hinge model needs only matrix products, maxima, minima and comparisons, all of which are standard operators, so the exported graph runs in any ONNX runtime. The graph computes in single precision; for the tree of the example its predictions differ from those of the Python model by at most 3.6e-07. Every regression model of the package and the additive classifier can be exported. One caution applies to trees and to PARC: a sample that lies on a boundary within the rounding error of single precision can be routed to the other side, and where the model jumps at that boundary the two predictions differ by the size of the jump.

```
hk.[save_model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.save_model.html)(tree, "heater.json");  tree2 = hk.[load_model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.load_model.html)("heater.json")
hk.mlops.[to_onnx](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.to_onnx.html)(tree, "heater.onnx")           # needs the optional onnx package
print(hk.[model_card](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.model_card.html)(tree, X, y, name="Heater model", feature_names=names))
```

The third line produces a model card: a short Markdown document with the type and size of the model, its accuracy, the range of each input in the training data, the importance of each input and the range of its local coefficients, and the limits of the model. It is meant to travel with the file. A card looks like this:

```
# Heater model
- Model: ‘HingingHyperplaneTree‘ (hingekit 1.0), described 2026-12-12
- Target: y; inputs: x1, x2
- Linear regions visited by the data: 4

## Performance
| Data | Samples | RMSE | R2 |
| training | 800 | 0.1337 | 0.978 |

## Inputs
| Input | Range in the data | Importance | Local coefficient: min | mean | max |
| x1 | -1.988 to 1.998 | 0.52 | -1.24 | -0.0152 | 1.34 |
| x2 | -1.999 to 1.992 | 0.48 | -0.949 | 0.0646 | 0.944 |

## Limits
- Outside the ranges above the model extrapolates its outermost linear pieces.
- A region that holds few samples has a local model with little support.
```

With X_test and y_test the card adds a row for held-out data, and intended_use adds a sentence on what the model is for.

### 12.4 The model inside an optimisation problem

Often a model is built to support a decision: which operating point maximises the yield, which load distribution minimises the cost. If the model is piecewise linear, the decision problem can be solved to proven optimality. Each hinge is written with one binary variable and the four inequalities of eq. ([2.5]), with the inputs now as variables and the parameters as constants; the bound M of every hinge is computed from the box of the inputs, so it is as tight as the box allows. A tree is written with one binary variable per linear region, of which exactly one is switched on. The model becomes a set of mixed-integer linear constraints that any solver accepts. The idea is used on a large scale for energy systems, where hinge trees are identified from operating data and passed to an optimiser [[37]].

```
from hingekit.mlops import to_milp, optimize_output
problem = to_milp(net, bounds)        # matrices of the constraints, for any solver
best = optimize_output(net, bounds, maximize=True)
limited = optimize_output(net, bounds, maximize=True,
                          constraints=(np.ones((1, 5)), [2.5]))   # sum of the inputs <= 2.5
```

The object returned by [to_milp](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.to_milp.html) holds the constraint matrix A with its lower and upper sides, the variable bounds lb and ub, the vector integrality, and y_index, the position of the model output among the variables; the first n_features variables are the inputs. These are the arguments of scipy.optimize.milp and translate directly to other solvers. For a sum of six hinges in five inputs the formulation has 18 variables, of which 6 are binary. The solver finds the maximum of the model on the unit box, 30.86, in a fraction of a second, and the value agrees with the maximum computed independently from the region list of chapter [8]. With a budget on the sum of the inputs the best attainable value drops to 25.88. Both numbers are optima of the model. Whether they are attainable in the process depends on how well the model is supported by data at the solution, which is the subject of the next section.

### 12.5 Watching the inputs

A model is valid where it has seen data. For a hinge model this can be made specific, because the training data are distributed over its regions in known proportions. [DriftMonitor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.DriftMonitor.html) stores these proportions and the range of every input. For a new batch of data it reports two things: the share of samples outside the training ranges, where the model extrapolates its outermost planes, and the population stability index between the old and the new distribution over the regions. The index is near zero when the regions are used as before; by a common convention, values above 0.25 signal a shift that calls for action.

With the shares pr of the regions in the reference data and qr in the new data, the index is

| PSI=∑r(qr−pr)ln⁡qrpr, | (12.1) |
|---|---|

with a small floor on the shares so that an empty region does not make it infinite.

```
monitor = hk.[DriftMonitor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.DriftMonitor.html)(tree, psi_threshold=0.25, margin=0.05).fit(X_train)
report = monitor.check(X_new)
report["psi"], report["drift"]                 # the index and the alarm
report["reference_share"], report["new_share"] # per region; the last entry is "unseen"
report["out_of_range_share"], report["out_of_range_by_feature"]
monitor.extrapolation(X_new)                   # per row: is any input outside its range?
```

The margin widens the training range of every input by a fraction of its width before a sample counts as outside. The entry unseen_share is the share of new samples in regions that held no training data at all, the most direct sign that the model is asked about something it never saw.

![Figure 12.2](https://complexsystemsintelligence.github.io/hingekit/book/figures/use_monitoring.png)

Figure 12.2. Left: the share of samples in each region of a tree for the training data and for a batch in which one input has shifted. Right: prediction error on a process whose gain drifts, for the model as fitted and for the same model with recursive updating of its local models.

On data from the same source as the training set the index is 0.02. After a shift in one input it is 2.39, and 11 per cent of the samples lie outside the training range (fig. [12.2], left). The bar chart shows what an index alone cannot: which local models now carry the load, and whether they are ones that the training data supported well.

### 12.6 Following a process that changes

Processes age: catalysts deactivate, heat exchangers foul. Refitting the whole model for every change is neither necessary nor safe. A change of this kind usually alters the gains and offsets and leaves the structure of the nonlinearity in place. In a hinge model the structure is in the hinges and the gains are in the planes, so the two can be treated separately. [RecursiveUpdater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.RecursiveUpdater.html) keeps the hinges fixed and updates the plane of each region by recursive least squares with a forgetting factor, using only the samples that fall into that region.

![Algorithm](https://complexsystemsintelligence.github.io/hingekit/book/main_web16x.svg)

Algorithm [12.1] is recursive least squares with exponential forgetting, run separately for every region. A forgetting factor λ slightly below one weights a sample that is n steps old by λn; λ=0.995 gives a memory of about 200 samples. For a tree a sample updates the plane of its region. For a sum of hinges the positions of the hinges are frozen, and one filter updates the linear part and the amplitude of every hinge.

```
updater = hk.[RecursiveUpdater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.RecursiveUpdater.html)(tree, forgetting=0.995, X_reference=X_train)
for X_batch, y_batch in stream:
    y_hat = tree.predict(X_batch)       # use the model first
    updater.partial_fit(X_batch, y_batch)
```

In the experiment of fig. [12.2] (right) the gain of the process grows by forty per cent over the stream. The error of the fixed model rises steadily to 5.61; the updated model ends at 2.41. Each update is a rank-one operation on a small matrix, cheap enough for every sampling instant. Together with the drift monitor it makes a simple policy: update the planes continuously, and refit the hinges when the monitor reports that the data have moved to regions the model never knew.

### 12.7 Which tool works with which model

Not every tool applies to every model, and table [12.1] states the limits. Constraints enter through the quadratic programme of the clustering, so they exist for single hinges and for trees only. An exact list of regions needs a model whose boundaries are hyperplanes that can be enumerated. The mixed-integer formulation and the recursive update are written for the two models that are used most in control and optimisation.

The tools that need only local_models, namely sensitivities, drift and error monitoring, conformal intervals, the model card, the NARX wrapper and the controller, work with every model in the table.

Table 12.1. Support of the model-specific tools. C: constraints at identification; R: exact list of regions; F: fuzzy rule base; J: JSON file; O: ONNX export; M: mixed-integer export; U: recursive update.

| Model | C | R | F | J | O | M | U |
|---|---|---|---|---|---|---|---|
| Hinge tree | ∙ | ∙ | ∙ | ∙ | ∙ | ∙ | ∙ |
| Sum of hinges |  | ∙ | ∙ | ∙ | ∙ | ∙ | ∙ |
| Max-affine, DC, generalised |  | ∙ |  | ∙ | ∙ |  |  |
| Adaptive hinges |  |  |  | ∙ | ∙ |  |  |
| EHH network |  |  |  | ∙ | ∙ |  |  |
| PARC |  | ∙ |  | ∙ | ∙ |  |  |
| Shared hinges, several outputs |  |  |  | ∙ | ∙ |  |  |
| Boosted hinge trees |  |  |  | ∙ | ∙ |  |  |
| Additive hinge classifier |  | ∙ |  | ∙ | ∙ |  |  |
| Hinge tree classifier |  |  |  | ∙ |  |  |  |

### 12.8 Worked example: a model in use: file, card, export, optimisation, monitoring and updating

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/hingekit/blob/gh-pages/notebooks/auto_examples/book/ch12_use.ipynb)[This example in the gallery, with its notebook and script: `ch12_use.py`](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html)

One model is taken through every step of chapter [12]: cross-validated choice of its settings inside scikit-learn, storage and documentation, export to ONNX, optimisation of its inputs under constraints, monitoring of the inputs, and recursive updating while the process drifts.

The example is the script examples/book/ch12_use.py of the repository; the [example gallery of the documentation](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html) shows it with its outputs and offers it as a notebook.

#### 12.8.1 Choosing the settings with scikit-learn

The estimators work with the model-selection tools of scikit-learn. A grid search over the depth and the leaf size of a tree, inside a pipeline, is the usual five lines. The data are Friedman’s function with five inputs.

```
import json
import pathlib
import tempfile

import numpy as np
from sklearn.datasets import make_friedman1
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import hingekit as hk

X, y = make_friedman1(1600, noise=0.5, random_state=0)
X = X[:, :5]
names = ["x1", "x2", "x3", "x4", "x5"]
X_fit, y_fit, X_new, y_new = X[:1000], y[:1000], X[1000:], y[1000:]
search = GridSearchCV(
    make_pipeline(
        StandardScaler(),
        hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(method="newton", random_state=0),
    ),
    {
        "hinginghyperplanetree__max_depth": [1, 2, 3],
        "hinginghyperplanetree__min_samples_leaf": [20, 40],
    },
    scoring="neg_root_mean_squared_error",
    cv=4,
).fit(X_fit, y_fit)
print(
    "best settings:",
    {k.split("__")[1]: v for k, v in search.best_params_.items()},
)
print(
    f"cross-validated RMSE {-search.best_score_:.3f}, on new data "
    f"{hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(y_new, search.predict(X_new)):.3f}"
)
tree = hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(2, random_state=0).fit(X_fit, y_fit)
net = hk.[AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html)(6, n_restarts=2, random_state=0).fit(
    X_fit, y_fit
)
```

```
best settings: {’max_depth’: 3, ’min_samples_leaf’: 20}
cross-validated RMSE 0.753, on new data 0.724
```

#### 12.8.2 The file and the card

[save_model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.save_model.html) writes plain JSON. The listing shows the top-level keys, the size of the file, and that the restored model predicts identically. [model_card](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.model_card.html) writes the documentation that travels with the file; its first lines are printed.

```
folder = pathlib.Path(tempfile.mkdtemp())
path = hk.[save_model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.save_model.html)(tree, folder / "tree.json")
stored = json.loads(path.read_text())
print(
    "keys:", list(stored), f" size: {path.stat().st_size / 1024:.1f} kB"
)
restored = hk.[load_model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.load_model.html)(path)
print(
    "largest difference after reloading:",
    np.abs(restored.predict(X_new) - tree.predict(X_new)).max(),
)
card = hk.[model_card](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.model_card.html)(
    tree,
    X_fit,
    y_fit,
    X_test=X_new,
    y_test=y_new,
    name="Demo tree",
    feature_names=names,
    intended_use="Illustration in the book.",
)
print("\n".join(card.splitlines()[:14]))
```

```
keys: [’format’, ’schema’, ’hingekit_version’, ’type’, ’params’, ’n_features_in’, ’feature_n ...
largest difference after reloading: 0.0
# Demo tree

- Model: ‘HingingHyperplaneTree‘ (hingekit 1.0), described 2026-12-13
- Target: y; inputs: x1, x2, x3, x4, x5
- Linear regions visited by the data: 8
- Intended use: Illustration in the book.

## Performance

| Data | Samples | RMSE | R2 |
|---|---|---|---|
| training | 1000 | 0.841 | 0.973 |
| test | 600 | 0.9825 | 0.958 |
```

#### 12.8.3 Export to ONNX

[to_onnx](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.to_onnx.html) writes a graph of standard operators. The listing runs it in ONNX Runtime and compares with the Python model, for the tree and for the sum of hinges. The differences are those of single precision.

```
try:
    import onnxruntime as ort

    for label, model in (("tree", tree), ("sum of hinges", net)):
        hk.[to_onnx](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.to_onnx.html)(model, folder / "model.onnx")
        session = ort.InferenceSession(str(folder / "model.onnx"))
        out = session.run(
            None,
            {session.get_inputs()[0].name: X_new.astype(np.float32)},
        )[0]
        print(
            f"{label:14s} largest difference {np.abs(out.ravel() - model.predict(X_new)).max():.1e}"
        )
except ImportError:
    print(
        "onnx and onnxruntime are not installed; pip install hingekit[onnx] onnxruntime"
    )
```

```
tree           largest difference 3.7e-06
sum of hinges  largest difference 7.1e-06
```

#### 12.8.4 Optimising over the model

Which inputs maximise the predicted output? [optimize_output](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.optimize_output.html) writes the sum of hinges as a mixed-integer linear programme and solves it to proven optimality. Linear side constraints are added as rows: here a budget on the sum of the inputs, then a tighter one. The exact maximum from the region list confirms the unconstrained result. Without a budget, three of the five inputs of the optimum are at a bound of the box. An optimiser goes to the edge of what it is allowed, where a model has the least data, which is why the next cell matters.

```
box = np.c_[np.zeros(5), np.ones(5)]
problem = hk.[to_milp](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.to_milp.html)(net, box)
print(
    f"formulation: {problem.n_variables} variables, {problem.n_binaries} binary, "
    f"{problem.A.shape[0]} constraints"
)
print("constraint          optimum   at the inputs")
for label, cons in (
    ("none", None),
    ("sum of inputs <= 3", (np.ones((1, 5)), [3.0])),
    ("sum of inputs <= 2", (np.ones((1, 5)), [2.0])),
):
    best = hk.[optimize_output](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.optimize_output.html)(net, box, maximize=True, constraints=cons)
    print(f"{label:18s}  {best[’y’]:7.2f}   {np.round(best[’x’], 2)}")
print(
    f"maximum from the list of regions: {hk.[extrema](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.extrema.html)(net, box)[’max’]:.2f}"
)
```

```
formulation: 18 variables, 6 binary, 19 constraints
constraint          optimum   at the inputs
none                  30.83   [0.93 0.52 0.   1.   1.  ]
sum of inputs <= 3    28.53   [0.93 0.51 0.   1.   0.55]
sum of inputs <= 2    21.59   [0.65 0.35 0.   1.   0.  ]
maximum from the list of regions: 30.83
```

#### 12.8.5 Watching the inputs

[DriftMonitor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.DriftMonitor.html) remembers how the training data were spread over the regions of the model and the range of every input. Three batches are checked: new data from the same source, a batch in which the first input has shifted upwards, and a batch in which it has left its range. The index reacts to the first shift although every sample is still inside the training ranges: the data have moved between regions. The third batch is caught by both measures.

```
from hingekit import plotting

monitor = hk.[DriftMonitor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.DriftMonitor.html)(tree).fit(X_fit)
shifted, outside = X_new.copy(), X_new.copy()
shifted[:, 0] = 0.5 + 0.5 * shifted[:, 0]
outside[:, 0] = 0.6 + 0.6 * outside[:, 0]
print(
    "batch                 PSI   alarm  outside the ranges  in unseen regions"
)
reports = {}
for label, batch in (
    ("same source", X_new),
    ("x1 shifted", shifted),
    ("x1 out of range", outside),
):
    reports[label] = monitor.check(batch)
    r = reports[label]
    print(
        f"{label:19s}  {r[’psi’]:5.2f}  {r[’drift’]!s:5}  {r[’out_of_range_share’]:18.2f}"
        f"  {r[’unseen_share’]:17.2f}"
    )
with plotting.[style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html)():
    plotting.[plot_drift](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_drift.html)(reports["x1 out of range"])
```

```
batch                 PSI   alarm  outside the ranges  in unseen regions
same source           0.02  False                0.00               0.00
x1 shifted            1.15  True                 0.00               0.00
x1 out of range       1.42  True                 0.25               0.00
```

![Figure 12.3](https://complexsystemsintelligence.github.io/hingekit/book/figures/worked_ch12_1.png)

Figure 12.3. Share of the samples in each region of the tree, for the training data and for the batch whose first input left its range.

#### 12.8.6 Following a drifting process

The gain of the process grows by forty per cent over a stream of 3000 samples. [RecursiveUpdater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.RecursiveUpdater.html) keeps the hinges and updates the planes with recursive least squares. The forgetting factor sets the memory: a value near one averages over many samples and follows slowly, a smaller value follows faster. The table reports the error of the predictions made before each update, in the first and in the last third of the stream. Without updating the error more than triples. Here the drift is steady and the noise small, so the shortest memory follows best; with noisy data a short memory makes the planes themselves noisy, and the factor has to be chosen on recorded data.

```
stream_X = np.tile(X_fit, (3, 1))
drift = np.linspace(1.0, 1.4, stream_X.shape[0])
stream_y = drift * np.tile(y_fit, 3)
print("forgetting factor   RMSE, first third   RMSE, last third")
for forgetting in (None, 0.999, 0.995, 0.98):
    model = hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(2, random_state=0).fit(
        X_fit, y_fit
    )
    updater = (
        None
        if forgetting is None
        else hk.[RecursiveUpdater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.RecursiveUpdater.html)(
            model, forgetting=forgetting, X_reference=X_fit
        )
    )
    errors = 
    for start in range(0, stream_X.shape[0], 50):
        xb, yb = (
            stream_X[start : start + 50],
            stream_y[start : start + 50],
        )
        errors.append(np.mean((yb - model.predict(xb)) ** 2))
        if updater is not None:
            updater.partial_fit(xb, yb)
    third = len(errors) // 3
    label = "no update" if forgetting is None else f"{forgetting}"
    print(
        f"{label:17s}   {np.sqrt(np.mean(errors[:third])):17.2f}   "
        f"{np.sqrt(np.mean(errors[-third:])):16.2f}"
    )
```

```
forgetting factor   RMSE, first third   RMSE, last third
no update                        1.43               5.12
0.999                            1.13               2.61
0.995                            1.11               2.12
0.98                             1.07               1.45
```

In a nutshell: A model in use

Store with [save_model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.save_model.html) and document with [model_card](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.model_card.html). Export with [to_onnx](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.to_onnx.html) for other runtimes and with [to_milp](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.to_milp.html) for optimisers. Watch the inputs with [DriftMonitor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.DriftMonitor.html) and the errors with [PerformanceMonitor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.PerformanceMonitor.html). Follow slow changes with [RecursiveUpdater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.RecursiveUpdater.html); refit when the monitors report that the data have left the regions the model knows.
