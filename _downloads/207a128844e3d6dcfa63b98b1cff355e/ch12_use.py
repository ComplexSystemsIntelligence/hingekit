"""
A model in use: file, card, export, optimisation, monitoring and updating
=========================================================================

One model is taken through every step of `Chapter 12 of the book <../../book/12-from-a-fitted-model-to.html>`__: cross-validated choice of
its settings inside scikit-learn, storage and documentation, export to ONNX,
optimisation of its inputs under constraints, monitoring of the inputs, and
recursive updating while the process drifts.

.. admonition:: In the book

   This page is the worked example of `Chapter 12 of the book <../../book/12-from-a-fitted-model-to.html>`__, *From a fitted model to a model in use*, which gives the theory, the algorithms and the parameters behind it. The same code and output close the chapter in the `web edition <../../book/12-from-a-fitted-model-to.html#worked-example>`__ and in the `PDF <../../hingekit-book.pdf>`__. Every function used below links to its page in the API reference.
"""

# %%
# Choosing the settings with scikit-learn
# ---------------------------------------
# The estimators work with the model-selection tools of scikit-learn. A grid
# search over the depth and the leaf size of a tree, inside a pipeline, is the
# usual five lines. The data are Friedman's function with five inputs.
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
        hk.HingingHyperplaneTree(method="newton", random_state=0),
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
    f"{hk.rmse(y_new, search.predict(X_new)):.3f}"
)
tree = hk.HingingHyperplaneTree(2, random_state=0).fit(X_fit, y_fit)
net = hk.AdditiveHingeRegressor(6, n_restarts=2, random_state=0).fit(
    X_fit, y_fit
)

# %%
# The file and the card
# ---------------------
# ``save_model`` writes plain JSON. The listing shows the top-level keys, the
# size of the file, and that the restored model predicts identically.
# ``model_card`` writes the documentation that travels with the file; its first
# lines are printed.
folder = pathlib.Path(tempfile.mkdtemp())
path = hk.save_model(tree, folder / "tree.json")
stored = json.loads(path.read_text())
print(
    "keys:", list(stored), f" size: {path.stat().st_size / 1024:.1f} kB"
)
restored = hk.load_model(path)
print(
    "largest difference after reloading:",
    np.abs(restored.predict(X_new) - tree.predict(X_new)).max(),
)
card = hk.model_card(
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

# %%
# Export to ONNX
# --------------
# ``to_onnx`` writes a graph of standard operators. The listing runs it in
# ONNX Runtime and compares with the Python model, for the tree and for the sum
# of hinges. The differences are those of single precision.
try:
    import onnxruntime as ort

    for label, model in (("tree", tree), ("sum of hinges", net)):
        hk.to_onnx(model, folder / "model.onnx")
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

# %%
# Optimising over the model
# -------------------------
# Which inputs maximise the predicted output? ``optimize_output`` writes the
# sum of hinges as a mixed-integer linear programme and solves it to proven
# optimality. Linear side constraints are added as rows: here a budget on the
# sum of the inputs, then a tighter one. The exact maximum from the region list
# confirms the unconstrained result. Without a budget, three of the five
# inputs of the optimum are at a bound of the box. An optimiser goes to the
# edge of what it is allowed, where a model has the least data, which is why
# the next cell matters.
box = np.c_[np.zeros(5), np.ones(5)]
problem = hk.to_milp(net, box)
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
    best = hk.optimize_output(net, box, maximize=True, constraints=cons)
    print(f"{label:18s}  {best['y']:7.2f}   {np.round(best['x'], 2)}")
print(
    f"maximum from the list of regions: {hk.extrema(net, box)['max']:.2f}"
)

# %%
# Watching the inputs
# -------------------
# ``DriftMonitor`` remembers how the training data were spread over the regions
# of the model and the range of every input. Three batches are checked: new
# data from the same source, a batch in which the first input has shifted
# upwards, and a batch in which it has left its range. The index reacts to the
# first shift although every sample is still inside the training ranges: the
# data have moved between regions. The third batch is caught by both measures.
#
# Share of the samples in each region of the tree, for the training
# data and for the batch whose first input left its range.
from hingekit import plotting

monitor = hk.DriftMonitor(tree).fit(X_fit)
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
        f"{label:19s}  {r['psi']:5.2f}  {r['drift']!s:5}  {r['out_of_range_share']:18.2f}"
        f"  {r['unseen_share']:17.2f}"
    )
with plotting.style():
    plotting.plot_drift(reports["x1 out of range"])

# %%
# Following a drifting process
# ----------------------------
# The gain of the process grows by forty per cent over a stream of 3000
# samples. ``RecursiveUpdater`` keeps the hinges and updates the planes with
# recursive least squares. The forgetting factor sets the memory: a value near
# one averages over many samples and follows slowly, a smaller value follows
# faster. The table reports the error of the predictions made before each
# update, in the first and in the last third of the stream. Without updating
# the error more than triples. Here the drift is steady and the noise small,
# so the shortest memory follows best; with noisy data a short memory makes
# the planes themselves noisy, and the factor has to be chosen on recorded
# data.
stream_X = np.tile(X_fit, (3, 1))
drift = np.linspace(1.0, 1.4, stream_X.shape[0])
stream_y = drift * np.tile(y_fit, 3)
print("forgetting factor   RMSE, first third   RMSE, last third")
for forgetting in (None, 0.999, 0.995, 0.98):
    model = hk.HingingHyperplaneTree(2, random_state=0).fit(
        X_fit, y_fit
    )
    updater = (
        None
        if forgetting is None
        else hk.RecursiveUpdater(
            model, forgetting=forgetting, X_reference=X_fit
        )
    )
    errors = []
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
