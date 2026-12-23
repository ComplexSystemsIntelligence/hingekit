"""
A model in use: file, ONNX, optimisation, drift monitoring and recursive updating
=================================================================================

.. admonition:: In the book

   `Chapter 12 of the book <../book/12-from-a-fitted-model-to.html>`__, *From a fitted model to a model in use*, explains the method. Its worked example, :ref:`sphx_glr_auto_examples_book_ch12_use.py`, goes through the functions and their parameters step by step.
"""

import tempfile
from pathlib import Path

import numpy as np
from sklearn.datasets import make_friedman1

from hingekit import (
    AdditiveHingeRegressor,
    DriftMonitor,
    HingingHyperplaneTree,
    RecursiveUpdater,
    extrema,
    load_model,
    model_card,
    rmse,
    save_model,
)
from hingekit.mlops import optimize_output, to_milp, to_onnx

X, y = make_friedman1(1200, noise=0.5, random_state=0)
X = X[:, :5]
names = ["x1", "x2", "x3", "x4", "x5"]
tree = HingingHyperplaneTree(2, random_state=0).fit(X[:800], y[:800])
net = AdditiveHingeRegressor(6, n_restarts=2, init="tree", random_state=0).fit(X[:800], y[:800])
folder = Path(tempfile.mkdtemp())

print("1. A file that is not a pickle")
path = save_model(tree, folder / "tree.json")
print(
    f"   {path.name}: {path.stat().st_size} bytes of JSON; "
    f"the loaded model predicts the same: {np.allclose(load_model(path).predict(X), tree.predict(X))}"
)

print("\n2. ONNX")
try:
    import onnxruntime

    proto = to_onnx(net, folder / "net.onnx")
    session = onnxruntime.InferenceSession(proto.SerializeToString())
    out = session.run(None, {"X": X.astype(np.float32)})[0].ravel()
    print(
        f"   graph with {len(proto.graph.node)} nodes; largest difference to predict(): "
        f"{'below 1e-4' if np.abs(out - net.predict(X)).max() < 1e-4 else 'above 1e-4'}"
    )
except ImportError:
    print("   (onnx and onnxruntime are not installed)")

print("\n3. The model inside an optimisation problem")
box = np.c_[np.zeros(5), np.ones(5)]
problem = to_milp(net, box)
best = optimize_output(net, box, maximize=True)
print(f"   mixed-integer programme: {problem.n_variables} variables, {problem.n_binaries} binary")
print(
    f"   largest output on the unit box: {best['y']:.3f} at x = {np.round(best['x'], 2).tolist()}"
)
print(f"   the same from the list of regions: {extrema(net, box)['max']:.3f}")
limited = optimize_output(net, box, maximize=True, constraints=(np.ones((1, 5)), [2.5]))
print(
    f"   with x1 + ... + x5 <= 2.5: {limited['y']:.3f} at x = {np.round(limited['x'], 2).tolist()}"
)

print("\n4. Watching the inputs")
monitor = DriftMonitor(tree).fit(X[:800])
same = monitor.check(X[800:])
moved = X[800:].copy()
moved[:, 0] = 0.5 * moved[:, 0] + 0.6
shifted = monitor.check(moved)
print("                              stability index   outside the range   drift")
print(
    f"   new data, same conditions       {same['psi']:.3f}             "
    f"{100 * same['out_of_range_share']:4.1f} %         {same['drift']}"
)
print(
    f"   x1 moved towards its upper end  {shifted['psi']:.3f}             "
    f"{100 * shifted['out_of_range_share']:4.1f} %         {shifted['drift']}"
)

print("\n5. Following a process that changes")
changed = 1.2 * y + 1.5  # the gain and the offset of the process have moved
print(
    f"   RMSE on the changed process, model as fitted : {rmse(changed[800:], tree.predict(X[800:])):.3f}"
)
updater = RecursiveUpdater(tree, forgetting=0.998, initial_covariance=100.0, X_reference=X[:800])
updater.partial_fit(X[:800], changed[:800])
print(
    f"   after {updater.n_updates_} recursive updates          : {rmse(changed[800:], tree.predict(X[800:])):.3f}"
)

print("\n6. The model card (first lines)")
card = model_card(
    tree,
    X[:800],
    changed[:800],
    name="Friedman tree",
    feature_names=names,
    X_test=X[800:],
    y_test=changed[800:],
)
print("\n".join("   " + line for line in card.splitlines()[9:14]))
