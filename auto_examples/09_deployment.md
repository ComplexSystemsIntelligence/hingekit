> Chapter 12 of the book, From a fitted model to a model in use, explains the method.

Source: https://complexsystemsintelligence.github.io/hingekit/auto_examples/09_deployment.html

# A model in use: file, ONNX, optimisation, drift monitoring and recursive updating

In the book

[Chapter 12 of the book](https://complexsystemsintelligence.github.io/hingekit/book/12-from-a-fitted-model-to.html), *From a fitted model to a model in use*, explains the method. Its worked example, [A model in use: file, card, export, optimisation, monitoring and updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html#sphx-glr-auto-examples-book-ch12-use-py), goes through the functions and their parameters step by step.

```
1. A file that is not a pickle
   tree.json: 4484 bytes of JSON; the loaded model predicts the same: True

2. ONNX
   (onnx and onnxruntime are not installed)

3. The model inside an optimisation problem
   mixed-integer programme: 18 variables, 6 binary
   largest output on the unit box: 30.861 at x = [0.87, 0.58, 0.0, 1.0, 1.0]
   the same from the list of regions: 30.861
   with x1 + ... + x5 <= 2.5: 25.876 at x = [0.89, 0.58, 0.0, 1.0, 0.03]

4. Watching the inputs
                              stability index   outside the range   drift
   new data, same conditions       0.019              0.0 %         False
   x1 moved towards its upper end  2.394             10.8 %         True

5. Following a process that changes
   RMSE on the changed process, model as fitted : 4.556
   after 800 recursive updates          : 1.027

6. The model card (first lines)
   |---|---|---|---|
   | training | 800 | 1.002 | 0.973 |
   | test | 400 | 1.027 | 0.970 |

   ## Inputs

```

```Python
import tempfile
from pathlib import [Path](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

import numpy as np
from sklearn.datasets import [make_friedman1](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_friedman1.html#sklearn.datasets.make_friedman1)

from hingekit import (
    [AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor),
    [DriftMonitor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.DriftMonitor.html#hingekit.mlops.DriftMonitor),
    [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree),
    [RecursiveUpdater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.RecursiveUpdater.html#hingekit.mlops.RecursiveUpdater),
    extrema,
    load_model,
    model_card,
    [rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse),
    save_model,
)
from hingekit.mlops import [optimize_output](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.optimize_output.html#hingekit.mlops.optimize_output), [to_milp](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.to_milp.html#hingekit.mlops.to_milp), [to_onnx](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.to_onnx.html#hingekit.mlops.to_onnx)

[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [make_friedman1](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_friedman1.html#sklearn.datasets.make_friedman1)(1200, noise=0.5, random_state=0)
[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, :5]
[names](https://docs.python.org/3/builtins/stdtypes.html#list) = ["x1", "x2", "x3", "x4", "x5"]
[tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree) = [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)(2, random_state=0).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:800], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:800])
[net](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor) = [AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor)(6, n_restarts=2, init="tree", random_state=0).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:800], [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:800])
[folder](https://docs.python.org/3/library/pathlib.html#pathlib.PosixPath) = [Path](https://docs.python.org/3/library/pathlib.html#pathlib.Path)([tempfile.mkdtemp](https://docs.python.org/3/library/tempfile.html#tempfile.mkdtemp)())

print("1. A file that is not a pickle")
[path](https://docs.python.org/3/library/pathlib.html#pathlib.PosixPath) = save_model([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), [folder](https://docs.python.org/3/library/pathlib.html#pathlib.PosixPath) / "tree.json")
print(
    f"   {[path.name](https://docs.python.org/3/library/pathlib.html#pathlib.PurePath.name)}: {[path.stat](https://docs.python.org/3/library/pathlib.html#pathlib.Path.stat)().st_size} bytes of JSON; "
    f"the loaded model predicts the same: {[np.allclose](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html#numpy.allclose)(load_model([path](https://docs.python.org/3/library/pathlib.html#pathlib.PosixPath)).predict([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), [tree.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)))}"
)

print("\n2. ONNX")
try:
    import onnxruntime

    proto = [to_onnx](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.to_onnx.html#hingekit.mlops.to_onnx)([net](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [folder](https://docs.python.org/3/library/pathlib.html#pathlib.PosixPath) / "net.onnx")
    session = onnxruntime.InferenceSession(proto.SerializeToString())
    out = session.run(None, {"X": [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray).astype([np.float32](https://numpy.org/doc/stable/reference/arrays.scalars.html#numpy.float32))})[0].ravel()
    print(
        f"   graph with {len(proto.graph.node)} nodes; largest difference to predict(): "
        f"{'below 1e-4' if [np.abs](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.html#numpy.ufunc)(out - [net.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor.predict)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))).max() < 1e-4 else 'above 1e-4'}"
    )
except ImportError:
    print("   (onnx and onnxruntime are not installed)")

print("\n3. The model inside an optimisation problem")
[box](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.c_](https://numpy.org/doc/stable/reference/generated/numpy.c_.html#numpy.c_)[[np.zeros](https://numpy.org/doc/stable/reference/generated/numpy.zeros.html#numpy.zeros)(5), [np.ones](https://numpy.org/doc/stable/reference/generated/numpy.ones.html#numpy.ones)(5)]
[problem](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.MILPModel.html#hingekit.mlops.MILPModel) = [to_milp](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.to_milp.html#hingekit.mlops.to_milp)([net](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [box](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[best](https://docs.python.org/3/builtins/stdtypes.html#dict) = [optimize_output](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.optimize_output.html#hingekit.mlops.optimize_output)([net](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [box](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), maximize=True)
print(f"   mixed-integer programme: {[problem](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.MILPModel.html#hingekit.mlops.MILPModel).n_variables} variables, {[problem](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.MILPModel.html#hingekit.mlops.MILPModel).n_binaries} binary")
print(
    f"   largest output on the unit box: {[best](https://docs.python.org/3/builtins/stdtypes.html#dict)['y']:.3f} at x = {[np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)([best](https://docs.python.org/3/builtins/stdtypes.html#dict)['x'], 2).tolist()}"
)
print(f"   the same from the list of regions: {extrema([net](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [box](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))['max']:.3f}")
[limited](https://docs.python.org/3/builtins/stdtypes.html#dict) = [optimize_output](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.optimize_output.html#hingekit.mlops.optimize_output)([net](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor), [box](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), maximize=True, constraints=([np.ones](https://numpy.org/doc/stable/reference/generated/numpy.ones.html#numpy.ones)((1, 5)), [2.5]))
print(
    f"   with x1 + ... + x5 <= 2.5: {[limited](https://docs.python.org/3/builtins/stdtypes.html#dict)['y']:.3f} at x = {[np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)([limited](https://docs.python.org/3/builtins/stdtypes.html#dict)['x'], 2).tolist()}"
)

print("\n4. Watching the inputs")
[monitor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.DriftMonitor.html#hingekit.mlops.DriftMonitor) = [DriftMonitor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.DriftMonitor.html#hingekit.mlops.DriftMonitor)([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree)).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:800])
[same](https://docs.python.org/3/builtins/stdtypes.html#dict) = [monitor.check](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.DriftMonitor.html#hingekit.mlops.DriftMonitor.check)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[800:])
[moved](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[800:].copy()
[moved](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0] = 0.5 * [moved](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, 0] + 0.6
[shifted](https://docs.python.org/3/builtins/stdtypes.html#dict) = [monitor.check](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.DriftMonitor.html#hingekit.mlops.DriftMonitor.check)([moved](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print("                              stability index   outside the range   drift")
print(
    f"   new data, same conditions       {[same](https://docs.python.org/3/builtins/stdtypes.html#dict)['psi']:.3f}             "
    f"{100 * [same](https://docs.python.org/3/builtins/stdtypes.html#dict)['out_of_range_share']:4.1f} %         {[same](https://docs.python.org/3/builtins/stdtypes.html#dict)['drift']}"
)
print(
    f"   x1 moved towards its upper end  {[shifted](https://docs.python.org/3/builtins/stdtypes.html#dict)['psi']:.3f}             "
    f"{100 * [shifted](https://docs.python.org/3/builtins/stdtypes.html#dict)['out_of_range_share']:4.1f} %         {[shifted](https://docs.python.org/3/builtins/stdtypes.html#dict)['drift']}"
)

print("\n5. Following a process that changes")
[changed](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = 1.2 * [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) + 1.5  # the gain and the offset of the process have moved
print(
    f"   RMSE on the changed process, model as fitted : {[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([changed](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[800:], [tree.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[800:])):.3f}"
)
[updater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.RecursiveUpdater.html#hingekit.mlops.RecursiveUpdater) = [RecursiveUpdater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.RecursiveUpdater.html#hingekit.mlops.RecursiveUpdater)([tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree), forgetting=0.998, initial_covariance=100.0, X_reference=[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:800])
[updater.partial_fit](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.RecursiveUpdater.html#hingekit.mlops.RecursiveUpdater.partial_fit)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:800], [changed](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:800])
print(
    f"   after {[updater.n_updates_](https://docs.python.org/3/builtins/functions.html#int)} recursive updates          : {[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([changed](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[800:], [tree.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree.predict)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[800:])):.3f}"
)

print("\n6. The model card (first lines)")
[card](https://docs.python.org/3/builtins/stdtypes.html#str) = model_card(
    [tree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree),
    [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:800],
    [changed](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:800],
    name="Friedman tree",
    feature_names=[names](https://docs.python.org/3/builtins/stdtypes.html#list),
    X_test=[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[800:],
    y_test=[changed](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[800:],
)
print("\n".join("   " + line for line in [card](https://docs.python.org/3/builtins/stdtypes.html#str).splitlines()[9:14]))

```

**Total running time of the script:** (0 minutes 1.658 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
