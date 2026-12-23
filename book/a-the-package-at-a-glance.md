# A The package at a glance

> The package requires Python 3.10 or later with NumPy, SciPy and scikit-learn. fit_hinge, HingingHyperplaneTree: clustering-based identification with constraints

Source: https://complexsystemsintelligence.github.io/hingekit/book/a-the-package-at-a-glance.html

## Appendix A
The package at a glance

### A.1 Installation

The package requires Python 3.10 or later with NumPy, SciPy and scikit-learn.

```
pip install hingekit              # the estimators and the analysis tools
pip install "hingekit[plot]"      # with matplotlib, for hingekit.plotting
pip install "hingekit[onnx]"      # with onnx, for the ONNX export
```

### A.2 Modules

| Module | Contents |
|---|---|
| hinge | [fit_hinge](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.fit_hinge.html), [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html): clustering-based identification with constraints |
| hingefinding | [fit_hinge_classical](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hingefinding.fit_hinge_classical.html): hinge-finding algorithm and damped Newton |
| globalfit | [fit_hinges_global](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.globalfit.fit_hinges_global.html): mixed-integer programme, proven optimum |
| additive | [AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html): sums of hinges |
| general | [MaxAffineRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.MaxAffineRegressor.html), [DCHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.DCHingeRegressor.html), [GeneralizedHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.GeneralizedHingeRegressor.html) |
| adaptive | [AdaptiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html): adaptive hinging hyperplanes |
| ensemble | [HingeBoostingRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ensemble.HingeBoostingRegressor.html) |
| lattice | [EHHRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.EHHRegressor.html), [PARCRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.PARCRegressor.html), [MultiOutputHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.MultiOutputHingeRegressor.html) |
| classify | [AdditiveHingeClassifier](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html), [HingeTreeClassifier](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.HingeTreeClassifier.html) |
| selection | pruning of trees, information criteria, cross-validated size |
| constraints | constructors of linear constraints on local models |
| analysis | regions, extrema, monotonicity, Lipschitz constant, continuity |
| interpret | ranking, pruning, merging, sensitivities |
| fuzzy | [FuzzyHingeModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html): rules, memberships, soft tree, hinge map |
| ols | error reduction ratios and forward selection by orthogonal least squares |
| dynamics | [NARXModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html), regressors, free run, local ARX properties, order selection |
| structured | [HammersteinModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.HammersteinModel.html), [WienerModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.WienerModel.html), [fit_simulation](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.fit_simulation.html) |
| control | [PredictiveController](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.PredictiveController.html), [run_closed_loop](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.run_closed_loop.html) |
| uncertainty | conformal intervals, confidence bands, error monitoring |
| mlops | JSON, ONNX, mixed-integer export, drift monitor, recursive update, model card |
| datasets, processes | synthetic data; simulators of the water heater and the pH process |
| plotting | the figures of this book |

### A.3 Examples

The directory examples/ holds fourteen runnable scripts with recorded outputs; with --plot they also draw their figures. In their order: quickstart (1), the sum of hinges as a network (2), constraints (3), dynamic models (4), predictive control (5), generalised and adaptive models (6), classification (7), reading a model (8), deployment (9), the pH process (10), model size and pruning (11), uncertainty (12), structured dynamics (13), and EHH, PARC and shared hinges (14). The documentation shows them as a gallery and offers each as a notebook. A second directory, examples/book/, holds the worked examples that close chapter [2] to chapter [12]. The book prints their code and output, and the gallery shows them with their figures, so a section of the book and a page of the gallery always agree.

### A.4 Result objects and figures

Several functions return small objects instead of estimators. [HingeFit](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeFit.html) is the result of [fit_hinge](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.fit_hinge.html), with the hinge, the memberships and the convergence record; [GlobalHingeFit](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.globalfit.GlobalHingeFit.html) is the result of [fit_hinges_global](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.globalfit.fit_hinges_global.html), with the planes, the sum of absolute errors and the proof of optimality; [HingeNode](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeNode.html) is one node of a tree, with its hinge, its error and its children; [BasisFunction](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.BasisFunction.html) is one term of the adaptive model, with its inputs, knots and directions; [OLSResult](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ols.OLSResult.html) holds the order and the error reduction ratios of a forward selection; and [MILPModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.MILPModel.html) holds the matrices of the mixed-integer form of a model.

The module hingekit.plotting draws the figures of the book, and each function returns the axes, so the figures can be extended. For models with one input, [plot_hinge_tree_1d](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_hinge_tree_1d.html) shows the data, the output and the hinge positions of a tree, [plot_tree_1d](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_tree_1d.html) draws the tree with one panel per node, and [plot_additive_units_1d](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_additive_units_1d.html) shows a sum of hinges with its parts. For two inputs, [plot_regions_2d](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_regions_2d.html) maps the linear regions and [plot_decision_regions_2d](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_decision_regions_2d.html) the predicted classes. [plot_error_reduction](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_error_reduction.html), [plot_memberships](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_memberships.html) and [plot_gate_map](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_gate_map.html) belong to the interpretation tools; [plot_pruning_path](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_pruning_path.html) and [plot_intervals](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_intervals.html) to the choice of the size and to the prediction intervals; [plot_simulation](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_simulation.html), [plot_static_curve](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_static_curve.html) and [plot_closed_loop](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_closed_loop.html) to the dynamic models; and [plot_drift](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_drift.html) to the monitoring of the inputs. The context manager plotting.[style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html)() applies the chart settings of the book.

### A.5 Reproducing the book

The repository contains the sources of the book in book/. Four scripts generate everything that is computed. build_figures.py draws the figures of the chapters and writes the numbers quoted in the text to a file; build_numbers.py turns that file into the macros that the chapters use and generates the benchmark tables and chapters [B] and [D] from the source; build_worked.py runs the worked examples and writes their sections, with code, output and figures; and build_crossref.py records, for every public name, the chapters and examples that use it, from which the links between the book, the gallery and the online reference are made. The examples in examples/ have recorded outputs, and the test suite compares several of them with the recordings.

### A.6 Citing

If the package contributes to published work, please cite this book and the article that introduced the identification method [[1]]. The repository carries a CITATION.cff file with the current reference.
