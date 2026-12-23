<p align="center"><img src="https://raw.githubusercontent.com/ComplexSystemsIntelligence/hingekit/main/docs/_static/banner.png" alt="hingekit: hinging hyperplanes in Python"></p>

# hingekit

[![tests](https://github.com/ComplexSystemsIntelligence/hingekit/actions/workflows/ci.yml/badge.svg)](https://github.com/ComplexSystemsIntelligence/hingekit/actions/workflows/ci.yml)
[![docs](https://img.shields.io/badge/docs-gallery%20%2B%20API-285780)](https://complexsystemsintelligence.github.io/hingekit)
[![book](https://img.shields.io/badge/book-PDF%20%C2%B7%20EPUB%20%C2%B7%20web-D55E00)](https://complexsystemsintelligence.github.io/hingekit/book.html)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25146451.svg)](https://doi.org/10.5281/zenodo.25146451)
[![PyPI](https://img.shields.io/pypi/v/hingekit.svg)](https://pypi.org/project/hingekit/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/ComplexSystemsIntelligence/hingekit/blob/main/LICENSE)

Hinging hyperplane models, from identification to use.

How does hingekit compare with other packages for hinging hyperplane models? See [choosing a package](https://complexsystemsintelligence.github.io/hingekit/choosing.html).

A hinge is the maximum or the minimum of two hyperplanes; the rectified linear unit is
the special case in which one plane is zero.  Every model in `hingekit` is built from
hinges and is therefore piecewise linear: inside a region it is an ordinary linear
model, which can be read, checked against what is known about the process, and handed
to a controller or an optimiser.

```bash
pip install hingekit            # NumPy, SciPy and scikit-learn
pip install "hingekit[plot]"    # with matplotlib
pip install "hingekit[onnx]"    # with ONNX export
```

```python
import numpy as np
from hingekit import HingingHyperplaneTree

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, size=(600, 2))
y = np.maximum(X[:, 0] + X[:, 1], 0.5 - X[:, 0] + 0.5 * X[:, 1]) + 0.05 * rng.standard_normal(600)

tree = HingingHyperplaneTree(max_depth=0, random_state=0).fit(X, y)
print(tree.describe(["x1", "x2"]))
```

```text
node 0 [N=600, RMSE=0.051, rho=1.00]: y = max(h1, h2)
    h1 = -0.991*x1 +0.499*x2 +0.501
    h2 = +1.05*x1 +1*x2 -0.0272
```

## What is in the package

| Task | Tools |
|---|---|
| Find one hinge | `fit_hinge` (constrained fuzzy c-regression), `fit_hinge_classical` (hinge finding, damped Newton), `fit_hinges_global` (mixed-integer programming) |
| Regression | `HingingHyperplaneTree`, `AdditiveHingeRegressor` (a ReLU network with a skip connection), `MaxAffineRegressor`, `DCHingeRegressor`, `GeneralizedHingeRegressor`, `AdaptiveHingeRegressor` (stepwise or Lasso pruning), `EHHRegressor`, `PARCRegressor`, `MultiOutputHingeRegressor`, `HingeBoostingRegressor` |
| Model size | `hingekit.selection`: `pruning_path`, `prune_tree`, `information_criteria`, `select_size` |
| Classification | `AdditiveHingeClassifier`, `HingeTreeClassifier` |
| Prior knowledge | `hingekit.constraints`: monotonicity, coefficient and gain bounds, shared dynamics, imposed exactly on every local model |
| Exact analysis | `hingekit.analysis`: linear regions, extrema, monotonicity, continuity, steepest slope |
| Reading the model | `hingekit.interpret`: ranking, pruning and merging hinges, importance; `FuzzyHingeModel`: fuzzy rules, soft trees |
| Dynamic systems | `NARXModel`, `HammersteinModel`, `WienerModel`, `fit_simulation`, `free_run`, `arx_properties`, `PredictiveController`, process simulators |
| Uncertainty | `ConformalIntervals` (by region), `local_confidence_band`, `PerformanceMonitor` |
| Models in use | `hingekit.mlops`: JSON files, ONNX, mixed-integer formulations, `DriftMonitor`, `RecursiveUpdater`, `model_card` |
| Pictures | `hingekit.plotting` |

All estimators follow the scikit-learn interface and work in pipelines and searches.

## Examples

Fourteen scripts in `examples/` run in seconds each; what they print is recorded in
`examples/output/`.

Eleven longer scripts in `examples/book/` are the worked examples of the book, one per
chapter: each goes through an algorithm step by step, varies its parameters and reads the
results. The book prints them as the closing sections of its chapters, the gallery shows
them with their figures, and every API page links to the chapter and the examples that
use the class or function.

| Script | Subject |
|---|---|
| `01_quickstart.py` | one hinge, a tree, reading the model |
| `02_relu_network.py` | a sum of hinges is a ReLU network |
| `03_constraints.py` | monotonicity and gain bounds |
| `04_dynamic_model.py`, `05_predictive_control.py` | a water heater: identification and control |
| `06_generalised_and_adaptive.py` | convex, difference-of-convex, adaptive and boosted models |
| `07_classification.py` | a bent class boundary |
| `08_reading_the_model.py` | regions, exact answers, ranking, fuzzy rules |
| `09_deployment.py` | file, ONNX, optimisation, drift, recursive updating |
| `10_ph_process.py` | a process whose gain changes by orders of magnitude |
| `11_model_size.py` | pruning a tree, information criteria, the number of hinges |
| `12_uncertainty.py` | prediction intervals by region, monitoring of the error |
| `13_structured_dynamics.py` | Hammerstein and Wiener models, fitting to the free run |
| `14_ehh_parc_multioutput.py` | EHH networks, PARC, shared hinges |

## Documentation and book

- Documentation with an example gallery and the API reference: <https://complexsystemsintelligence.github.io/hingekit>
- The companion book, *Hinging Hyperplanes in Python: The hingekit toolbox* (CC BY 4.0), as
  [web edition](https://complexsystemsintelligence.github.io/hingekit/book/),
  [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf) and
  [EPUB](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.epub). Its sources are in `book/`;
  `python book/build_figures.py && python book/build_numbers.py` recomputes every figure and number.
- The examples as notebooks, e.g. the
  [quickstart in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/hingekit/blob/gh-pages/notebooks/01_quickstart.ipynb).

## Where the methods come from

The identification of a hinge by fuzzy clustering, the tree, the constraints and the
use of the tree in predictive control are the work of the authors:

- T. Kenesei, J. Abonyi, "Hinging hyperplane based regression tree identified by fuzzy
  clustering and its application", *Applied Soft Computing* 13(2), 782-792, 2013.
- T. Kenesei, J. Abonyi, *Interpretability of Computational Intelligence-Based
  Regression Models*, SpringerBriefs in Computer Science, Springer, 2015.

The other models follow Breiman (1993), Pucar and Sjöberg (1998), Wang and Sun (2005),
Xu, Huang and Wang (2009), Roll, Bemporad and Ljung (2004) and Li, Lin and Xu (2026);
the docstrings give the references.

## Citing

T. Kenesei, J. Abonyi, *hingekit: hinging hyperplane models from identification to use*, 2026,
[doi:10.5281/zenodo.25146451](https://doi.org/10.5281/zenodo.25146451) (all versions; version 1.0.1: [doi:10.5281/zenodo.25567359](https://doi.org/10.5281/zenodo.25567359)).
Please cite also the original publications of the methods you use; see `CITATION.cff` and the
[citing page](https://complexsystemsintelligence.github.io/hingekit/citing.html).

## Authors and licence

Tamás Kenesei and János Abonyi, University of Pannonia.  MIT licence.  Supported by
the National Research, Development and Innovation Office of Hungary (NKFIH) through the
ADVANCED_26 - 157695 project.
