# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## Unreleased

### Documentation
- The book and the docstring of `fit_hinge` give the membership rule that the package
  uses, with the exponent `2 / (m - 1)` on the squared errors, and explain how it differs
  from the minimiser of the clustering functional.  The book also describes how
  `fit_hinge_classical` really starts.  No result changes.

## 1.0.1 - 2026-12-23

### Fixed
- `RecursiveUpdater`: the covariance matrix grew without bound while the inputs stayed
  constant, and the model was lost.  Above the new parameter `max_trace` (default
  `"auto"`, ten times the initial trace) the forgetting is switched off, and the matrix
  is kept symmetric.  `max_trace=None` restores the old behaviour.

Results change only for long periods of constant inputs; the examples and the book are
unchanged.

## 1.0 - 2026-12-12

The package now covers hinging hyperplane models only, and covers them from
identification to use.  Authors: Tamás Kenesei and János Abonyi.

### Added

- **Worked examples of the book.** `examples/book/` holds one script per chapter (2 to 12)
  that goes through an algorithm or analysis step by step, with parameter studies. The
  book prints their code and output as the closing section of each chapter
  (`book/build_worked.py`), and the documentation shows them as the second part of the
  gallery.
- **Cross-links.** Every API page names the chapter that explains the class or function
  and shows the examples that use it; gallery pages link to their chapter; in the web
  edition of the book the names of the package link to the API reference
  (`book/build_crossref.py`). The book has a parameter reference (Appendix D) generated
  from the documentation strings.
- More names at the top level: `continuity_gaps`, `lipschitz_constant`, `region_ids`,
  `region_table`, `describe_additive`, `hinge_similarity`, `local_sensitivity`,
  `optimize_output`, `to_milp`, `to_onnx`.

### Fixed

- `MaxAffineRegressor` and the generalised hinge models: a plane that no sample selects
  is restarted next to the busiest plane instead of staying at zero, which had spoiled
  fits with many pieces.

### Added (models and tools)

- **More ways to find a hinge.** `fit_hinge_classical` (the hinge-finding algorithm of
  Breiman and its damped Newton form), `fit_hinges_global` (mixed-integer programming,
  for a certified optimum on small data), and `method=` in the tree.
- **More models.** `MaxAffineRegressor` (convex or concave), `DCHingeRegressor`
  (difference of convex), `GeneralizedHingeRegressor`, `AdaptiveHingeRegressor`
  (adaptive hinging hyperplanes with input selection and an ANOVA decomposition),
  `HingeBoostingRegressor`, `AdditiveHingeClassifier`, `HingeTreeClassifier`.
  `HingeTreeRegressor` is a second name of `HingingHyperplaneTree`.
- **Exact analysis** (`hingekit.analysis`): the linear regions of a model as polyhedra,
  extrema on a box, monotonicity checks, jumps of a tree, the steepest slope.
- **Reading and simplifying** (`hingekit.interpret`): ranking of hinges by orthogonal
  least squares, pruning, similarity and merging of hinges, importance of the inputs.
- **Hinge models as fuzzy rule bases** (`FuzzyHingeModel`): univariate fuzzy sets of
  an oblique hinge through the interactive-or operator, a tree with soft splits that
  no longer jumps, a map of the gates.
- **Dynamic models**: `NARXModel`, `arx_properties`, `select_orders`, the static curve
  and the local ARX model at an operating point; the pH process of the thesis
  (`processes.PHProcess`).
- **Models in use** (`hingekit.mlops`): JSON files, ONNX export, mixed-integer
  formulations and `optimize_output`, `DriftMonitor`, `RecursiveUpdater`, `model_card`.

- **Model size.** `pruning_path` and `prune_tree` (cost-complexity pruning of hinge
  trees, chosen by a penalty, a number of leaves or validation data),
  `information_criteria` (AIC, BIC, GCV) and `select_size` (cross-validation with the
  one-standard-error rule).
- **More models.** `EHHRegressor` (efficient hinging hyperplanes network with a
  two-stage structure search), `PARCRegressor` (piecewise affine regression with a
  piecewise-linear partition), `MultiOutputHingeRegressor` (several outputs that share
  their hinges), and `pruning="lasso"` in `AdaptiveHingeRegressor`.
- **Structured dynamics.** `HammersteinModel`, `WienerModel`, and `fit_simulation`,
  which re-estimates the planes of a NARX hinge model on the free-run error.
- **Uncertainty.** `ConformalIntervals` (split conformal prediction, calibrated by
  linear region), `local_confidence_band`, and `PerformanceMonitor` (error by region and
  a Page-Hinkley test on the error stream).
- **Exports for every model.** ONNX export of the adaptive model, the EHH network, PARC,
  the shared-hinge model and boosted trees; `local_models` and a JSON format for
  `HingeTreeClassifier`, so that the monitors and the model card work with it.
- Plots `plot_pruning_path`, `plot_intervals`, `plot_static_curve`; examples 11 to 14;
  a real data set and the new models in the benchmark.
- The book in its second, extended edition: algorithm boxes for every method, a chapter
  on trees, chapters on structure-finding models, the fuzzy view, and uncertainty, and
  an appendix that lists every public function.

### Removed

- The rule bases from sigmoid networks and from support vector regression
  (`NeuralRuleBase`, `InterpretableSVR` and their helpers).  They are not hinge models;
  their techniques, ranking by orthogonal least squares, similarity measures, merging
  and the interactive-or, live on in `hingekit.interpret` and `FuzzyHingeModel`,
  applied to hinges.

## 0.5.1 - 2026-12-05

Corrections after a review of the user guide. The examples and the depth benchmark print
the same numbers as with 0.5.0.

### Fixed

- **A tree could stop with "array must not contain infs or NaNs".** Where the two planes
  of a hinge come out the same, both cluster centres coincide and the crossing
  constraint is a row and its opposite. The minimiser of the programme then broke one of
  the two rows by a rounding error, and the solver measured the programme in units of
  that violation, which left the least-distance problem without a usable solution. A
  minimiser that meets the constraints to the accuracy the solver promises is now moved
  onto the rows it breaks and kept. One of the random problems of
  `tests/test_properties.py` failed this way on Linux x86-64.
- **The API reference printed formulas and return values as markup.**
  `scripts/generate_api.py` read only the first line of a formula written over several
  lines, took a return value without a name for a list of names, and let an asterisk
  inside a type end the emphasis. 18 places of `docs/api.md` are affected; the user guide
  showed LaTeX source on four pages.
- **The predictive-control page gave the wrong reason for the overshoot of the controller
  with the linear model.** The process gain at the two outer setpoints of the example is
  not small. A single line through the static curve is wrong there, so that controller
  arrives with the input too far out. The page and the docstring of
  `examples/05_predictive_control.py` say so now; the numbers of the example are
  unchanged.

## 0.5.0 - 2026-11-30

This release answers an independent review of 0.4.1 (`QA_REPORT.md`); the numbers in
brackets are the items of that report. Models fitted with 0.5.0 can differ from those of
0.4.1: see *Changed*.

### Fixed

- **Constraints that cannot be satisfied gave a model that broke them, without a word**
  (H1). `fit_hinge` and `HingingHyperplaneTree` now raise a `ValueError` when no pair of
  planes fulfils `constraints` and `equality_constraints` together.
- **Quadratic programmes with more than eight inequality rows were handed to a general
  optimiser whose result was not checked** (M1). Tree constraints were violated by up to
  0.0002, and the predictive controller exceeded `max_move` from a control horizon of
  three on. All programmes are now solved exactly, by least-distance programming on
  non-negative least squares, for any number of rows. The routine of SciPy that this
  rests on is not trusted either: its answer is tested against the optimality
  conditions and computed again by a routine of the package where it fails them, as it
  does for some problems with SciPy 1.15, the newest SciPy for Python 3.10.
- **A hinge could lay one of its planes through one or two samples** (H2). In the
  review's example a tree reached 119.7 on a target between -0.3 and 1.3. A hinge is
  now accepted only if each plane is the active one for enough samples (`min_side` of
  `fit_hinge`, by default `2 * (n_features + 1)`; the tree uses
  `max(n_features + 2, min_samples_leaf // 2)`); a node where no start gives such a
  hinge gets one plane. Of 960 trees on the review's data 52 had such a spike before
  and none has one now.
- **`reduced_set` returned the same vector several times** (H3): centres 0.0002 apart,
  a kernel matrix with a condition number near 1e12 and consequents of +-40000. New
  vectors keep a distance of `min_separation` kernel widths (0.5 by default) from each
  other and stay inside the box of the support vectors. Where there is no room, fewer
  rules are returned.
- **`local_linear_model` took `coef_` of any estimator for its gradient** (M2). For a
  model with a link function (Poisson, Gamma, Tweedie regression) that is wrong, and the
  predictive controller used the wrong model silently. `coef_` and `intercept_` are used
  only where they reproduce `predict`; otherwise the model is linearised by differences.
- `interactive_or_reduce` promised accuracy for memberships near 1, where the logit is
  lost to rounding (M3). The docstring states the limit; small memberships are no longer
  clipped at machine epsilon.
- `PredictiveController`: an input that starts outside `u_bounds` returns to them by
  `max_move` per step; the final clip no longer overrides the move limit (L1).
- `InterpretableSVR`: `ranking_` of an earlier fit no longer survives a refit without
  rule selection (L2).
- Clear errors in place of late or obscure ones (L3 to L8): NaN or infinite values in
  `fit_hinge`; parameters that have to be whole numbers (`max_depth=1.5` was accepted);
  NaN in `coefficient_bounds` and `gain_bounds`; `n_grid` of `similarity`;
  `init_scale <= 0`; an empty `keep` in `prune`; an empty setpoint in `control`;
  `free_run` with fewer steps than starting values; data generators asked for no
  samples.
- `NeuralRuleBase.similarity` compared two membership functions that are zero over the
  whole range by the ratio of two negligible areas. A set below `empty` (0.001) is now
  the empty set (M5).

### Changed

- **The planes of a hinge are numbered by a rule.** Without constraints, and with
  constraints that are the same for both planes, the first plane is the one that is
  active at the first sample. Before, the last digit of a sum of squares decided the
  numbering. In a tree the numbering decides which child is fitted first and which
  random starts it gets, so the same seed gave different trees on different processors.
  With the rule, examples 01 to 05 print the same on Linux x86-64 and Linux arm64,
  digit for digit. Constraints that tell the planes apart keep the numbering they ask
  for.
- **Trees are not the trees of 0.4.1.** The rule above and the rule that keeps planes
  off single samples both change fits. On the benchmark the tree of depth 3 goes from a
  test RMSE of 2.207 to 2.169 on Abalone and from 0.155 to 0.151 on the sinc surface;
  the trees of depth 5 and 6 on Friedman's function go from 1.260 and 1.303 to 1.217
  and 1.278. The text description of a tree can list the two children of a node in the
  other order. Numbers computed with earlier versions, in the documentation or
  elsewhere, are not all reproduced by this one.
- **`InterpretableSVR`** has a parameter `tol` with a default of 1e-5, against the 0.001
  of scikit-learn. At 0.001 the solver stops before the set of support vectors has
  settled, and the number of rules depended on the computer (20 on one, 19 on another
  for the same data).
- **`train_sigmoid_network`**: `max_nfev` defaults to SciPy's limit of 100 evaluations
  per parameter, in place of 500 in total. The network of example 06 was stopped while
  its error was still falling (training RMSE 0.0124; now 0.0091).
- **Examples.** 02 and 06 print whether two forms of a model agree, not the size of a
  rounding error. 03 reports how often a monotone tree steps down at a split and no
  longer suggests that gain bounds improve the simulation. 06 prints what each error
  reduction ratio stands for in degrees and which rules the map puts on one spot. 07
  leaves set merging out where it has nothing to do and uses settings in which every
  step removes something. The figure of the units in 02 has all three kinks inside the
  data (L10); the legend of 05 names the controller it shows (L9).
- **Documentation.** Every number quoted from an example or a benchmark was compared
  with what the code prints, and the text was corrected where it differed (H4). The
  pages on constraints, neural networks and support vector regression say what the
  methods cannot do: a monotone constraint binds the local models and not the steps
  between them; the weights of a sigmoid network are not unique; a rule map in two
  dimensions can put unlike rules on one spot.

### Added

- **`scripts/check_docs.py` compares the documentation with the code** (H4). The output
  of every example is recorded in `examples/output` with the platform it was recorded
  on. A block or a paragraph of the documentation is marked with the name of the output
  it quotes, and every number in it has to occur there to the digits quoted. The script
  also runs every example and compares it with the record: a difference is an error on
  the platform of the record and is listed on any other. `--update` records anew.
- *Reproducibility* on the benchmarks page: which results were the same on two
  computers and which were not.
- `tests/test_properties.py`: on 60 random problems every plane of every node satisfies
  its constraints, contradictory constraints are refused, and trees and additive models
  equal their local models. On 0.4.1 the first property fails for 11 of the 60.
  `tests/test_qp.py`, `tests/test_docs.py`, and a regression test for each of the items
  H1 to H4 and M1 to M5 of the review and for most of the low ones.
- `mkdocs.yml`, which the README and the source distribution referred to (M4).
- `benchmarks/depth.py` writes the table of tree depths, which had no script, and
  `benchmarks/starts.py` writes its table and its conclusions to a file.
- `SigmoidNetworkRegressor.converged_`; `return_share` in `classical_mds` and
  `neuron_map`, and `share` in `plot_neuron_map`, which writes under the map how much of
  the similarity structure two axes keep; `return_converged` in
  `train_sigmoid_network`.

## 0.4.1 - 2026-11-29

### Fixed

- A constraint that is not the same for both planes of a hinge, that is a row on one
  plane or a row that orders the two planes, no longer depends on the start of the
  clustering. The fit tries both ways of numbering the planes and keeps the better
  hinge. On V-shaped data 43 of 50 starts found the hinge with a row on one plane and
  47 of 50 with an ordering row; now all do. Such fits take about twice as long. Fits
  without constraints or with constraints from the builders are unchanged, digit for
  digit.
- A node with too few samples for two planes, fewer than `2 * (n_features + 1) + 2`,
  was fitted with one least-squares plane that ignored the constraints. This could
  happen only with `min_samples_leaf` set below its default. Such a node is now fitted
  under the constraints, so every local model of a tree satisfies them whatever the
  settings.

## 0.4.0 - 2026-11-29

### Added

- `plotting.plot_tree_1d`: a tree with one input drawn node by node, each node a small
  panel with its samples and its hinge, the children under their parent. The layout
  follows Figure 2.4 of Kenesei's thesis (2014). `examples/01_quickstart.py --plot`
  saves one as `tree_panels.png`.
- Theory after Section 2.1 of the thesis. *Concepts* has the estimation step in formulas:
  weighted least squares, the cluster centres, the crossing condition as a relative
  constraint and the quadratic programme, with the five points where the package
  differs from the printed formulas. The guide to constraints has the three kinds of
  constraints (local, global, relative), the stacked system and what each kind is in
  the package.
- `examples/03_constraints.py --plot` saves `constraints_parameter_plane.png`: the local
  models of the two trees as points in the plane of slope and intercept, after
  Figure 2.3 of the thesis.
- Authors and a contact address on the title page of the PDF guide, on the home page of
  the documentation, in the README, in the package metadata and in `CITATION.cff`.
- The thesis in the list of references.

### Changed

- The guide to constraints warns that a row written for one plane only, or a row that
  orders the two planes, depends on the start of the clustering, with the numbers of
  an experiment. Constraints from the builders are not affected. (Fixed in 0.4.1.)

## 0.3.0 - 2026-11-29

### Added

- Every example takes `--plot` and saves its figures as PNG files; before, three of the
  seven did.
- `hingekit.plotting`: `plot_regions_2d` (the regions of a model with two inputs and the
  local model of each), `plot_additive_units_1d` (an additive model with one input and
  its units), `plot_simulation` and `plot_closed_loop` (time series of free runs and
  control loops), `style` (the chart settings of the documentation) and the palette
  `COLORS`.
- Figures in the documentation: fourteen, in `docs/img`, produced from the examples by
  `python scripts/make_figures.py`. They are in the web site and in the PDF guide.
- `examples/01_quickstart.py` prints the number of local models next to the number of
  leaves.

### Changed

- The existing plotting helpers use the palette: a rule has the same colour in
  `plot_memberships`, `plot_error_reduction` and `plot_neuron_map`. `plot_memberships`
  has a legend; `plot_neuron_map` separates neurons that fall on the same spot.
- The guide and the docstring of `NeuralRuleBase.neuron_map` say that the map is a
  projection and can draw neurons together that are not alike. In the example of the
  guide, rules 1 and 6 are neighbours on the map and have a similarity of 0.00.

## 0.2.0 - 2026-11-28

### Added

- `NeuralRuleBase`, `SigmoidNetwork`, `SigmoidNetworkRegressor`, `train_sigmoid_network`
  and `classical_mds`: a sigmoid neural network read as a fuzzy rule base with the
  interactive-or operator; ranking and pruning of its neurons by orthogonal least
  squares; similarity of rules and a two-dimensional map of the neurons.
- `InterpretableSVR`, `GaussianRuleBase`, `reduced_set`, `merge_fuzzy_sets`,
  `refit_consequents`, `select_rules` and `gaussian_kernel`: support vector regression
  as a fuzzy rule base and its reduction in three steps.
- `hingekit.ols` (error reduction ratios, forward selection) and `hingekit.fuzzy`
  (membership functions, interactive-or, similarity measures).
- Plotting helpers `plot_memberships`, `plot_error_reduction` and `plot_neuron_map`.
- Two examples and two guide pages for the new methods.

### Documentation

- The background page names the earlier work it had left out: hinging hyperplane trees
  (Ernst; Töpfer), local model trees with oblique sigmoid splits (Nelles), generalised,
  adaptive and smooth hinging hyperplanes, identification by mixed-integer programming,
  constrained fuzzy models and gain-constrained neural networks, and predictive control
  on hinging hyperplane models. Two entries were added to the table of related software.

## 0.1.0 - 2026-11-28

First release.

### Added

- `HingingHyperplaneTree`: regression tree with hinge-shaped, oblique splits, identified
  node by node with constrained fuzzy c-regression and least-squares steps on the crisp
  partition. Balanced and greedy growth, text description, node statistics, local linear
  models.
- `fit_hinge`, `HingeFunction`, `HingeFit`: a single hinge and its identification, with
  weighted least squares, blended and total least squares estimation.
- `AdditiveHingeRegressor`: sum of hinges, equivalent to a one-hidden-layer ReLU network
  with a linear skip connection, fitted by nonlinear least squares from random starts
  or from the hinges of a tree (`init="tree"`).
- `hingekit.constraints`: `monotone`, `coefficient_bounds`, `gain_bounds`,
  `shared_coefficients` and `combine`, which build linear inequality and equality
  constraints for the local models of a tree.
- `narx_regressors` and `free_run` for dynamic models.
- `PredictiveController`, `run_closed_loop`, `local_linear_model` and
  `arx_step_response`: model predictive control on local linear models with internal
  model control feedback.
- `hingekit.processes.WaterHeater` and the data generators in `hingekit.datasets`.
- Five examples, a benchmark script, the user guide and an API reference generated
  from the docstrings.
