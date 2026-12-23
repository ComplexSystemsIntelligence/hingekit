> Hinging hyperplane models from identification to use: trees, sums and generalised hinges, classification, constraints, exact analysis, fuzzy reading, dynamic models, predictive control and deployment tools.

Source: https://complexsystemsintelligence.github.io/hingekit/

# hingekit: hinging hyperplanes in Python

![hingekit](https://complexsystemsintelligence.github.io/hingekit/_images/banner.png)

**hingekit** builds, reads and deploys models made of linear pieces. A hinge is the maximum of two hyperplanes (Breiman, 1993); it is also the rectified linear unit of today’s neural networks. The package identifies hinges by fuzzy clustering under constraints (Kenesei and Abonyi, 2013), by the classical hinge-finding algorithm and its Newton form, and to the proven optimum by mixed-integer programming; combines them into trees, sums, convex, difference-of-convex, adaptive and boosted models and classifiers; and then uses what a piecewise-linear model offers: exact analysis of its regions, a reading as a fuzzy rule base, local linear models of dynamic systems for predictive control, and export to ONNX and to mixed-integer constraints. Every estimator follows the scikit-learn conventions.

```python
import hingekit as hk

tree = hk.HingingHyperplaneTree(max_depth=2, random_state=0).fit(X, y)
print(tree.describe(feature_names))          # the model as text
coef, intercept = tree.local_models(X_new)   # the linear model in force at each row
hk.extrema(tree, bounds)                     # exact minimum and maximum on a box

```

Identification

Fuzzy clustering with a crossing constraint, hinge finding, damped Newton, and a global mixed-integer fit.

[Hinges and hinge trees](https://complexsystemsintelligence.github.io/hingekit/api/hinge.html)

Model family

Trees, sums of hinges, max-affine and difference-of-convex models, adaptive hinges, boosting, classifiers.

[Generalised hinges](https://complexsystemsintelligence.github.io/hingekit/api/general.html)

Prior knowledge

Monotonicity, bounds on coefficients and gains, shared dynamics: exact linear constraints on every local model.

[Constraints](https://complexsystemsintelligence.github.io/hingekit/api/constraints.html)

Reading the model

Regions, exact extrema, verified monotonicity; ranking, pruning and merging of hinges; fuzzy rules and the soft tree.

[Analysis of regions](https://complexsystemsintelligence.github.io/hingekit/api/analysis.html)

Dynamics and control

NARX models, free-run simulation, local gains, poles and time constants, model predictive control.

[Dynamic models](https://complexsystemsintelligence.github.io/hingekit/api/dynamics.html)

Deployment

JSON and ONNX, mixed-integer export for optimisation, drift monitoring, recursive updating, model cards.

[Deployment](https://complexsystemsintelligence.github.io/hingekit/api/mlops.html)
