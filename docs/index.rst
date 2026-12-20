hingekit: hinging hyperplanes in Python
=======================================

.. image:: _static/banner.png
   :alt: hingekit
   :class: fc-banner

**hingekit** builds, reads and deploys models made of linear pieces. A hinge is
the maximum of two hyperplanes (Breiman, 1993); it is also the rectified linear
unit of today's neural networks. The package identifies hinges by fuzzy
clustering under constraints (Kenesei and Abonyi, 2013), by the classical
hinge-finding algorithm and its Newton form, and to the proven optimum by
mixed-integer programming; combines them into trees, sums, convex,
difference-of-convex, adaptive and boosted models and classifiers; and then
uses what a piecewise-linear model offers: exact analysis of its regions, a
reading as a fuzzy rule base, local linear models of dynamic systems for
predictive control, and export to ONNX and to mixed-integer constraints. Every
estimator follows the scikit-learn conventions.

.. code-block:: python

   import hingekit as hk

   tree = hk.HingingHyperplaneTree(max_depth=2, random_state=0).fit(X, y)
   print(tree.describe(feature_names))          # the model as text
   coef, intercept = tree.local_models(X_new)   # the linear model in force at each row
   hk.extrema(tree, bounds)                     # exact minimum and maximum on a box

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: Identification
      :link: api/hinge
      :link-type: doc

      Fuzzy clustering with a crossing constraint, hinge finding, damped
      Newton, and a global mixed-integer fit.

   .. grid-item-card:: Model family
      :link: api/general
      :link-type: doc

      Trees, sums of hinges, max-affine and difference-of-convex models,
      adaptive hinges, boosting, classifiers.

   .. grid-item-card:: Prior knowledge
      :link: api/constraints
      :link-type: doc

      Monotonicity, bounds on coefficients and gains, shared dynamics: exact
      linear constraints on every local model.

   .. grid-item-card:: Reading the model
      :link: api/analysis
      :link-type: doc

      Regions, exact extrema, verified monotonicity; ranking, pruning and
      merging of hinges; fuzzy rules and the soft tree.

   .. grid-item-card:: Dynamics and control
      :link: api/dynamics
      :link-type: doc

      NARX models, free-run simulation, local gains, poles and time constants,
      model predictive control.

   .. grid-item-card:: Deployment
      :link: api/mlops
      :link-type: doc

      JSON and ONNX, mixed-integer export for optimisation, drift monitoring,
      recursive updating, model cards.

.. toctree::
   :hidden:
   :maxdepth: 2

   installation
   auto_examples/index
   api/index
   book
   choosing
   citing
   changelog
