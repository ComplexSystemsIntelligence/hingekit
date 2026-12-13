"""
A process whose gain changes by orders of magnitude: the pH of a stirred tank
=============================================================================

.. admonition:: In the book

   `Chapter 10 of the book <../book/10-dynamic-systems-local-linear-models.html>`__, *Dynamic systems, local linear models and predictive control*, explains the method. Its worked example, :ref:`sphx_glr_auto_examples_book_ch10_dynamics_control.py`, goes through the functions and their parameters step by step.
"""

import numpy as np
from sklearn.linear_model import LinearRegression

from hingekit import (
    AdaptiveHingeRegressor,
    AdditiveHingeRegressor,
    HingingHyperplaneTree,
    NARXModel,
    constraints,
)
from hingekit.datasets import make_ph_process
from hingekit.processes import PHProcess

train, test = make_ph_process(2000, random_state=0), make_ph_process(1500, random_state=1)
process = PHProcess()
flows = np.array([507.0, 512.0, 516.0, 518.0, 521.0, 524.0])

print("pH process: first-order NARX models y(k) = f(y(k-1), u(k-1)), RMSE in pH")
print("  model                             one step   free run")
# What is known: more NaOH cannot lower the pH, and the tank is a stable first-order lag.
known = constraints.combine(
    constraints.monotone(2, 1), constraints.coefficient_bounds(2, 0, lower=0.0, upper=0.97)
)
models = {
    "linear model": LinearRegression(),
    "hinge tree, depth 2": HingingHyperplaneTree(2, random_state=0),
    "hinge tree with prior knowledge": HingingHyperplaneTree(2, constraints=known, random_state=0),
    "sum of 6 hinges": AdditiveHingeRegressor(6, n_restarts=3, init="tree", random_state=0),
    "adaptive hinge model": AdaptiveHingeRegressor(max_terms=15),
}
fitted = {}
for name, estimator in models.items():
    model = NARXModel(estimator, n_y=1, n_u=1, delay=1, sample_time=train.sample_time)
    model.fit(train.y, train.u)
    one_step = np.sqrt(np.mean((test.y[1:] - model.predict(test.y, test.u)) ** 2))
    print(
        f"  {name:32s}  {one_step:.4f}     {model.free_run_rmse(test.y, test.u, clip=(2, 13)):.3f}"
    )
    fitted[name] = model

print("\nSteady-state pH at six flow rates of NaOH (l/min)")
print("  flow      process   " + "   ".join(f"{name[:14]:14s}" for name in list(fitted)[1:]))
curves = {
    name: m.static_curve(flows, y_start=float(process.static_output(flows[0])))
    for name, m in list(fitted.items())[1:]
}
for i, flow in enumerate(flows):
    row = "   ".join(f"{curves[name]['y'][i]:14.2f}" for name in curves)
    print(f"  {flow:5.0f}    {float(process.static_output(flow)):6.2f}    {row}")

print("\nLocal linear models at three operating points: without and with prior knowledge")
print("  pH      flow    gain of the process   sum of 6 hinges        constrained tree")
print("                  (pH per l/min)        gain      stable       gain      stable")
for flow in (508.0, 517.0, 523.0):
    ph = float(process.static_output(flow))
    true_gain = float(process.static_output(flow + 0.05) - process.static_output(flow - 0.05)) / 0.1
    free = fitted["sum of 6 hinges"].local_arx([ph], [flow])
    bound = fitted["hinge tree with prior knowledge"].local_arx([ph], [flow])
    print(
        f"  {ph:5.2f}   {flow:5.0f}   {true_gain:10.3f}         {free['gain']:8.3f}   {free['stable']!s:6s}   "
        f"{bound['gain']:8.3f}   {bound['stable']}"
    )
