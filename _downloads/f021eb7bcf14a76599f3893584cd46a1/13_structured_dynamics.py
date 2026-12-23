"""
Dynamic models with a structure: Hammerstein, Wiener, and fitting to the free run
=================================================================================

Run:  python examples/13_structured_dynamics.py [--plot]

.. admonition:: In the book

   `Chapter 10 of the book <../book/10-dynamic-systems-local-linear-models.html>`__, *Dynamic systems, local linear models and predictive control*, explains the method. Its worked example, :ref:`sphx_glr_auto_examples_book_ch10_dynamics_control.py`, goes through the functions and their parameters step by step.
"""

from __future__ import annotations

import sys

import numpy as np
from sklearn.linear_model import LinearRegression

import hingekit as hk
from hingekit.datasets import make_hammerstein, make_water_heater

# 1. Hammerstein: y(k+1) = 0.9 y(k) + 0.1 u(k)^2.
train, test = make_hammerstein(800, random_state=0), make_hammerstein(800, random_state=1)
ham = hk.HammersteinModel(n_knots=4).fit(train.y, train.u)
linear = hk.NARXModel(LinearRegression()).fit(train.y, train.u)
narx = hk.NARXModel(hk.AdditiveHingeRegressor(4, random_state=0)).fit(train.y, train.u)
print("Hammerstein system, free-run RMSE on test data:")
print(f"  linear ARX           {linear.free_run_rmse(test.y, test.u):.3f}")
print(f"  NARX, sum of 4 hinges {narx.free_run_rmse(test.y, test.u):.3f}")
print(f"  Hammerstein model    {ham.free_run_rmse(test.y, test.u):.3f}")
print(f"  pole of the linear part: {ham.a_[0]:.3f} (true 0.9); knots: {np.round(ham.knots_, 2)}")
grid = np.linspace(-2, 2, 5)
print(f"  steady state at u = {grid}: {np.round(ham.static_curve(grid), 2)} (true {grid**2})")


# 2. Wiener: a first-order lag followed by a saturation.
def wiener_record(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    u = np.repeat(rng.uniform(-2, 2, 160), 5)
    x = np.zeros(800)
    for k in range(799):
        x[k + 1] = 0.8 * x[k] + 0.2 * u[k]
    return u, np.tanh(1.5 * x) + 0.01 * rng.normal(size=800)


(u, y), (u_test, y_test) = wiener_record(0), wiener_record(1)
wiener = hk.WienerModel(n_knots=4).fit(y, u)
linear = hk.NARXModel(LinearRegression()).fit(y, u)
print("\nWiener system, free-run RMSE on test data:")
print(f"  linear ARX    {linear.free_run_rmse(y_test, u_test):.3f}")
print(f"  Wiener model  {wiener.free_run_rmse(y_test, u_test):.3f}")
print(f"  pole of the linear part: {wiener.a_[0]:.3f} (true 0.8)")

# 3. A NARX hinge model re-estimated on the free-run error.
heat, heat_test = make_water_heater(1000, random_state=0), make_water_heater(1000, random_state=1)
print("\nWater heater, free-run RMSE on test data before and after fitting to the free run:")
for name, estimator in (
    ("hinge tree, one hinge", hk.HingingHyperplaneTree(1, random_state=0)),
    ("sum of 2 hinges", hk.AdditiveHingeRegressor(2, random_state=0)),
):
    model = hk.NARXModel(estimator, n_y=2, n_u=2, delay=3).fit(heat.y, heat.u)
    before = model.free_run_rmse(heat_test.y, heat_test.u, clip=(0, 60))
    hk.fit_simulation(model, heat.y, heat.u)
    after = model.free_run_rmse(heat_test.y, heat_test.u, clip=(0, 60))
    print(f"  {name:22s} {before:.3f} -> {after:.3f}")

if "--plot" in sys.argv:
    from hingekit import plotting

    fine = np.linspace(-2, 2, 200)
    with plotting.style():
        ax = plotting.plot_static_curve(
            fine, {"process": fine**2, "Hammerstein model": ham.static_curve(fine)}
        )
        ax.figure.savefig("hammerstein_curve.png", dpi=150)
