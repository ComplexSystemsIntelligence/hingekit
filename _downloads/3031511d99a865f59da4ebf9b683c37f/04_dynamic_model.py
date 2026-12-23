"""
Identifying a nonlinear dynamic model: one-step prediction and free run
=======================================================================

The electrical water heater is a Hammerstein-type process: a static nonlinearity of
the heating signal followed by linear dynamics.  NARX models of the outlet temperature,

    y(k) = f(y(k-1), y(k-2), u(k-3), u(k-4)),

are identified from a simulated record and judged by the free run, in which the model
is fed its own past outputs.

Run:  python examples/04_dynamic_model.py [--plot]

.. admonition:: In the book

   `Chapter 10 of the book <../book/10-dynamic-systems-local-linear-models.html>`__, *Dynamic systems, local linear models and predictive control*, explains the method. Its worked example, :ref:`sphx_glr_auto_examples_book_ch10_dynamics_control.py`, goes through the functions and their parameters step by step.
"""

from __future__ import annotations

import sys

import numpy as np
from sklearn.linear_model import LinearRegression

from hingekit import (
    AdditiveHingeRegressor,
    HingingHyperplaneTree,
    constraints,
    free_run,
    narx_regressors,
    rmse,
)
from hingekit.datasets import make_water_heater
from hingekit.processes import WaterHeater

N_Y, N_U, DELAY = 2, 2, 3
train = make_water_heater(1000, random_state=0)
test = make_water_heater(1000, random_state=1)
X_train, y_train = narx_regressors(train.y, train.u, n_y=N_Y, n_u=N_U, delay=DELAY)
X_test, y_test = narx_regressors(test.y, test.u, n_y=N_Y, n_u=N_U, delay=DELAY)
lag = len(test.y) - len(y_test)

models = {
    "Linear model": LinearRegression(),
    "Hinge tree, 4 local models": HingingHyperplaneTree(max_depth=1, random_state=0),
    "Hinge tree, shared dynamics": HingingHyperplaneTree(
        max_depth=1,
        equality_constraints=constraints.shared_coefficients(N_Y + N_U, range(N_Y)),
        random_state=0,
    ),
    "Additive hinge model, 3 hinges": AdditiveHingeRegressor(3, random_state=0),
}

print("RMSE in degrees Celsius")
print(f"{'Model':32s} {'train':>8s} {'test':>8s} {'free run':>9s}")
runs = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    simulated = free_run(
        model.predict, test.y[:lag], test.u, n_y=N_Y, n_u=N_U, delay=DELAY, clip=(0.0, 60.0)
    )
    runs[name] = simulated
    print(
        f"{name:32s} {rmse(y_train, model.predict(X_train)):8.4f}"
        f" {rmse(y_test, model.predict(X_test)):8.4f} {rmse(test.y[lag:], simulated[lag:]):9.3f}"
    )

print("\nThe hinge tree with shared dynamics, as text:")
print(models["Hinge tree, shared dynamics"].describe(["y(k-1)", "y(k-2)", "u(k-3)", "u(k-4)"]))

# The steady-state gain that each model shows a controller along the operating range.
heater = WaterHeater()
u = np.linspace(0.0, 1.0, 401)
y_steady = np.array([float(heater.static_output(value)) for value in u])
steady = np.c_[y_steady, y_steady, u, u]
process_gain = np.gradient(y_steady, u)
shown = ["Linear model", "Hinge tree, 4 local models", "Additive hinge model, 3 hinges"]
gains = {}
print("\nSteady-state gains along the operating range, degrees per unit of heating signal")
print(f"  {'process':32s} from {process_gain.min():.1f} to {process_gain.max():.1f}")
for name in shown:
    model = models[name]
    if isinstance(model, LinearRegression):
        coef = np.tile(model.coef_, (len(u), 1))
    else:
        coef = model.local_models(steady)[0]
    gains[name] = coef[:, N_Y:].sum(axis=1) / (1.0 - coef[:, :N_Y].sum(axis=1))
    levels = list(dict.fromkeys(np.round(gains[name], 1)))  # in the order met along the range
    print(f"  {name:32s} {', '.join(f'{level:.1f}' for level in levels)}")

if "--plot" in sys.argv:
    import matplotlib.pyplot as plt

    from hingekit import plotting

    blue, orange, aqua = plotting.COLORS[:3]
    colors = [orange, blue, aqua]  # the tree is blue in every figure of the examples
    with plotting.style():
        fig = plotting.plot_simulation(
            test.y,
            {
                f"{name} (free-run RMSE {rmse(test.y[lag:], runs[name][lag:]):.2f})": runs[name]
                for name in shown
            },
            test.u,
            window=slice(100, 520),
            colors=colors,
            y_label="outlet temperature, degrees C",
            u_label="heating signal",
        )
        fig.savefig("dynamic_free_run.png", dpi=150)

        fig, ax = plt.subplots(figsize=(7.6, 4.1), layout="constrained")
        ax.plot(u, process_gain, color="black", linewidth=1.3, label="process")
        for color, name in zip(colors, shown, strict=True):
            ax.plot(u, gains[name], color=color, linewidth=1.8, label=name)
        ax.axhline(0.0, color="#bdbdbd", linewidth=0.8)
        ax.set_xlabel("heating signal at steady state")
        ax.set_ylabel("steady-state gain, degrees C per unit of heating signal")
        ax.grid(axis="y")
        ax.legend(loc="lower center")
        fig.savefig("dynamic_gains.png", dpi=150)
    print("\nSaved dynamic_free_run.png and dynamic_gains.png")
