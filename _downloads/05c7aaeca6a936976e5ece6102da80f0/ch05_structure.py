r"""
Selecting inputs and interactions on Friedman's function
========================================================

Friedman's function has ten inputs, of which five matter:
:math:`y = 10\sin(\pi x_1 x_2) + 20(x_3 - 0.5)^2 + 10x_4 + 5x_5`. The example
applies the structure-finding models of `Chapter 5 of the book <../../book/05-models-that-find-their-own.html>`__ to it and reads the structure
they find. PARC and boosting follow on a second data set.

.. admonition:: In the book

   This page is the worked example of `Chapter 5 of the book <../../book/05-models-that-find-their-own.html>`__, *Models that find their own structure*, which gives the theory, the algorithms and the parameters behind it. The same code and output close the chapter in the `web edition <../../book/05-models-that-find-their-own.html#worked-example>`__ and in the `PDF <../../hingekit-book.pdf>`__. Every function used below links to its page in the API reference.
"""

# %%
# The adaptive model and its decomposition
# ----------------------------------------
# ``AdaptiveHingeRegressor`` is fitted to 1500 samples with noise of unit
# standard deviation. Its attributes list the inputs it uses and their
# importances. ``anova_table`` groups the terms by the inputs they involve and
# reports how much each group contributes to the spread of the prediction. The
# model uses the five relevant inputs and none of the five noise inputs, and
# its only interaction is the one between the first two inputs, which the
# function couples through a product.
import time

import numpy as np
from sklearn.datasets import make_friedman1

import hingekit as hk

X, y = make_friedman1(1500, noise=1.0, random_state=0)
X_test, y_test = make_friedman1(3000, noise=0.0, random_state=1)
names = [f"x{j + 1}" for j in range(10)]

ahh = hk.AdaptiveHingeRegressor(max_terms=31).fit(X, y)
print(
    "terms:",
    len(ahh.basis_),
    "  inputs used:",
    [names[j] for j in ahh.selected_features_],
)
print(
    "test RMSE against the noise-free function:",
    round(hk.rmse(y_test, ahh.predict(X_test)), 3),
)
print("\ninputs      terms  standard deviation of the component")
for row in ahh.anova_table(X):
    group = " * ".join(names[j] for j in row["features"])
    print(f"{group:10s}  {row['n_terms']:5d}  {row['std']:.2f}")
print("\nfirst lines of the formula:")
print("\n".join(ahh.describe(names).splitlines()[:5]))

# %%
# The components of the model can be drawn one by one. ``component(X, (j,))``
# evaluates the sum of the terms that involve input ``j`` alone; plotted against
# that input it is the model's estimate of the one-input effect.
#
# The one-input components of the adaptive model for the third, fourth
# and fifth input (lines) and the true effects (dashed), both centred.
import matplotlib.pyplot as plt

from hingekit import plotting

true_effect = {
    2: lambda v: 20 * (v - 0.5) ** 2,
    3: lambda v: 10 * v,
    4: lambda v: 5 * v,
}
grid = np.linspace(0, 1, 200)
with plotting.style():
    fig, axes = plt.subplots(
        1, 3, figsize=(7.2, 2.4), layout="constrained"
    )
    for ax, j in zip(axes, (2, 3, 4), strict=True):
        probe = np.full((200, 10), 0.5)
        probe[:, j] = grid
        part = ahh.component(probe, (j,))
        ax.plot(
            grid,
            part - part.mean(),
            color=plotting.COLORS[0],
            label="model",
        )
        ax.plot(
            grid,
            true_effect[j](grid) - true_effect[j](grid).mean(),
            color=plotting.INK,
            linewidth=0.9,
            linestyle=(0, (4, 2)),
            label="true",
        )
        ax.set_xlabel(names[j])
    axes[0].legend(fontsize=7)

# %%
# The parameters of the adaptive model
# ------------------------------------
# Four parameters shape the model. ``max_terms`` limits the forward pass and
# has the largest effect: with 11 terms the pass stops before all effects are
# in, the default of 21 is still short for this function, and 41 terms reach
# the accuracy the data allow. ``max_degree=1`` forbids interactions: the model
# is then purely additive and cannot represent the product of the first two
# inputs. ``penalty`` is the charge per knot in the GCV score; between two and
# four it changes the result very little here. ``pruning="lasso"`` replaces
# the stepwise deletion by one Lasso path and is faster at the same accuracy.
print("setting                        terms  test RMSE  time, s")
for label, params in (
    ("default (21 terms, degree 2)", {}),
    ("max_degree=1", {"max_degree": 1}),
    ("max_terms=11", {"max_terms": 11}),
    ("max_terms=41", {"max_terms": 41}),
    ("max_terms=41, penalty=2", {"max_terms": 41, "penalty": 2.0}),
    ("max_terms=41, penalty=4", {"max_terms": 41, "penalty": 4.0}),
    (
        "max_terms=41, pruning=lasso",
        {"max_terms": 41, "pruning": "lasso"},
    ),
):
    start = time.perf_counter()
    model = hk.AdaptiveHingeRegressor(**params).fit(X, y)
    seconds = time.perf_counter() - start
    print(
        f"{label:29s}  {len(model.basis_):5d}  {hk.rmse(y_test, model.predict(X_test)):9.3f}"
        f"  {seconds:7.2f}"
    )

# %%
# The EHH network
# ---------------
# The network reaches a similar accuracy with a different search: candidate
# nodes are generated in bulk and a sparse regression selects among them. Its
# ``anova_table`` counts the selected nodes by the inputs they use. The number
# of knots per input sets the resolution of the one-input hinges, and the
# number of candidate intermediate nodes sets how thoroughly the interactions
# are searched. The table shows that both have a best range. With 100
# candidates the interaction of the first two inputs is covered too thinly.
# With four knots the hinges are too coarse, and with twelve knots and 800
# candidates there are so many nodes to choose from that some on the noise
# inputs are selected; in both cases the error is higher than with the
# defaults.
print("knots  candidates  nodes  inputs used     test RMSE")
for knots, candidates in ((4, 400), (8, 100), (8, 400), (12, 800)):
    ehh = hk.EHHRegressor(
        n_knots=knots, n_intermediate=candidates, random_state=0
    ).fit(X, y)
    used = ",".join(str(j + 1) for j in ehh.selected_features_)
    print(
        f"{knots:5d}  {candidates:10d}  {len(ehh.nodes_):5d}  {used:14s}  "
        f"{hk.rmse(y_test, ehh.predict(X_test)):.3f}"
    )
ehh = hk.EHHRegressor(random_state=0).fit(X, y)
print("\nnodes of the default network by inputs:")
print(
    "  ".join(
        f"{row['inputs']}: {row['n_nodes']}"
        for row in ehh.anova_table(names)
    )
)

# %%
# PARC: regions and the separation weight
# ---------------------------------------
# PARC is tried on the sine-product surface. More regions reduce the error.
# The weight ``sigma`` balances the fit against the separability of the
# clusters. With zero the samples are assigned by the fit alone; the clusters
# then overlap in the input space, the separator cannot reproduce them, and
# the error on new data is clearly higher. Between one and ten the result
# hardly changes, and the larger weight converges in fewer iterations.
from hingekit.datasets import make_sine_product

X2, y2 = make_sine_product(2000, noise=0.1, random_state=0)
X2_test, y2_test = make_sine_product(3000, random_state=1)
print("regions  sigma  regions kept  iterations  test RMSE")
for regions, sigma in (
    (4, 1.0),
    (8, 0.0),
    (8, 1.0),
    (8, 10.0),
    (12, 1.0),
):
    parc = hk.PARCRegressor(regions, sigma=sigma, random_state=0).fit(
        X2, y2
    )
    print(
        f"{regions:7d}  {sigma:5.1f}  {parc.n_regions_:12d}  {parc.n_iter_:10d}  "
        f"{hk.rmse(y2_test, parc.predict(X2_test)):.3f}"
    )

# %%
# Boosting: stages and the learning rate
# --------------------------------------
# ``staged_predict`` returns the prediction after every stage of a boosted
# ensemble, so one fit shows how the error develops. With a learning rate of
# 0.3 the error falls about three times as fast as with 0.1, and it is still
# ahead after 120 stages; the smaller rate needs more stages for the same
# error. Both curves are still falling at the end, so the number of stages,
# not the rate, limits the accuracy here.
#
# Test error of boosted hinge trees on the sine product after each
# stage, for two learning rates.
curves = {}
for rate in (0.1, 0.3):
    boost = hk.HingeBoostingRegressor(
        n_estimators=120,
        learning_rate=rate,
        max_depth=1,
        random_state=0,
    ).fit(X2, y2)
    curves[rate] = [
        hk.rmse(y2_test, p) for p in boost.staged_predict(X2_test)
    ]
print("stage    rate 0.1   rate 0.3")
for stage in (5, 10, 20, 40, 80, 120):
    print(
        f"{stage:5d}    {curves[0.1][stage - 1]:.3f}      {curves[0.3][stage - 1]:.3f}"
    )
with plotting.style():
    fig, ax = plt.subplots(figsize=(4.8, 2.8), layout="constrained")
    for rate, colour in zip(
        (0.1, 0.3), plotting.COLORS[:2], strict=True
    ):
        ax.plot(
            np.arange(1, 121),
            curves[rate],
            color=colour,
            label=f"learning rate {rate}",
        )
    ax.set_xlabel("number of stages")
    ax.set_ylabel("test RMSE")
    ax.set_yscale("log")
    ax.legend()
