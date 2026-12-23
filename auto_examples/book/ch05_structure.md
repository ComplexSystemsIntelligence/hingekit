> Friedman’s function has ten inputs, of which five matter: y = 10sin(π x_1 x_2) + 20(x_3 - 0.5)^2 + 10x_4 + 5x_5. The example applies the structure-finding models of Chapter 5 of the book to it and reads the structure they find.

Source: https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch05_structure.html

# Selecting inputs and interactions on Friedman’s function

Friedman’s function has ten inputs, of which five matter: $y = 10\sin(\pi x_1 x_2) + 20(x_3 - 0.5)^2 + 10x_4 + 5x_5$. The example applies the structure-finding models of [Chapter 5 of the book](https://complexsystemsintelligence.github.io/hingekit/book/05-models-that-find-their-own.html) to it and reads the structure they find. PARC and boosting follow on a second data set.

In the book

This page is the worked example of [Chapter 5 of the book](https://complexsystemsintelligence.github.io/hingekit/book/05-models-that-find-their-own.html), *Models that find their own structure*, which gives the theory, the algorithms and the parameters behind it. The same code and output close the chapter in the [web edition](https://complexsystemsintelligence.github.io/hingekit/book/05-models-that-find-their-own.html#worked-example) and in the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf). Every function used below links to its page in the API reference.

## The adaptive model and its decomposition

`AdaptiveHingeRegressor` is fitted to 1500 samples with noise of unit standard deviation. Its attributes list the inputs it uses and their importances. `anova_table` groups the terms by the inputs they involve and reports how much each group contributes to the spread of the prediction. The model uses the five relevant inputs and none of the five noise inputs, and its only interaction is the one between the first two inputs, which the function couples through a product.

```Python
import time

import numpy as np
from sklearn.datasets import [make_friedman1](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_friedman1.html#sklearn.datasets.make_friedman1)

import hingekit as hk

[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [make_friedman1](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_friedman1.html#sklearn.datasets.make_friedman1)(1500, noise=1.0, random_state=0)
[X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [make_friedman1](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_friedman1.html#sklearn.datasets.make_friedman1)(3000, noise=0.0, random_state=1)
[names](https://docs.python.org/3/builtins/stdtypes.html#list) = [f"x{[j](https://docs.python.org/3/builtins/functions.html#int) + 1}" for [j](https://docs.python.org/3/builtins/functions.html#int) in range(10)]

[ahh](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html#hingekit.adaptive.AdaptiveHingeRegressor) = [hk.AdaptiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html#hingekit.adaptive.AdaptiveHingeRegressor)(max_terms=31).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print(
    "terms:",
    len([ahh.basis_](https://docs.python.org/3/builtins/stdtypes.html#list)),
    "  inputs used:",
    [[names](https://docs.python.org/3/builtins/stdtypes.html#list)[[j](https://docs.python.org/3/builtins/functions.html#int)] for [j](https://docs.python.org/3/builtins/functions.html#int) in [ahh.selected_features_](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)],
)
print(
    "test RMSE against the noise-free function:",
    round([hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([y_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [ahh.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html#hingekit.adaptive.AdaptiveHingeRegressor.predict)([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))), 3),
)
print("\ninputs      terms  standard deviation of the component")
for [row](https://docs.python.org/3/builtins/stdtypes.html#dict) in [ahh.anova_table](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html#hingekit.adaptive.AdaptiveHingeRegressor.anova_table)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)):
    [group](https://docs.python.org/3/builtins/stdtypes.html#str) = " * ".join([names](https://docs.python.org/3/builtins/stdtypes.html#list)[[j](https://docs.python.org/3/builtins/functions.html#int)] for [j](https://docs.python.org/3/builtins/functions.html#int) in [row](https://docs.python.org/3/builtins/stdtypes.html#dict)["features"])
    print(f"{[group](https://docs.python.org/3/builtins/stdtypes.html#str):10s}  {[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['n_terms']:5d}  {[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['std']:.2f}")
print("\nfirst lines of the formula:")
print("\n".join([ahh.describe](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html#hingekit.adaptive.AdaptiveHingeRegressor.describe)([names](https://docs.python.org/3/builtins/stdtypes.html#list)).splitlines()[:5]))

```

```
terms: 25   inputs used: ['x1', 'x2', 'x3', 'x4', 'x5']
test RMSE against the noise-free function: 0.304

inputs      terms  standard deviation of the component
x1              2  3.09
x4              2  2.96
x2              3  2.81
x1 * x2        11  1.93
x5              1  1.50
x3              5  1.48

first lines of the formula:
y = +15.7
    +10.1 * (x4 - 0.167)+
    -8.82 * (0.167 - x4)+
    -6.57 * (x1 - 0.628)+
    -3.17 * (0.508 - x2)+

```

The components of the model can be drawn one by one. `component(X,(j,))` evaluates the sum of the terms that involve input `j` alone; plotted against that input it is the model’s estimate of the one-input effect.

The one-input components of the adaptive model for the third, fourth and fifth input (lines) and the true effects (dashed), both centred.

```Python
import matplotlib.pyplot as plt

from hingekit import plotting

[true_effect](https://docs.python.org/3/builtins/stdtypes.html#dict) = {
    2: lambda v: 20 * (v - 0.5) ** 2,
    3: lambda v: 10 * v,
    4: lambda v: 5 * v,
}
[grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.linspace](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html#numpy.linspace)(0, 1, 200)
with [plotting.style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html#hingekit.plotting.style)():
    [fig](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.html#matplotlib.figure.Figure), [axes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(
        1, 3, figsize=(7.2, 2.4), layout="constrained"
    )
    for [ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes), [j](https://docs.python.org/3/builtins/functions.html#int) in zip([axes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), (2, 3, 4), strict=True):
        [probe](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.full](https://numpy.org/doc/stable/reference/generated/numpy.full.html#numpy.full)((200, 10), 0.5)
        [probe](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[:, [j](https://docs.python.org/3/builtins/functions.html#int)] = [grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)
        [part](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [ahh.component](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html#hingekit.adaptive.AdaptiveHingeRegressor.component)([probe](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), ([j](https://docs.python.org/3/builtins/functions.html#int),))
        [ax.plot](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.plot.html#matplotlib.axes.Axes.plot)(
            [grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray),
            [part](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) - [part](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray).mean(),
            color=[plotting.COLORS](https://docs.python.org/3/builtins/stdtypes.html#tuple)[0],
            [label](https://docs.python.org/3/builtins/stdtypes.html#str)="model",
        )
        [ax.plot](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.plot.html#matplotlib.axes.Axes.plot)(
            [grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray),
            [true_effect](https://docs.python.org/3/builtins/stdtypes.html#dict)[[j](https://docs.python.org/3/builtins/functions.html#int)]([grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)) - [true_effect](https://docs.python.org/3/builtins/stdtypes.html#dict)[[j](https://docs.python.org/3/builtins/functions.html#int)]([grid](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)).mean(),
            color=[plotting.INK](https://docs.python.org/3/builtins/stdtypes.html#str),
            linewidth=0.9,
            linestyle=(0, (4, 2)),
            [label](https://docs.python.org/3/builtins/stdtypes.html#str)="true",
        )
        [ax.set_xlabel](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_xlabel.html#matplotlib.axes.Axes.set_xlabel)([names](https://docs.python.org/3/builtins/stdtypes.html#list)[[j](https://docs.python.org/3/builtins/functions.html#int)])
    [axes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0].legend(fontsize=7)

```

![ch05 structure](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_ch05_structure_001.png)

## The parameters of the adaptive model

Four parameters shape the model. `max_terms` limits the forward pass and has the largest effect: with 11 terms the pass stops before all effects are in, the default of 21 is still short for this function, and 41 terms reach the accuracy the data allow. `max_degree=1` forbids interactions: the model is then purely additive and cannot represent the product of the first two inputs. `penalty` is the charge per knot in the GCV score; between two and four it changes the result very little here. `pruning="lasso"` replaces the stepwise deletion by one Lasso path and is faster at the same accuracy.

```Python
print("setting                        terms  test RMSE  time, s")
for [label](https://docs.python.org/3/builtins/stdtypes.html#str), [params](https://docs.python.org/3/builtins/stdtypes.html#dict) in (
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
    [start](https://docs.python.org/3/builtins/functions.html#float) = [time.perf_counter](https://docs.python.org/3/library/time.html#time.perf_counter)()
    [model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html#hingekit.adaptive.AdaptiveHingeRegressor) = [hk.AdaptiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html#hingekit.adaptive.AdaptiveHingeRegressor)(**[params](https://docs.python.org/3/builtins/stdtypes.html#dict)).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    [seconds](https://docs.python.org/3/builtins/functions.html#float) = [time.perf_counter](https://docs.python.org/3/library/time.html#time.perf_counter)() - [start](https://docs.python.org/3/builtins/functions.html#float)
    print(
        f"{[label](https://docs.python.org/3/builtins/stdtypes.html#str):29s}  {len([model.basis_](https://docs.python.org/3/builtins/stdtypes.html#list)):5d}  {[hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([y_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [model.predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html#hingekit.adaptive.AdaptiveHingeRegressor.predict)([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):9.3f}"
        f"  {[seconds](https://docs.python.org/3/builtins/functions.html#float):7.2f}"
    )

```

```
setting                        terms  test RMSE  time, s
default (21 terms, degree 2)      17      0.506     0.22
max_degree=1                      15      1.346     0.09
max_terms=11                       9      1.562     0.07
max_terms=41                      28      0.301     1.06
max_terms=41, penalty=2           29      0.297     1.03
max_terms=41, penalty=4           27      0.307     1.03
max_terms=41, pruning=lasso       35      0.297     0.62

```

## The EHH network

The network reaches a similar accuracy with a different search: candidate nodes are generated in bulk and a sparse regression selects among them. Its `anova_table` counts the selected nodes by the inputs they use. The number of knots per input sets the resolution of the one-input hinges, and the number of candidate intermediate nodes sets how thoroughly the interactions are searched. The table shows that both have a best range. With 100 candidates the interaction of the first two inputs is covered too thinly. With four knots the hinges are too coarse, and with twelve knots and 800 candidates there are so many nodes to choose from that some on the noise inputs are selected; in both cases the error is higher than with the defaults.

```Python
print("knots  candidates  nodes  inputs used     test RMSE")
for [knots](https://docs.python.org/3/builtins/functions.html#int), [candidates](https://docs.python.org/3/builtins/functions.html#int) in ((4, 400), (8, 100), (8, 400), (12, 800)):
    [ehh](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.EHHRegressor.html#hingekit.lattice.EHHRegressor) = [hk.EHHRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.EHHRegressor.html#hingekit.lattice.EHHRegressor)(
        n_knots=[knots](https://docs.python.org/3/builtins/functions.html#int), n_intermediate=[candidates](https://docs.python.org/3/builtins/functions.html#int), random_state=0
    ).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    [used](https://docs.python.org/3/builtins/stdtypes.html#str) = ",".join(str([j](https://docs.python.org/3/builtins/functions.html#int) + 1) for [j](https://docs.python.org/3/builtins/functions.html#int) in [ehh.selected_features_](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    print(
        f"{[knots](https://docs.python.org/3/builtins/functions.html#int):5d}  {[candidates](https://docs.python.org/3/builtins/functions.html#int):10d}  {len([ehh.nodes_](https://docs.python.org/3/builtins/stdtypes.html#list)):5d}  {[used](https://docs.python.org/3/builtins/stdtypes.html#str):14s}  "
        f"{[hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([y_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [ehh](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.EHHRegressor.html#hingekit.lattice.EHHRegressor).predict([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):.3f}"
    )
[ehh](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.EHHRegressor.html#hingekit.lattice.EHHRegressor) = [hk.EHHRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.EHHRegressor.html#hingekit.lattice.EHHRegressor)(random_state=0).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print("\nnodes of the default network by inputs:")
print(
    "  ".join(
        f"{[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['inputs']}: {[row](https://docs.python.org/3/builtins/stdtypes.html#dict)['n_nodes']}"
        for [row](https://docs.python.org/3/builtins/stdtypes.html#dict) in [ehh.anova_table](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.EHHRegressor.html#hingekit.lattice.EHHRegressor.anova_table)([names](https://docs.python.org/3/builtins/stdtypes.html#list))
    )
)

```

```
knots  candidates  nodes  inputs used     test RMSE
    4         400     24  1,2,3,4,5,7,8,10  0.475
    8         100     21  1,2,3,4,5       0.721
    8         400     29  1,2,3,4,5       0.310
   12         800     39  1,2,3,4,5,6,8,9,10  0.512

nodes of the default network by inputs:
x1: 1  x2: 1  x3: 4  x4: 1  x5: 1  x1 * x2: 16  x1 * x3: 2  x2 * x3: 2  x3 * x5: 1

```

## PARC: regions and the separation weight

PARC is tried on the sine-product surface. More regions reduce the error. The weight `sigma` balances the fit against the separability of the clusters. With zero the samples are assigned by the fit alone; the clusters then overlap in the input space, the separator cannot reproduce them, and the error on new data is clearly higher. Between one and ten the result hardly changes, and the larger weight converges in fewer iterations.

```Python
from hingekit.datasets import [make_sine_product](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_sine_product.html#hingekit.datasets.make_sine_product)

[X2](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y2](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [make_sine_product](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_sine_product.html#hingekit.datasets.make_sine_product)(2000, noise=0.1, random_state=0)
[X2_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y2_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [make_sine_product](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_sine_product.html#hingekit.datasets.make_sine_product)(3000, random_state=1)
print("regions  sigma  regions kept  iterations  test RMSE")
for [regions](https://docs.python.org/3/builtins/functions.html#int), [sigma](https://docs.python.org/3/builtins/functions.html#float) in (
    (4, 1.0),
    (8, 0.0),
    (8, 1.0),
    (8, 10.0),
    (12, 1.0),
):
    [parc](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.PARCRegressor.html#hingekit.lattice.PARCRegressor) = [hk.PARCRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.PARCRegressor.html#hingekit.lattice.PARCRegressor)([regions](https://docs.python.org/3/builtins/functions.html#int), [sigma](https://docs.python.org/3/builtins/functions.html#float)=[sigma](https://docs.python.org/3/builtins/functions.html#float), random_state=0).fit(
        [X2](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y2](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)
    )
    print(
        f"{[regions](https://docs.python.org/3/builtins/functions.html#int):7d}  {[sigma](https://docs.python.org/3/builtins/functions.html#float):5.1f}  {[parc.n_regions_](https://docs.python.org/3/builtins/functions.html#int):12d}  {[parc.n_iter_](https://docs.python.org/3/builtins/functions.html#int):10d}  "
        f"{[hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([y2_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [parc](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.PARCRegressor.html#hingekit.lattice.PARCRegressor).predict([X2_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):.3f}"
    )

```

```
regions  sigma  regions kept  iterations  test RMSE
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
      4    1.0             4          15  0.837
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
      8    0.0             8          30  0.580
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
      8    1.0             8          14  0.402
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
      8   10.0             8           5  0.408
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
     12    1.0            12          30  0.258

```

## Boosting: stages and the learning rate

`staged_predict` returns the prediction after every stage of a boosted ensemble, so one fit shows how the error develops. With a learning rate of 0.3 the error falls about three times as fast as with 0.1, and it is still ahead after 120 stages; the smaller rate needs more stages for the same error. Both curves are still falling at the end, so the number of stages, not the rate, limits the accuracy here.

Test error of boosted hinge trees on the sine product after each stage, for two learning rates.

```Python
[curves](https://docs.python.org/3/builtins/stdtypes.html#dict) = {}
for [rate](https://docs.python.org/3/builtins/functions.html#float) in (0.1, 0.3):
    [boost](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ensemble.HingeBoostingRegressor.html#hingekit.ensemble.HingeBoostingRegressor) = [hk.HingeBoostingRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ensemble.HingeBoostingRegressor.html#hingekit.ensemble.HingeBoostingRegressor)(
        n_estimators=120,
        learning_rate=[rate](https://docs.python.org/3/builtins/functions.html#float),
        max_depth=1,
        random_state=0,
    ).fit([X2](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y2](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    [curves](https://docs.python.org/3/builtins/stdtypes.html#dict)[[rate](https://docs.python.org/3/builtins/functions.html#float)] = [
        [hk.rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html#hingekit.rmse)([y2_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), p) for p in [boost.staged_predict](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ensemble.HingeBoostingRegressor.html#hingekit.ensemble.HingeBoostingRegressor.staged_predict)([X2_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    ]
print("stage    rate 0.1   rate 0.3")
for [stage](https://docs.python.org/3/builtins/functions.html#int) in (5, 10, 20, 40, 80, 120):
    print(
        f"{[stage](https://docs.python.org/3/builtins/functions.html#int):5d}    {[curves](https://docs.python.org/3/builtins/stdtypes.html#dict)[0.1][[stage](https://docs.python.org/3/builtins/functions.html#int) - 1]:.3f}      {[curves](https://docs.python.org/3/builtins/stdtypes.html#dict)[0.3][[stage](https://docs.python.org/3/builtins/functions.html#int) - 1]:.3f}"
    )
with [plotting.style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html#hingekit.plotting.style)():
    [fig](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.html#matplotlib.figure.Figure), [ax](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes) = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(4.8, 2.8), layout="constrained")
    for [rate](https://docs.python.org/3/builtins/functions.html#float), [colour](https://docs.python.org/3/builtins/stdtypes.html#str) in zip(
        (0.1, 0.3), [plotting.COLORS](https://docs.python.org/3/builtins/stdtypes.html#tuple)[:2], strict=True
    ):
        [ax.plot](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.plot.html#matplotlib.axes.Axes.plot)(
            [np.arange](https://numpy.org/doc/stable/reference/generated/numpy.arange.html#numpy.arange)(1, 121),
            [curves](https://docs.python.org/3/builtins/stdtypes.html#dict)[[rate](https://docs.python.org/3/builtins/functions.html#float)],
            color=[colour](https://docs.python.org/3/builtins/stdtypes.html#str),
            [label](https://docs.python.org/3/builtins/stdtypes.html#str)=f"learning rate {[rate](https://docs.python.org/3/builtins/functions.html#float)}",
        )
    [ax.set_xlabel](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_xlabel.html#matplotlib.axes.Axes.set_xlabel)("number of stages")
    [ax.set_ylabel](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_ylabel.html#matplotlib.axes.Axes.set_ylabel)("test RMSE")
    [ax.set_yscale](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_yscale.html#matplotlib.axes.Axes.set_yscale)("log")
    [ax.legend](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.legend.html#matplotlib.axes.Axes.legend)()

```

![ch05 structure](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_ch05_structure_002.png)

```
stage    rate 0.1   rate 0.3
    5    1.150      0.643
   10    0.881      0.373
   20    0.544      0.208
   40    0.268      0.136
   80    0.171      0.083
  120    0.132      0.073

```

**Total running time of the script:** (0 minutes 49.330 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
