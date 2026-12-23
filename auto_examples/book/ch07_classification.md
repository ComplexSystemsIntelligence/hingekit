> The classifiers of Chapter 7 of the book on a three-class problem with bent boundaries: how many hinges are needed, what the regularisation does, how the probabilities and the local models are read, and how the tree classifier…

Source: https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch07_classification.html

# A hinge classifier from the first fit to its local log-odds

The classifiers of [Chapter 7 of the book](https://complexsystemsintelligence.github.io/hingekit/book/07-classification-with-hinges.html) on a three-class problem with bent boundaries: how many hinges are needed, what the regularisation does, how the probabilities and the local models are read, and how the tree classifier compares.

In the book

This page is the worked example of [Chapter 7 of the book](https://complexsystemsintelligence.github.io/hingekit/book/07-classification-with-hinges.html), *Classification with hinges*, which gives the theory, the algorithms and the parameters behind it. The same code and output close the chapter in the [web edition](https://complexsystemsintelligence.github.io/hingekit/book/07-classification-with-hinges.html#worked-example) and in the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf). Every function used below links to its page in the API reference.

## The data and the number of hinges

The three classes are cut from the level lines of a hinge, so their boundaries are bent. The table fits the additive classifier with zero to five hinges; zero hinges is a plain multinomial logistic regression. One hinge already lifts the accuracy from two thirds to above ninety per cent, because the classes bend along a single line; more hinges add little, and the training and test accuracies stay close, so there is no sign of overfitting.

```Python
import numpy as np
from sklearn.linear_model import [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html#sklearn.linear_model.LogisticRegression)

import hingekit as hk
from hingekit.datasets import [make_piecewise_classes](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_piecewise_classes.html#hingekit.datasets.make_piecewise_classes)

[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [make_piecewise_classes](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_piecewise_classes.html#hingekit.datasets.make_piecewise_classes)(
    900, n_classes=3, noise=0.15, random_state=0
)
[X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [make_piecewise_classes](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_piecewise_classes.html#hingekit.datasets.make_piecewise_classes)(
    3000, n_classes=3, noise=0.15, random_state=1
)
[logistic](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html#sklearn.linear_model.LogisticRegression) = [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html#sklearn.linear_model.LogisticRegression)(max_iter=500).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print("hinges  train accuracy  test accuracy")
print(
    f"{0:6d}  {[logistic.score](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html#sklearn.linear_model.LogisticRegression.score)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)):14.3f}  {[logistic.score](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html#sklearn.linear_model.LogisticRegression.score)([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)):13.3f}"
)
[classifiers](https://docs.python.org/3/builtins/stdtypes.html#dict) = {}
for [k](https://docs.python.org/3/builtins/functions.html#int) in (1, 2, 3, 5):
    [classifiers](https://docs.python.org/3/builtins/stdtypes.html#dict)[[k](https://docs.python.org/3/builtins/functions.html#int)] = [hk.AdditiveHingeClassifier](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html#hingekit.classify.AdditiveHingeClassifier)(
        n_hinges=[k](https://docs.python.org/3/builtins/functions.html#int), random_state=0
    ).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    print(
        f"{[k](https://docs.python.org/3/builtins/functions.html#int):6d}  {[classifiers](https://docs.python.org/3/builtins/stdtypes.html#dict)[[k](https://docs.python.org/3/builtins/functions.html#int)].score([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)):14.3f}  {[classifiers](https://docs.python.org/3/builtins/stdtypes.html#dict)[[k](https://docs.python.org/3/builtins/functions.html#int)].score([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)):13.3f}"
    )

```

```
hinges  train accuracy  test accuracy
     0           0.692          0.671
     1           0.922          0.921
     2           0.926          0.924
     3           0.926          0.923
     5           0.929          0.926

```

## Regularisation

`alpha` penalises the size of the weights. Up to the default of 0.001 it has no visible effect on these data. A value of 0.01 already flattens the scores: the accuracy falls a little and the log-loss, which rewards honest probabilities, rises by half. At 0.1 the hinges are suppressed and the classifier is back at the accuracy of the logistic regression. The penalty should therefore be raised only when the training and test accuracies diverge.

```Python
from sklearn.metrics import [log_loss](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.log_loss.html#sklearn.metrics.log_loss)

print("alpha    test accuracy  test log-loss")
for [alpha](https://docs.python.org/3/builtins/functions.html#float) in (1e-6, 1e-4, 1e-2, 1e-1, 1.0):
    [clf](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html#hingekit.classify.AdditiveHingeClassifier) = [hk.AdditiveHingeClassifier](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html#hingekit.classify.AdditiveHingeClassifier)(
        n_hinges=3, [alpha](https://docs.python.org/3/builtins/functions.html#float)=[alpha](https://docs.python.org/3/builtins/functions.html#float), random_state=0
    ).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
    print(
        f"{[alpha](https://docs.python.org/3/builtins/functions.html#float):7.0e}  {[clf.score](https://scikit-learn.org/stable/modules/generated/sklearn.base.ClassifierMixin.html#sklearn.base.ClassifierMixin.score)([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)):13.3f}  "
        f"{[log_loss](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.log_loss.html#sklearn.metrics.log_loss)([y_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [clf.predict_proba](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html#hingekit.classify.AdditiveHingeClassifier.predict_proba)([X_test](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))):13.3f}"
    )

```

```
alpha    test accuracy  test log-loss
  1e-06          0.923          0.178
  1e-04          0.925          0.180
  1e-02          0.915          0.275
  1e-01          0.673          0.741
  1e+00          0.645          0.968

```

## Probabilities and local log-odds

For two points, one deep inside a class and one near a boundary, the listing prints the class probabilities, the pattern of active hinges, and the local model. Within a region the scores are linear, so the difference of two rows of the local coefficients is the change of the log-odds between two classes per unit of each input: it says which input speaks for which class at that point.

```Python
[clf](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html#hingekit.classify.AdditiveHingeClassifier) = [classifiers](https://docs.python.org/3/builtins/stdtypes.html#dict)[3]
[points](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([[1.2, -0.8], [0.1, 0.4]])
[np.set_printoptions](https://numpy.org/doc/stable/reference/generated/numpy.set_printoptions.html#numpy.set_printoptions)(precision=2, suppress=True)
[proba](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [clf.predict_proba](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html#hingekit.classify.AdditiveHingeClassifier.predict_proba)([points](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[active](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [clf.active](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html#hingekit.classify.AdditiveHingeClassifier.active)([points](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
[coef](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [intercept](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [clf.local_models](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html#hingekit.classify.AdditiveHingeClassifier.local_models)([points](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
for [i](https://docs.python.org/3/builtins/functions.html#int), [point](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) in enumerate([points](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)):
    print(
        f"point {[point](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)}: probabilities {[proba](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[i](https://docs.python.org/3/builtins/functions.html#int)]}, active hinges {[active](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[i](https://docs.python.org/3/builtins/functions.html#int)].astype(int)}"
    )
    print(
        f"   log-odds of class 2 against class 0 per unit of (x1, x2): {[coef](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[i](https://docs.python.org/3/builtins/functions.html#int), 2] - [coef](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[[i](https://docs.python.org/3/builtins/functions.html#int), 0]}"
    )

```

```
point [ 1.2 -0.8]: probabilities [0.99 0.01 0.  ], active hinges [0 1 1]
   log-odds of class 2 against class 0 per unit of (x1, x2): [17.53 19.27]
point [0.1 0.4]: probabilities [0.83 0.17 0.  ], active hinges [0 1 0]
   log-odds of class 2 against class 0 per unit of (x1, x2): [-18.8    9.66]

```

Decision regions of the logistic regression and of the additive classifier with three hinges. The dots are the training samples.

```Python
import matplotlib.pyplot as plt

from hingekit import plotting

with [plotting.style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html#hingekit.plotting.style)():
    [fig](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.html#matplotlib.figure.Figure), [axes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(
        1, 2, figsize=(7.2, 3.2), layout="constrained"
    )
    [plotting.plot_decision_regions_2d](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_decision_regions_2d.html#hingekit.plotting.plot_decision_regions_2d)([logistic](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html#sklearn.linear_model.LogisticRegression), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), ax=[axes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0])
    [axes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0].set_title("Logistic regression", fontsize=9)
    [plotting.plot_decision_regions_2d](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_decision_regions_2d.html#hingekit.plotting.plot_decision_regions_2d)([clf](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html#hingekit.classify.AdditiveHingeClassifier), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), ax=[axes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[1])
    [axes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[1].set_title("Three hinges", fontsize=9)
    [axes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0].get_legend().remove()

```

![Logistic regression, Three hinges](https://complexsystemsintelligence.github.io/hingekit/_images/sphx_glr_ch07_classification_001.png)

## The tree classifier and a cross-validated comparison

`HingeTreeClassifier` divides the space by a hinge tree fitted to the class labels and fits a logistic model in every leaf. The comparison is by five-fold cross-validation on the training data. The tree classifier needs depth two here: with a single split its two leaves still contain a bent boundary each. At depth two it is close to the additive classifier, and both are far ahead of the logistic regression and ahead of a conventional decision tree with sixteen leaves, which has to approximate the oblique boundaries by steps. The printout shows the root of the tree classifier with the class counts of its leaves.

```Python
from sklearn.model_selection import [cross_val_score](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_score.html#sklearn.model_selection.cross_val_score)
from sklearn.tree import [DecisionTreeClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html#sklearn.tree.DecisionTreeClassifier)

print("classifier                        CV accuracy (std)")
for [label](https://docs.python.org/3/builtins/stdtypes.html#str), [model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html#hingekit.classify.AdditiveHingeClassifier) in (
    ("logistic regression", [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html#sklearn.linear_model.LogisticRegression)(max_iter=500)),
    (
        "decision tree, depth 4",
        [DecisionTreeClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html#sklearn.tree.DecisionTreeClassifier)(max_depth=4, random_state=0),
    ),
    (
        "hinge tree classifier, depth 1",
        [hk.HingeTreeClassifier](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.HingeTreeClassifier.html#hingekit.classify.HingeTreeClassifier)(max_depth=1, random_state=0),
    ),
    (
        "hinge tree classifier, depth 2",
        [hk.HingeTreeClassifier](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.HingeTreeClassifier.html#hingekit.classify.HingeTreeClassifier)(max_depth=2, random_state=0),
    ),
    (
        "additive classifier, 3 hinges",
        [hk.AdditiveHingeClassifier](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html#hingekit.classify.AdditiveHingeClassifier)(3, random_state=0),
    ),
):
    [scores](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [cross_val_score](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_score.html#sklearn.model_selection.cross_val_score)([model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html#hingekit.classify.AdditiveHingeClassifier), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), cv=5)
    print(f"{[label](https://docs.python.org/3/builtins/stdtypes.html#str):32s}  {[scores](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray).mean():.3f} ({[scores](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray).std():.3f})")
[tree_clf](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.HingeTreeClassifier.html#hingekit.classify.HingeTreeClassifier) = [hk.HingeTreeClassifier](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.HingeTreeClassifier.html#hingekit.classify.HingeTreeClassifier)(max_depth=1, random_state=0).fit([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))
print(
    "\n" + "\n".join([tree_clf.describe](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.HingeTreeClassifier.html#hingekit.classify.HingeTreeClassifier.describe)(["x1", "x2"]).splitlines()[:6])
)

```

```
classifier                        CV accuracy (std)
logistic regression               0.683 (0.027)
decision tree, depth 4            0.836 (0.030)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
hinge tree classifier, depth 1    0.689 (0.014)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
hinge tree classifier, depth 2    0.909 (0.021)
additive classifier, 3 hinges     0.918 (0.015)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)

node 0 [0: 300, 1: 300, 2: 300]: if -0.157*x1 +0.351*x2 -0.202 >= 0
    leaf 1 [0: 2, 1: 94, 2: 218] -> logistic model
else
    leaf 2 [0: 298, 1: 206, 2: 82] -> logistic model

```

**Total running time of the script:** (0 minutes 3.709 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
