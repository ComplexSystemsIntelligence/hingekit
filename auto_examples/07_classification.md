> Chapter 7 of the book, Classification with hinges, explains the method. Its worked example, A hinge classifier from the first fit to its local log-odds, goes through the functions and their parameters step by step.

Source: https://complexsystemsintelligence.github.io/hingekit/auto_examples/07_classification.html

# Classification with hinges: a bent class boundary, and what the model says about it

In the book

[Chapter 7 of the book](https://complexsystemsintelligence.github.io/hingekit/book/07-classification-with-hinges.html), *Classification with hinges*, explains the method. Its worked example, [A hinge classifier from the first fit to its local log-odds](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch07_classification.html#sphx-glr-auto-examples-book-ch07-classification-py), goes through the functions and their parameters step by step.

```
Three classes separated by the level lines of a hinge (test accuracy)
  logistic regression                    0.671
  decision tree, depth 4                 0.836
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
  warnings.warn(depr_msg, FutureWarning)
  hinge tree classifier, depth 2         0.912
  additive hinge classifier, 3 hinges    0.923

The additive classifier is a logistic regression in each of 3 regions.
  at x = (1.5, 1.0): score of class 2 minus class 0 = +17.53*x1 +19.27*x2 -24.29
  at x = (-1.5, 1.0): score of class 2 minus class 0 = -1.57*x1 +0.20*x2 +15.34
  the sign of x1 turns over between the two points: the boundary is bent
importance of the inputs: [0.54, 0.46]

The hinge tree classifier:
node 0 [0: 300, 1: 300, 2: 300]: if -0.157*x1 +0.351*x2 -0.202 >= 0
    node 1 [0: 2, 1: 94, 2: 218]: if +1*x1 +0.525*x2 -0.507 >= 0
        leaf 3 [0: 1, 1: 43, 2: 97] -> logistic model
    else
        leaf 4 [0: 1, 1: 51, 2: 121] -> logistic model
else
    node 2 [0: 298, 1: 206, 2: 82]: if +0.911*x1 +0.078*x2 -0.0516 >= 0
        leaf 5 [0: 187, 1: 70, 2: 56] -> logistic model
    else
        leaf 6 [0: 111, 1: 136, 2: 26] -> logistic model

```

```Python
import numpy as np
from sklearn.linear_model import [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html#sklearn.linear_model.LogisticRegression)
from sklearn.tree import [DecisionTreeClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html#sklearn.tree.DecisionTreeClassifier)

from hingekit import [AdditiveHingeClassifier](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html#hingekit.classify.AdditiveHingeClassifier), [HingeTreeClassifier](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.HingeTreeClassifier.html#hingekit.classify.HingeTreeClassifier), feature_importance
from hingekit.datasets import [make_piecewise_classes](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_piecewise_classes.html#hingekit.datasets.make_piecewise_classes)

[X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [make_piecewise_classes](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_piecewise_classes.html#hingekit.datasets.make_piecewise_classes)(900, n_classes=3, noise=0.15, random_state=0)
[Xt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [yt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [make_piecewise_classes](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_piecewise_classes.html#hingekit.datasets.make_piecewise_classes)(3000, n_classes=3, noise=0.15, random_state=1)

print("Three classes separated by the level lines of a hinge (test accuracy)")
[models](https://docs.python.org/3/builtins/stdtypes.html#list) = [
    ("logistic regression", [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html#sklearn.linear_model.LogisticRegression)(max_iter=500)),
    ("decision tree, depth 4", [DecisionTreeClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html#sklearn.tree.DecisionTreeClassifier)(max_depth=4, random_state=0)),
    ("hinge tree classifier, depth 2", [HingeTreeClassifier](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.HingeTreeClassifier.html#hingekit.classify.HingeTreeClassifier)(2, random_state=0)),
    ("additive hinge classifier, 3 hinges", [AdditiveHingeClassifier](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html#hingekit.classify.AdditiveHingeClassifier)(3, random_state=0)),
]
for [name](https://docs.python.org/3/builtins/stdtypes.html#str), [model](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html#hingekit.classify.AdditiveHingeClassifier) in [models](https://docs.python.org/3/builtins/stdtypes.html#list):
    print(f"  {[name](https://docs.python.org/3/builtins/stdtypes.html#str):38s} {[model.fit](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html#hingekit.classify.AdditiveHingeClassifier.fit)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [y](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)).score([Xt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [yt](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)):.3f}")

[clf](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html#hingekit.classify.AdditiveHingeClassifier) = [models](https://docs.python.org/3/builtins/stdtypes.html#list)[-1][1]
[regions](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [np.unique](https://numpy.org/doc/stable/reference/generated/numpy.unique.html#numpy.unique)([clf.active](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html#hingekit.classify.AdditiveHingeClassifier.active)([X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), axis=0)
print(f"\nThe additive classifier is a logistic regression in each of {len([regions](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray))} regions.")
[coef](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [intercept](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) = [clf.local_models](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html#hingekit.classify.AdditiveHingeClassifier.local_models)([np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([[1.5, 1.0], [-1.5, 1.0]]))
for [point](https://docs.python.org/3/builtins/stdtypes.html#str), [c](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [i](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) in zip(("x = (1.5, 1.0)", "x = (-1.5, 1.0)"), [coef](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), [intercept](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), strict=True):
    print(
        f"  at {[point](https://docs.python.org/3/builtins/stdtypes.html#str)}: score of class 2 minus class 0 = "
        f"{[c](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[2, 0] - [c](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0, 0]:+.2f}*x1 {[c](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[2, 1] - [c](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0, 1]:+.2f}*x2 {[i](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[2] - [i](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)[0]:+.2f}"
    )
print("  the sign of x1 turns over between the two points: the boundary is bent")
print(f"importance of the inputs: {[np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)(feature_importance([clf](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html#hingekit.classify.AdditiveHingeClassifier), [X](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)), 2).tolist()}")

print("\nThe hinge tree classifier:")
print([models](https://docs.python.org/3/builtins/stdtypes.html#list)[2][1].describe(["x1", "x2"]))

```

**Total running time of the script:** (0 minutes 0.435 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
