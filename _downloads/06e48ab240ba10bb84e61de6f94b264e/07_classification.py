"""
Classification with hinges: a bent class boundary, and what the model says about it
===================================================================================

.. admonition:: In the book

   `Chapter 7 of the book <../book/07-classification-with-hinges.html>`__, *Classification with hinges*, explains the method. Its worked example, :ref:`sphx_glr_auto_examples_book_ch07_classification.py`, goes through the functions and their parameters step by step.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from hingekit import AdditiveHingeClassifier, HingeTreeClassifier, feature_importance
from hingekit.datasets import make_piecewise_classes

X, y = make_piecewise_classes(900, n_classes=3, noise=0.15, random_state=0)
Xt, yt = make_piecewise_classes(3000, n_classes=3, noise=0.15, random_state=1)

print("Three classes separated by the level lines of a hinge (test accuracy)")
models = [
    ("logistic regression", LogisticRegression(max_iter=500)),
    ("decision tree, depth 4", DecisionTreeClassifier(max_depth=4, random_state=0)),
    ("hinge tree classifier, depth 2", HingeTreeClassifier(2, random_state=0)),
    ("additive hinge classifier, 3 hinges", AdditiveHingeClassifier(3, random_state=0)),
]
for name, model in models:
    print(f"  {name:38s} {model.fit(X, y).score(Xt, yt):.3f}")

clf = models[-1][1]
regions = np.unique(clf.active(X), axis=0)
print(f"\nThe additive classifier is a logistic regression in each of {len(regions)} regions.")
coef, intercept = clf.local_models(np.array([[1.5, 1.0], [-1.5, 1.0]]))
for point, c, i in zip(("x = (1.5, 1.0)", "x = (-1.5, 1.0)"), coef, intercept, strict=True):
    print(
        f"  at {point}: score of class 2 minus class 0 = "
        f"{c[2, 0] - c[0, 0]:+.2f}*x1 {c[2, 1] - c[0, 1]:+.2f}*x2 {i[2] - i[0]:+.2f}"
    )
print("  the sign of x1 turns over between the two points: the boundary is bent")
print(f"importance of the inputs: {np.round(feature_importance(clf, X), 2).tolist()}")

print("\nThe hinge tree classifier:")
print(models[2][1].describe(["x1", "x2"]))
