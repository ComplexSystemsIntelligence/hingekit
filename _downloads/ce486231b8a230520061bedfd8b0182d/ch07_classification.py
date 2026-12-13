"""
A hinge classifier from the first fit to its local log-odds
===========================================================

The classifiers of `Chapter 7 of the book <../../book/07-classification-with-hinges.html>`__ on a three-class problem with bent boundaries: how
many hinges are needed, what the regularisation does, how the probabilities and
the local models are read, and how the tree classifier compares.

.. admonition:: In the book

   This page is the worked example of `Chapter 7 of the book <../../book/07-classification-with-hinges.html>`__, *Classification with hinges*, which gives the theory, the algorithms and the parameters behind it. The same code and output close the chapter in the `web edition <../../book/07-classification-with-hinges.html#worked-example>`__ and in the `PDF <../../hingekit-book.pdf>`__. Every function used below links to its page in the API reference.
"""

# %%
# The data and the number of hinges
# ---------------------------------
# The three classes are cut from the level lines of a hinge, so their
# boundaries are bent. The table fits the additive classifier with zero to five
# hinges; zero hinges is a plain multinomial logistic regression. One hinge
# already lifts the accuracy from two thirds to above ninety per cent, because
# the classes bend along a single line; more hinges add little, and the
# training and test accuracies stay close, so there is no sign of overfitting.
import numpy as np
from sklearn.linear_model import LogisticRegression

import hingekit as hk
from hingekit.datasets import make_piecewise_classes

X, y = make_piecewise_classes(
    900, n_classes=3, noise=0.15, random_state=0
)
X_test, y_test = make_piecewise_classes(
    3000, n_classes=3, noise=0.15, random_state=1
)
logistic = LogisticRegression(max_iter=500).fit(X, y)
print("hinges  train accuracy  test accuracy")
print(
    f"{0:6d}  {logistic.score(X, y):14.3f}  {logistic.score(X_test, y_test):13.3f}"
)
classifiers = {}
for k in (1, 2, 3, 5):
    classifiers[k] = hk.AdditiveHingeClassifier(
        n_hinges=k, random_state=0
    ).fit(X, y)
    print(
        f"{k:6d}  {classifiers[k].score(X, y):14.3f}  {classifiers[k].score(X_test, y_test):13.3f}"
    )

# %%
# Regularisation
# --------------
# ``alpha`` penalises the size of the weights. Up to the default of 0.001 it
# has no visible effect on these data. A value of 0.01 already flattens the
# scores: the accuracy falls a little and the log-loss, which rewards honest
# probabilities, rises by half. At 0.1 the hinges are suppressed and the
# classifier is back at the accuracy of the logistic regression. The penalty
# should therefore be raised only when the training and test accuracies
# diverge.
from sklearn.metrics import log_loss

print("alpha    test accuracy  test log-loss")
for alpha in (1e-6, 1e-4, 1e-2, 1e-1, 1.0):
    clf = hk.AdditiveHingeClassifier(
        n_hinges=3, alpha=alpha, random_state=0
    ).fit(X, y)
    print(
        f"{alpha:7.0e}  {clf.score(X_test, y_test):13.3f}  "
        f"{log_loss(y_test, clf.predict_proba(X_test)):13.3f}"
    )

# %%
# Probabilities and local log-odds
# --------------------------------
# For two points, one deep inside a class and one near a boundary, the listing
# prints the class probabilities, the pattern of active hinges, and the local
# model. Within a region the scores are linear, so the difference of two rows
# of the local coefficients is the change of the log-odds between two classes
# per unit of each input: it says which input speaks for which class at that
# point.
clf = classifiers[3]
points = np.array([[1.2, -0.8], [0.1, 0.4]])
np.set_printoptions(precision=2, suppress=True)
proba = clf.predict_proba(points)
active = clf.active(points)
coef, intercept = clf.local_models(points)
for i, point in enumerate(points):
    print(
        f"point {point}: probabilities {proba[i]}, active hinges {active[i].astype(int)}"
    )
    print(
        f"   log-odds of class 2 against class 0 per unit of (x1, x2): {coef[i, 2] - coef[i, 0]}"
    )

# %%
# Decision regions of the logistic regression and of the additive
# classifier with three hinges. The dots are the training samples.
import matplotlib.pyplot as plt

from hingekit import plotting

with plotting.style():
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 3.2), layout="constrained"
    )
    plotting.plot_decision_regions_2d(logistic, X, y, ax=axes[0])
    axes[0].set_title("Logistic regression", fontsize=9)
    plotting.plot_decision_regions_2d(clf, X, y, ax=axes[1])
    axes[1].set_title("Three hinges", fontsize=9)
    axes[0].get_legend().remove()

# %%
# The tree classifier and a cross-validated comparison
# ----------------------------------------------------
# ``HingeTreeClassifier`` divides the space by a hinge tree fitted to the class
# labels and fits a logistic model in every leaf. The comparison is by
# five-fold cross-validation on the training data. The tree classifier needs
# depth two here: with a single split its two leaves still contain a bent
# boundary each. At depth two it is close to the additive classifier, and both
# are far ahead of the logistic regression and ahead of a conventional
# decision tree with sixteen leaves, which has to approximate the oblique
# boundaries by steps. The printout shows the root of the tree classifier with
# the class counts of its leaves.
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

print("classifier                        CV accuracy (std)")
for label, model in (
    ("logistic regression", LogisticRegression(max_iter=500)),
    (
        "decision tree, depth 4",
        DecisionTreeClassifier(max_depth=4, random_state=0),
    ),
    (
        "hinge tree classifier, depth 1",
        hk.HingeTreeClassifier(max_depth=1, random_state=0),
    ),
    (
        "hinge tree classifier, depth 2",
        hk.HingeTreeClassifier(max_depth=2, random_state=0),
    ),
    (
        "additive classifier, 3 hinges",
        hk.AdditiveHingeClassifier(3, random_state=0),
    ),
):
    scores = cross_val_score(model, X, y, cv=5)
    print(f"{label:32s}  {scores.mean():.3f} ({scores.std():.3f})")
tree_clf = hk.HingeTreeClassifier(max_depth=1, random_state=0).fit(X, y)
print(
    "\n" + "\n".join(tree_clf.describe(["x1", "x2"]).splitlines()[:6])
)
