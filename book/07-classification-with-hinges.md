# 7 Classification with hinges

> Breiman proposed hinges for classification as well as for regression. This chapter builds two classifiers on that idea, one from a sum of hinges and one from a tree, and shows on a three-class example how a few hinges produce…

Source: https://complexsystemsintelligence.github.io/hingekit/book/07-classification-with-hinges.html

## Chapter 7
Classification with hinges

Breiman proposed hinges for classification as well as for regression. This chapter builds two classifiers on that idea, one from a sum of hinges and one from a tree, and shows on a three-class example how a few hinges produce decision boundaries that a linear classifier cannot.

### 7.1 From a regression surface to class scores

A linear classifier computes one score per class as a linear function of the inputs, and passes the scores through the softmax function to obtain probabilities. Its decision boundaries are hyperplanes. Replacing the linear scores with piecewise-linear ones keeps everything else in place and lets the boundaries bend.

The additive hinge classifier does this with shared hinges. A set of K hinges max ⁡(0,xeTwj) is computed once, and each class score is a linear combination of the inputs and of these K values,

| gc(x)=xeT𝜃c+∑j=1Kvcjmax⁡(0,xeTwj),P(c∣x)=exp⁡gc(x)∑c′exp⁡gc′(x). | (7.1) |
|---|---|

The parameters minimise the cross-entropy −∑ ⁡k ln ⁡P(ck∣xk) plus a small penalty alpha on the weights. The model is a small rectified-linear network with a direct linear path, and it is trained with a quasi-Newton method. Inside each region of the hinges the scores are linear, so the classifier is locally a logistic regression, and its local coefficients can be read as such.

The hinge tree classifier takes the other route, in two steps. It first fits a hinge tree to the class indicators, coded as numbers, which divides the input space into regions along the directions in which the classes change. It then fits a logistic model in each leaf, with the regularisation C; a leaf that holds one class only predicts that class. Its describe method prints the tree, and apply returns the leaf of each sample.

```
clf = hk.[AdditiveHingeClassifier](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html)(n_hinges=3, random_state=0).fit(X, y)
clf.predict_proba(X_new)
clf.active(X_new)          # which hinges are active at each row
tree_clf = hk.[HingeTreeClassifier](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.HingeTreeClassifier.html)(max_depth=2, random_state=0).fit(X, y)
```

Both follow the scikit-learn conventions for classifiers, with classes_, predict and predict_proba, and work in pipelines, cross-validation and grid search; the additive classifier also has decision_function, which returns the scores of eq. ([7.1]).

### 7.2 Three classes with bent boundaries

The example has two inputs and three classes. The classes are cut from the level lines of a hinge, so the boundaries between them are bent lines, and noise blurs them. Figure [7.1] compares the logistic regression with the additive hinge classifier with three hinges.

![Figure 7.1](https://complexsystemsintelligence.github.io/hingekit/book/figures/classification.png)

Figure 7.1. Decision regions on a three-class problem. The linear classifier can only draw straight boundaries; three shared hinges let the boundaries bend where the data require it.

The straight boundaries of the logistic regression cut through the classes. The hinge classifier bends each boundary once or twice and follows the classes. Table [7.1] gives the accuracies on a separate test set. A conventional decision tree of depth four, with sixteen axis-parallel leaves, lies between the two: it can approximate an oblique boundary only by a staircase.

Table 7.1. Test accuracy on the three-class problem.

| Classifier | Accuracy |
|---|---|
| Logistic regression | 0.671 |
| Decision tree, depth 4 | 0.836 |
| Hinge tree classifier, depth 2 | 0.912 |
| Additive hinge classifier, 3 hinges | 0.924 |

### 7.3 Reading a hinge classifier

The interpretation carries over from regression with one change of vocabulary. Within a region, the difference between the scores of two classes is a linear function, and its coefficients are log-odds per unit of an input. The method local_models returns them for any point, which answers the question a user of a classifier most often asks: which inputs speak for this class here, and how strongly? The regions themselves are given by the activation pattern of the hinges; in the example the training data visit 3 of them.

```
coef, intercept = clf.local_models(X_new)     # (n, classes, inputs) and (n, classes)
log_odds = coef[:, 1, :] - coef[:, 0, :]      # class 1 against class 0, per unit of each input
hk.[feature_importance](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.feature_importance.html)(clf, X)                 # one number per input
```

Both classifiers have local_models, so the tools that build on it apply to them as well: the importance of the inputs, the monitoring of drift, and the model card. For the tree classifier the local model of a sample is the logistic model of its leaf.

### 7.4 Worked example: a hinge classifier from the first fit to its local log-odds

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/hingekit/blob/gh-pages/notebooks/auto_examples/book/ch07_classification.ipynb)[This example in the gallery, with its notebook and script: `ch07_classification.py`](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch07_classification.html)

The classifiers of chapter [7] on a three-class problem with bent boundaries: how many hinges are needed, what the regularisation does, how the probabilities and the local models are read, and how the tree classifier compares.

The example is the script examples/book/ch07_classification.py of the repository; the [example gallery of the documentation](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch07_classification.html) shows it with its outputs and offers it as a notebook.

#### 7.4.1 The data and the number of hinges

The three classes are cut from the level lines of a hinge, so their boundaries are bent. The table fits the additive classifier with zero to five hinges; zero hinges is a plain multinomial logistic regression. One hinge already lifts the accuracy from two thirds to above ninety per cent, because the classes bend along a single line; more hinges add little, and the training and test accuracies stay close, so there is no sign of overfitting.

```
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
    classifiers[k] = hk.[AdditiveHingeClassifier](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html)(
        n_hinges=k, random_state=0
    ).fit(X, y)
    print(
        f"{k:6d}  {classifiers[k].score(X, y):14.3f}  {classifiers[k].score(X_test, y_test):13.3f}"
    )
```

```
hinges  train accuracy  test accuracy
     0           0.692          0.671
     1           0.922          0.921
     2           0.926          0.924
     3           0.926          0.924
     5           0.928          0.926
```

#### 7.4.2 Regularisation

alpha penalises the size of the weights. Up to the default of 0.001 it has no visible effect on these data. A value of 0.01 already flattens the scores: the accuracy falls a little and the log-loss, which rewards honest probabilities, rises by half. At 0.1 the hinges are suppressed and the classifier is back at the accuracy of the logistic regression. The penalty should therefore be raised only when the training and test accuracies diverge.

```
from sklearn.metrics import log_loss

print("alpha    test accuracy  test log-loss")
for alpha in (1e-6, 1e-4, 1e-2, 1e-1, 1.0):
    clf = hk.[AdditiveHingeClassifier](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html)(
        n_hinges=3, alpha=alpha, random_state=0
    ).fit(X, y)
    print(
        f"{alpha:7.0e}  {clf.score(X_test, y_test):13.3f}  "
        f"{log_loss(y_test, clf.predict_proba(X_test)):13.3f}"
    )
```

```
alpha    test accuracy  test log-loss
  1e-06          0.924          0.177
  1e-04          0.925          0.178
  1e-02          0.915          0.275
  1e-01          0.673          0.741
  1e+00          0.645          0.968
```

#### 7.4.3 Probabilities and local log-odds

For two points, one deep inside a class and one near a boundary, the listing prints the class probabilities, the pattern of active hinges, and the local model. Within a region the scores are linear, so the difference of two rows of the local coefficients is the change of the log-odds between two classes per unit of each input: it says which input speaks for which class at that point.

```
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
```

```
point [ 1.2 -0.8]: probabilities [0.99 0.01 0.  ], active hinges [0 1 1]
   log-odds of class 2 against class 0 per unit of (x1, x2): [17.51 19.25]
point [0.1 0.4]: probabilities [0.83 0.17 0.  ], active hinges [0 1 0]
   log-odds of class 2 against class 0 per unit of (x1, x2): [-18.77   9.65]
```

```
import matplotlib.pyplot as plt

from hingekit import plotting

with plotting.[style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html)():
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 3.2), layout="constrained"
    )
    plotting.[plot_decision_regions_2d](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_decision_regions_2d.html)(logistic, X, y, ax=axes[0])
    axes[0].set_title("Logistic regression", fontsize=9)
    plotting.[plot_decision_regions_2d](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_decision_regions_2d.html)(clf, X, y, ax=axes[1])
    axes[1].set_title("Three hinges", fontsize=9)
    axes[0].get_legend().remove()
```

![Figure 7.2](https://complexsystemsintelligence.github.io/hingekit/book/figures/worked_ch07_1.png)

Figure 7.2. Decision regions of the logistic regression and of the additive classifier with three hinges. The dots are the training samples.

#### 7.4.4 The tree classifier and a cross-validated comparison

[HingeTreeClassifier](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.HingeTreeClassifier.html) divides the space by a hinge tree fitted to the class labels and fits a logistic model in every leaf. The comparison is by five-fold cross-validation on the training data. The tree classifier needs depth two here: with a single split its two leaves still contain a bent boundary each. At depth two it is close to the additive classifier, and both are far ahead of the logistic regression and ahead of a conventional decision tree with sixteen leaves, which has to approximate the oblique boundaries by steps. The printout shows the root of the tree classifier with the class counts of its leaves.

```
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
        hk.[HingeTreeClassifier](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.HingeTreeClassifier.html)(max_depth=1, random_state=0),
    ),
    (
        "hinge tree classifier, depth 2",
        hk.[HingeTreeClassifier](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.HingeTreeClassifier.html)(max_depth=2, random_state=0),
    ),
    (
        "additive classifier, 3 hinges",
        hk.[AdditiveHingeClassifier](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html)(3, random_state=0),
    ),
):
    scores = cross_val_score(model, X, y, cv=5)
    print(f"{label:32s}  {scores.mean():.3f} ({scores.std():.3f})")
tree_clf = hk.[HingeTreeClassifier](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.HingeTreeClassifier.html)(max_depth=1, random_state=0).fit(X, y)
print(
    "\n" + "\n".join(tree_clf.describe(["x1", "x2"]).splitlines()[:6])
)
```

```
classifier                        CV accuracy (std)
logistic regression               0.683 (0.027)
decision tree, depth 4            0.836 (0.030)
hinge tree classifier, depth 1    0.689 (0.014)
hinge tree classifier, depth 2    0.909 (0.021)
additive classifier, 3 hinges     0.918 (0.015)

node 0 [0: 300, 1: 300, 2: 300]: if -0.157*x1 +0.351*x2 -0.202 >= 0
    leaf 1 [0: 2, 1: 94, 2: 218] -> logistic model
else
    leaf 2 [0: 298, 1: 206, 2: 82] -> logistic model
```
