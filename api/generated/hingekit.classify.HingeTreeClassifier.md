> Tree with hinge splits and a logistic regression in every leaf. At a node the indicator of the node’s most frequent class is modelled by a hinge (hingekit.fit_hinge()).

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.HingeTreeClassifier.html

# hingekit.classify.HingeTreeClassifier

classhingekit.classify.HingeTreeClassifier(*max_depth=2*, ***, *min_samples_leaf=None*, *C=1.0*, *n_init=3*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/classify.html#HingeTreeClassifier)

Bases: [`ClassifierMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.ClassifierMixin.html#sklearn.base.ClassifierMixin), [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

Tree with hinge splits and a logistic regression in every leaf.

At a node the indicator of the node’s most frequent class is modelled by a hinge (`hingekit.fit_hinge()`). The hinge lies where the share of that class changes its trend, and it splits the node into two regions. A split is kept if it lowers the weighted Gini impurity or the children can be told apart better by their own logistic models. Every leaf then gets a multinomial logistic regression on its samples.

Parameters:

**max_depth**int, default=2

**min_samples_leaf**int, optional

Defaults to `5*(n_features+1)`.

**C**float, default=1.0

Inverse regularisation strength of the leaf models.

**n_init**int, default=3

Starts of the hinge identification at each node.

**random_state**int, RandomState instance or None, default=None

Attributes:

**classes_**ndarray

**nodes_**list

All nodes in breadth-first order.

**n_leaves_, depth_**int

apply(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/classify.html#HingeTreeClassifier.apply)

Node id of the leaf every sample falls into.

describe(*feature_names=None*, *digits=3*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/classify.html#HingeTreeClassifier.describe)

The splits of the tree and the class counts of its leaves, as text.

fit(*X*, *y*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/classify.html#HingeTreeClassifier.fit)

Grow the tree on `(X,y)`.

local_models(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/classify.html#HingeTreeClassifier.local_models)

The linear class scores that hold at each sample.

Returns `(coef,intercept)` of shapes `(n_samples,n_classes,n_features)` and `(n_samples,n_classes)`: the logistic model of the leaf of the sample. A leaf without a model has zero coefficients and the logarithms of its class shares as intercepts; a class that is absent from a leaf has the intercept `-30`.

predict(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/classify.html#HingeTreeClassifier.predict)

Most probable class of every sample.

predict_proba(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/classify.html#HingeTreeClassifier.predict_proba)

Class probabilities, shape `(n_samples,n_classes)`.

In the book

Explained in [Chapter 7, Classification with hinges](https://complexsystemsintelligence.github.io/hingekit/book/07-classification-with-hinges.html). Worked examples with parameter studies: [A hinge classifier from the first fit to its local log-odds](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch07_classification.html#sphx-glr-auto-examples-book-ch07-classification-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use HingeTreeClassifier

!

[Classification with hinges: a bent class boundary, and what the model says about it](https://complexsystemsintelligence.github.io/hingekit/auto_examples/07_classification.html)

Classification with hinges: a bent class boundary, and what the model says about it

!

[A hinge classifier from the first fit to its local log-odds](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch07_classification.html)

A hinge classifier from the first fit to its local log-odds
