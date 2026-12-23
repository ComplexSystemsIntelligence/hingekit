> Softmax classifier whose scores are sums of hinges. a one-hidden-layer network of rectified linear units with a linear skip connection, trained by L-BFGS on the cross-entropy with an analytic gradient.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html

# hingekit.classify.AdditiveHingeClassifier

classhingekit.classify.AdditiveHingeClassifier(*n_hinges=4*, ***, *alpha=0.001*, *n_restarts=3*, *max_iter=500*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/classify.html#AdditiveHingeClassifier)

Bases: [`ClassifierMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.ClassifierMixin.html#sklearn.base.ClassifierMixin), [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

Softmax classifier whose scores are sums of hinges.

The score of class `c` is

$$
g_c(x) = x_e^T l_c + \sum_{k=1}^{K} v_{ck} \max(0, x_e^T w_k),
$$

a one-hidden-layer network of rectified linear units with a linear skip connection, trained by L-BFGS on the cross-entropy with an analytic gradient. Inside a region in which the same hinges are active, the scores are linear and the model is a multinomial logistic regression.

Parameters:

**n_hinges**int, default=4

**alpha**float, default=1e-3

L2 penalty on the slopes and output weights, in standardised inputs.

**n_restarts**int, default=3

**max_iter**int, default=500

**random_state**int, RandomState instance or None, default=None

Attributes:

**classes_**ndarray

**hinges_**ndarray of shape (n_hinges, n_features + 1)

The hidden units `w_k`, intercept last, in the units of the data.

**signs_**ndarray of shape (n_hinges,)

All +1; present so that the analysis tools treat the hidden layer like that of `AdditiveHingeRegressor`.

**output_weights_**ndarray of shape (n_classes, n_hinges)

**linear_**ndarray of shape (n_classes, n_features + 1)

**loss_**float

Mean cross-entropy on the training data, without the penalty.

active(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/classify.html#AdditiveHingeClassifier.active)

Boolean matrix `(n_samples,n_hinges)`: which hinges are active.

decision_function(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/classify.html#AdditiveHingeClassifier.decision_function)

Class scores, shape `(n_samples,n_classes)`; for two classes the difference of the scores, shape `(n_samples,)`.

fit(*X*, *y*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/classify.html#AdditiveHingeClassifier.fit)

Train on `(X,y)`.

local_models(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/classify.html#AdditiveHingeClassifier.local_models)

The linear scores that hold at each sample.

Returns `(coef,intercept)` of shapes `(n_samples,n_classes,n_features)` and `(n_samples,n_classes)`: the logistic regression that the model is in the region of the sample.

predict(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/classify.html#AdditiveHingeClassifier.predict)

Most probable class of every sample.

predict_proba(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/classify.html#AdditiveHingeClassifier.predict_proba)

Class probabilities, shape `(n_samples,n_classes)`.

In the book

Explained in [Chapter 7, Classification with hinges](https://complexsystemsintelligence.github.io/hingekit/book/07-classification-with-hinges.html). Worked examples with parameter studies: [A hinge classifier from the first fit to its local log-odds](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch07_classification.html#sphx-glr-auto-examples-book-ch07-classification-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use AdditiveHingeClassifier

!

[Classification with hinges: a bent class boundary, and what the model says about it](https://complexsystemsintelligence.github.io/hingekit/auto_examples/07_classification.html)

Classification with hinges: a bent class boundary, and what the model says about it

!

[A hinge classifier from the first fit to its local log-odds](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch07_classification.html)

A hinge classifier from the first fit to its local log-odds
