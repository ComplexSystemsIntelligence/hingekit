> Classification with hinge models. Breiman (1993) already used hinging hyperplanes for classification by regressing on class indicators. Two estimators here follow that idea with a proper probability model on top.

Source: https://complexsystemsintelligence.github.io/hingekit/api/classify.html

# Classification

Classification with hinge models.

Breiman (1993) already used hinging hyperplanes for classification by regressing on class indicators. Two estimators here follow that idea with a proper probability model on top.

- [`AdditiveHingeClassifier`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html#hingekit.classify.AdditiveHingeClassifier): the class scores are sums of hinges over the whole input space, turned into probabilities by the softmax. The decision boundaries are piecewise linear, and inside a region the model is an ordinary multinomial logistic regression that can be read as such.

- [`HingeTreeClassifier`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.HingeTreeClassifier.html#hingekit.classify.HingeTreeClassifier): a hinge splits the data where the class indicator bends, and every leaf holds a logistic regression of its own.

Additive and tree-structured hinge classifiers.

## Classes

| [`AdditiveHingeClassifier`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html#hingekit.classify.AdditiveHingeClassifier)([n_hinges, alpha, ...]) | Softmax classifier whose scores are sums of hinges. |
|---|---|
| [`HingeTreeClassifier`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.HingeTreeClassifier.html#hingekit.classify.HingeTreeClassifier)([max_depth, ...]) | Tree with hinge splits and a logistic regression in every leaf. |
