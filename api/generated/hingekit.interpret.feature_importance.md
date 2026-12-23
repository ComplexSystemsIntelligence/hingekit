> Importance of every input, from the local linear models. The local coefficient of an input, times the spread of the input, is the change of the output that a typical change of the input causes there.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.feature_importance.html

# hingekit.interpret.feature_importance

hingekit.interpret.feature_importance(*model*, *X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/interpret.html#feature_importance)

Importance of every input, from the local linear models.

The local coefficient of an input, times the spread of the input, is the change of the output that a typical change of the input causes there. The importance is the root mean square of that quantity over the samples, scaled to sum to 1.

In the book

Explained in [Chapter 8, Reading and questioning a fitted model](https://complexsystemsintelligence.github.io/hingekit/book/08-reading-and-questioning-a-fitted.html); also used in [Chapter 7](https://complexsystemsintelligence.github.io/hingekit/book/07-classification-with-hinges.html). Worked examples with parameter studies: [Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html#sphx-glr-auto-examples-book-ch08-reading-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use feature_importance

!

[Classification with hinges: a bent class boundary, and what the model says about it](https://complexsystemsintelligence.github.io/hingekit/auto_examples/07_classification.html)

Classification with hinges: a bent class boundary, and what the model says about it

!

[Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html)

Questioning a fitted model: regions, exact answers and the hinges that matter
