> Half-width of the confidence band of the local linear model at X. Within a region the model is a linear regression on the training samples of that region.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.local_confidence_band.html

# hingekit.uncertainty.local_confidence_band

hingekit.uncertainty.local_confidence_band(*model*, *X_train*, *y_train*, *X*, ***, *level=0.95*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/uncertainty.html#local_confidence_band)

Half-width of the confidence band of the local linear model at `X`.

Within a region the model is a linear regression on the training samples of that region. With the residual variance `s^2` of the region and its extended regressors `X_e`, the mean prediction at `x` has the standard error `ssqrt(x_e^T(X_e^TX_e)^-1x_e)`, and the band is that times the Student quantile. The band treats the hinges as fixed, so it describes the uncertainty of the local planes and not that of the region boundaries.

Returns:

ndarray of shape (n_samples,)

`nan` where the region of the row holds fewer training samples than two more than the number of parameters of a plane.

In the book

Explained in [Chapter 11, How far to trust a prediction](https://complexsystemsintelligence.github.io/hingekit/book/11-how-far-to-trust-a.html). Worked examples with parameter studies: [Intervals and error monitoring on a process model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch11_trust.html#sphx-glr-auto-examples-book-ch11-trust-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use local_confidence_band

!

[How far to trust a prediction: intervals by region and monitoring of the error](https://complexsystemsintelligence.github.io/hingekit/auto_examples/12_uncertainty.html)

How far to trust a prediction: intervals by region and monitoring of the error

!

[Intervals and error monitoring on a process model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch11_trust.html)

Intervals and error monitoring on a process model
