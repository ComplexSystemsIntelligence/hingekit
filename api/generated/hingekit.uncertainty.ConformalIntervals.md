> Prediction intervals of a fitted model by split conformal prediction. The absolute residuals of a calibration set that the model has not seen give the half-width of the interval.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html

# hingekit.uncertainty.ConformalIntervals

classhingekit.uncertainty.ConformalIntervals(*model*, ***, *alpha=0.1*, *by_region=True*, *min_region=30*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/uncertainty.html#ConformalIntervals)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Prediction intervals of a fitted model by split conformal prediction.

The absolute residuals of a calibration set that the model has not seen give the half-width of the interval. With `by_region=True` every linear region with at least `min_region` calibration samples gets its own half-width, so the intervals are wide where the model is poor and narrow where it is good; the other regions use the half-width of all data.

For exchangeable data the interval contains a new observation with probability at least `1-alpha`, overall or, with `by_region`, within every region that was calibrated on its own.

Parameters:

**model**fitted estimator with `predict`

**alpha**float, default=0.1

Miscoverage level; `0.1` asks for 90 % intervals.

**by_region**bool, default=True

**min_region**int, default=30

Attributes:

**width_**float

Half-width from all calibration data.

**region_width_**dict

Half-width of every region calibrated on its own.

coverage(*X*, *y*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/uncertainty.html#ConformalIntervals.coverage)

Share of the observations `y` that fall inside their intervals.

fit(*X_cal*, *y_cal*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/uncertainty.html#ConformalIntervals.fit)

Calibrate on data that was not used to fit the model.

predict(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/uncertainty.html#ConformalIntervals.predict)

Return `(prediction,lower,upper)`.

widths(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/uncertainty.html#ConformalIntervals.widths)

Half-width of the interval at every row of `X`.

In the book

Explained in [Chapter 11, How far to trust a prediction](https://complexsystemsintelligence.github.io/hingekit/book/11-how-far-to-trust-a.html). Worked examples with parameter studies: [Intervals and error monitoring on a process model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch11_trust.html#sphx-glr-auto-examples-book-ch11-trust-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use ConformalIntervals

!

[How far to trust a prediction: intervals by region and monitoring of the error](https://complexsystemsintelligence.github.io/hingekit/auto_examples/12_uncertainty.html)

How far to trust a prediction: intervals by region and monitoring of the error

!

[Intervals and error monitoring on a process model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch11_trust.html)

Intervals and error monitoring on a process model
