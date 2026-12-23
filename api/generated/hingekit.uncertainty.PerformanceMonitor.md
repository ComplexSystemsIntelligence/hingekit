> Watch the prediction error of a model in use, region by region. DriftMonitor watches the inputs and needs no labels. When the true outputs arrive, this monitor answers the next question: has the model become worse, and where?

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.PerformanceMonitor.html

# hingekit.uncertainty.PerformanceMonitor

classhingekit.uncertainty.PerformanceMonitor(*model*, ***, *ratio_threshold=1.5*, *delta=0.5*, *threshold=25.0*, *min_region=20*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/uncertainty.html#PerformanceMonitor)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Watch the prediction error of a model in use, region by region.

[`DriftMonitor`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.DriftMonitor.html#hingekit.mlops.DriftMonitor) watches the inputs and needs no labels. When the true outputs arrive, this monitor answers the next question: has the model become worse, and where?

Parameters:

**model**fitted estimator

**ratio_threshold**float, default=1.5

A region is flagged when its RMSE on new data exceeds this multiple of its reference RMSE.

**delta, threshold**float

Tolerance and alarm level of the Page-Hinkley test on the stream of absolute errors, both in units of the reference standard deviation of the absolute error.

**min_region**int, default=20

Regions with fewer new samples are reported but not flagged.

Attributes:

**reference_rmse_**float

**region_rmse_**dict

check(*X*, *y*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/uncertainty.html#PerformanceMonitor.check)

Compare a batch of new labelled data with the reference, region by region.

fit(*X*, *y*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/uncertainty.html#PerformanceMonitor.fit)

Store the reference errors, ideally from held-out data.

reset()[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/uncertainty.html#PerformanceMonitor.reset)

Restart the Page-Hinkley statistic, for example after a model update.

update(*X*, *y*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/uncertainty.html#PerformanceMonitor.update)

Feed new labelled samples to the Page-Hinkley test; return the alarm state.

In the book

Explained in [Chapter 11, How far to trust a prediction](https://complexsystemsintelligence.github.io/hingekit/book/11-how-far-to-trust-a.html); also used in [Chapter 12](https://complexsystemsintelligence.github.io/hingekit/book/12-from-a-fitted-model-to.html). Worked examples with parameter studies: [Intervals and error monitoring on a process model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch11_trust.html#sphx-glr-auto-examples-book-ch11-trust-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use PerformanceMonitor

!

[How far to trust a prediction: intervals by region and monitoring of the error](https://complexsystemsintelligence.github.io/hingekit/auto_examples/12_uncertainty.html)

How far to trust a prediction: intervals by region and monitoring of the error

!

[Intervals and error monitoring on a process model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch11_trust.html)

Intervals and error monitoring on a process model
