> Share of the samples per region: reference data against new data. report is the result of hingekit.mlops.DriftMonitor.check(). Regions are ordered by their share in the reference data;

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_drift.html

# hingekit.plotting.plot_drift

hingekit.plotting.plot_drift(*report*, *ax=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/plotting.html#plot_drift)

Share of the samples per region: reference data against new data.

`report` is the result of [`hingekit.mlops.DriftMonitor.check()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.DriftMonitor.html#hingekit.mlops.DriftMonitor.check). Regions are ordered by their share in the reference data; the last bar collects the new samples that fall in regions the reference data never visited.

In the book

Explained in [Chapter 12, From a fitted model to a model in use](https://complexsystemsintelligence.github.io/hingekit/book/12-from-a-fitted-model-to.html). Worked examples with parameter studies: [A model in use: file, card, export, optimisation, monitoring and updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html#sphx-glr-auto-examples-book-ch12-use-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use plot_drift

!

[A model in use: file, card, export, optimisation, monitoring and updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html)

A model in use: file, card, export, optimisation, monitoring and updating
