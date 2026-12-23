> Watch how new data fill the regions of a piecewise-linear model. The regions of a hinge model are a partition of the input space that was fitted to the training data: where the process changes its behaviour, there is a boundary.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.DriftMonitor.html

# hingekit.mlops.DriftMonitor

classhingekit.mlops.DriftMonitor(*model*, ***, *psi_threshold=0.25*, *margin=0.05*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/mlops.html#DriftMonitor)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Watch how new data fill the regions of a piecewise-linear model.

The regions of a hinge model are a partition of the input space that was fitted to the training data: where the process changes its behaviour, there is a boundary. The share of samples per region is therefore a compact description of the operating conditions, and it is compared here between the reference (training) data and new data.

Parameters:

**model**fitted hinge model

**psi_threshold**float, default=0.25

Population stability index above which the occupancy of the regions counts as changed (0.1 and 0.25 are the customary levels for “some” and “marked” change).

**margin**float, default=0.05

Fraction of the range of an input by which a new value may lie outside the reference range before it counts as extrapolation.

Attributes:

**regions_**ndarray of str

Labels of the regions the reference data visit.

**reference_share_**ndarray

Share of the reference samples in each of them.

**low_, high_**ndarray

Range of every input in the reference data.

check(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/mlops.html#DriftMonitor.check)

Compare new data with the reference.

Returns:

dict with

- `psi`: population stability index of the region occupancy,

- `reference_share`, `new_share`: share per region, with a last

entry for the regions the reference never visited,

- `unseen_share`: share of new samples in such regions,

- `out_of_range_share`: share of new samples outside the reference

range, and `out_of_range_by_feature`,

- `drift`: whether `psi` exceeds the threshold,

- `extrapolation_share`: share of samples flagged by

[`extrapolation()`].

extrapolation(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/mlops.html#DriftMonitor.extrapolation)

Boolean mask of the samples the model has no data for.

A sample extrapolates if an input lies outside the reference range (by more than the margin) or if it falls in a region that no reference sample visited.

fit(*X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/mlops.html#DriftMonitor.fit)

Record how the reference data `X` fill the regions.

In the book

Explained in [Chapter 12, From a fitted model to a model in use](https://complexsystemsintelligence.github.io/hingekit/book/12-from-a-fitted-model-to.html); also used in [Chapter 11](https://complexsystemsintelligence.github.io/hingekit/book/11-how-far-to-trust-a.html). Worked examples with parameter studies: [A model in use: file, card, export, optimisation, monitoring and updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html#sphx-glr-auto-examples-book-ch12-use-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use DriftMonitor

!

[A model in use: file, ONNX, optimisation, drift monitoring and recursive updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/09_deployment.html)

A model in use: file, ONNX, optimisation, drift monitoring and recursive updating

!

[A model in use: file, card, export, optimisation, monitoring and updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html)

A model in use: file, card, export, optimisation, monitoring and updating
