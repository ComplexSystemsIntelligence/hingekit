> Hinge models that divide the work: EHH networks, PARC and shared hinges. EHHRegressor: the efficient hinging hyperplanes network of Xu, Tao, Li, Xi, Suykens and Wang (2020).

Source: https://complexsystemsintelligence.github.io/hingekit/api/lattice.html

# EHH, PARC and shared hinges

Hinge models that divide the work: EHH networks, PARC and shared hinges.

- [`EHHRegressor`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.EHHRegressor.html#hingekit.lattice.EHHRegressor): the efficient hinging hyperplanes network of Xu, Tao, Li, Xi, Suykens and Wang (2020). One-input hinges are the source nodes, minima of source nodes of different inputs are the intermediate nodes, and the output is a sparse linear combination chosen by the Lasso.

- [`PARCRegressor`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.PARCRegressor.html#hingekit.lattice.PARCRegressor): piecewise affine regression and classification of Bemporad (2023). Samples are clustered, a linear model is fitted in every cluster, and the clusters are separated by a piecewise-linear function, the maximum of as many planes as there are clusters.

- [`MultiOutputHingeRegressor`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.MultiOutputHingeRegressor.html#hingekit.lattice.MultiOutputHingeRegressor): a sum of hinges whose hinges are shared by several outputs.

The EHH network, PARC and the multi-output model with shared hinges.

## Classes

| [`EHHRegressor`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.EHHRegressor.html#hingekit.lattice.EHHRegressor)([n_knots, n_intermediate, ...]) | Efficient hinging hyperplanes network with Lasso selection of its nodes. |
|---|---|
| [`MultiOutputHingeRegressor`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.MultiOutputHingeRegressor.html#hingekit.lattice.MultiOutputHingeRegressor)([n_hinges, ...]) | A sum of hinges for several outputs that share the hinges. |
| [`PARCRegressor`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.PARCRegressor.html#hingekit.lattice.PARCRegressor)([n_regions, sigma, alpha, ...]) | Piecewise affine regression with a piecewise-linear partition (PARC). |
