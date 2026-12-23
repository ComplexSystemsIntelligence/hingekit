> Reading, ranking and simplifying hinge models. The tools that were developed for making neural networks and support vector models readable (Kenesei, Feil and Abonyi 2009;

Source: https://complexsystemsintelligence.github.io/hingekit/api/interpret.html

# Interpretation

Reading, ranking and simplifying hinge models.

The tools that were developed for making neural networks and support vector models readable (Kenesei, Feil and Abonyi 2009; Kenesei and Abonyi 2012) rest on three operations: rank the units by what they contribute, with orthogonal least squares; measure how similar two units are; merge or remove the ones that are not needed. None of the three depends on the unit being a sigmoid or a Gaussian. Here they are applied to hinges.

- [`rank_hinges()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.rank_hinges.html#hingekit.interpret.rank_hinges) orders the hinges of a sum by their error reduction ratio.

- [`prune_hinges()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.prune_hinges.html#hingekit.interpret.prune_hinges) keeps the best ones and re-estimates the rest of the model.

- [`hinge_similarity()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.hinge_similarity.html#hingekit.interpret.hinge_similarity) and [`merge_hinges()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.merge_hinges.html#hingekit.interpret.merge_hinges) find and join hinges that switch on for the same samples.

- [`feature_importance()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.feature_importance.html#hingekit.interpret.feature_importance) and [`local_sensitivity()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.local_sensitivity.html#hingekit.interpret.local_sensitivity) summarise the local linear models of any estimator of the package.

Ranking, pruning and merging of hinges; sensitivities and importances.

## Functions

| [`describe_additive`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.describe_additive.html#hingekit.interpret.describe_additive)(model[, feature_names, digits]) | A sum of hinges as text: the plane, then one line per hinge. |
|---|---|
| [`feature_importance`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.feature_importance.html#hingekit.interpret.feature_importance)(model, X) | Importance of every input, from the local linear models. |
| [`hinge_similarity`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.hinge_similarity.html#hingekit.interpret.hinge_similarity)(model, X) | How alike the hinges of a model split the data, shape `(n_hinges,n_hinges)`. |
| [`local_sensitivity`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.local_sensitivity.html#hingekit.interpret.local_sensitivity)(model, X) | Summary of the local coefficients of a model over the samples `X`. |
| [`merge_hinges`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.merge_hinges.html#hingekit.interpret.merge_hinges)(model, X, y, *[, threshold]) | Join hinges that make nearly the same split. |
| [`prune_hinges`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.prune_hinges.html#hingekit.interpret.prune_hinges)(model, X, y, *[, n_keep, min_ratio]) | Keep the most important hinges and re-estimate the amplitudes. |
| [`rank_hinges`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.rank_hinges.html#hingekit.interpret.rank_hinges)(model, X, y) | Rank the hinges of a sum of hinges by their error reduction ratio. |
