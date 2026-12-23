> Fuzzy-set building blocks: membership functions, the i-or operator, similarity. These are the pieces the rule-base methods share.

Source: https://complexsystemsintelligence.github.io/hingekit/api/fuzzy.html

# Fuzzy view

Fuzzy-set building blocks: membership functions, the i-or operator, similarity.

These are the pieces the rule-base methods share. A hidden sigmoid neuron decomposes into univariate sigmoid membership functions joined by the *interactive-or* operator; a Gaussian-kernel support vector decomposes into univariate Gaussian membership functions joined by the product.

Rules, membership functions, the soft tree and the map of hinges.

## Classes

| [`FuzzyHingeModel`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html#hingekit.fuzzy.FuzzyHingeModel)(kind, gates, consequents, ...) | A hinge model read, and softened, as a Takagi-Sugeno fuzzy model. |
|---|---|

## Functions

| [`gaussian_membership`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.gaussian_membership.html#hingekit.fuzzy.gaussian_membership)(x, center, sigma) | Gaussian membership function $\mu(x) = \exp(-(x-z)^2 / (2\sigma^2))$. |
|---|---|
| [`gaussian_similarity`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.gaussian_similarity.html#hingekit.fuzzy.gaussian_similarity)(center_a, sigma_a, ...) | Distance-based similarity of two Gaussian fuzzy sets (Jin, 2000). |
| [`interactive_or`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.interactive_or.html#hingekit.fuzzy.interactive_or)(a, b) | Interactive-or (i-or) of two membership degrees. |
| [`interactive_or_reduce`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.interactive_or_reduce.html#hingekit.fuzzy.interactive_or_reduce)(values[, axis]) | Apply [`interactive_or()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.interactive_or.html#hingekit.fuzzy.interactive_or) along `axis`. |
| [`jaccard_similarity`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.jaccard_similarity.html#hingekit.fuzzy.jaccard_similarity)(a, b) | Set-theoretic similarity of two fuzzy sets sampled on a common grid. |
| [`merge_similar_values`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.merge_similar_values.html#hingekit.fuzzy.merge_similar_values)(values, max_distance) | Merge values that lie within `max_distance` of each other. |
| [`sigmoid_membership`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.sigmoid_membership.html#hingekit.fuzzy.sigmoid_membership)(x, weight, bias) | Logistic membership function $\mu(x) = 1 / (1 + e^{-(w x + b)})$. |
