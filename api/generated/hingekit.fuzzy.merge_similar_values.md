> Merge values that lie within max_distance of each other. The closest pair of distinct values is replaced by its count-weighted mean, repeatedly, until every remaining pair is further apart than max_distance.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.merge_similar_values.html

# hingekit.fuzzy.merge_similar_values

hingekit.fuzzy.merge_similar_values(*values*, *max_distance*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/fuzzy.html#merge_similar_values)

Merge values that lie within `max_distance` of each other.

The closest pair of distinct values is replaced by its count-weighted mean, repeatedly, until every remaining pair is further apart than `max_distance`. The result has the shape of `values` with each entry replaced by the representative of its group.

This is the rule-base simplification step for fuzzy sets that share a width: two Gaussian sets with equal `sigma` are similar exactly when their centers are close.

In the book

Explained in [Chapter 9, The model as a fuzzy rule base](https://complexsystemsintelligence.github.io/hingekit/book/09-the-model-as-a-fuzzy.html). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).
