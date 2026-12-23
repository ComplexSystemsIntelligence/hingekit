> Set-theoretic similarity of two fuzzy sets sampled on a common grid. Returns 1 for identical sets and 0 for sets with disjoint support. Explained in Chapter 9, The model as a fuzzy rule base.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.jaccard_similarity.html

# hingekit.fuzzy.jaccard_similarity

hingekit.fuzzy.jaccard_similarity(*a*, *b*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/fuzzy.html#jaccard_similarity)

Set-theoretic similarity of two fuzzy sets sampled on a common grid.

$$
S(A, B) = \frac{|A \cap B|}{|A \cup B|}
= \frac{\sum_k \min(a_k, b_k)}{\sum_k \max(a_k, b_k)}
$$

Returns 1 for identical sets and 0 for sets with disjoint support.

In the book

Explained in [Chapter 9, The model as a fuzzy rule base](https://complexsystemsintelligence.github.io/hingekit/book/09-the-model-as-a-fuzzy.html). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).
