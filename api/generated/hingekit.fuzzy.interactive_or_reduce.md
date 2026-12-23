> Apply interactive_or() along axis. Computed as the logistic function of the summed logits, which is the same quantity and accurate for memberships close to 0.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.interactive_or_reduce.html

# hingekit.fuzzy.interactive_or_reduce

hingekit.fuzzy.interactive_or_reduce(*values*, *axis=-1*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/fuzzy.html#interactive_or_reduce)

Apply [`interactive_or()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.interactive_or.html#hingekit.fuzzy.interactive_or) along `axis`.

Computed as the logistic function of the summed logits, which is the same quantity and accurate for memberships close to 0.

A membership within rounding error of 1 has lost its logit: 1 - 1e-18 is stored as exactly 1. Values are therefore clipped below 1, and the result is not exact once a membership saturates there (a logit above about 36). To combine saturated sigmoids exactly, add their arguments and apply the sigmoid once, as `NeuralRuleBase.firing_strengths` does.

In the book

Explained in [Chapter 9, The model as a fuzzy rule base](https://complexsystemsintelligence.github.io/hingekit/book/09-the-model-as-a-fuzzy.html). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).
