> Interactive-or (i-or) of two membership degrees. The operator is commutative and associative on the open unit interval and satisfies σ(u) ast σ(v) = σ(u + v) for the logistic function σ, which is what lets a multivariate sigmoid…

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.interactive_or.html

# hingekit.fuzzy.interactive_or

hingekit.fuzzy.interactive_or(*a*, *b*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/fuzzy.html#interactive_or)

Interactive-or (i-or) of two membership degrees.

$$
a \ast b = \frac{ab}{(1-a)(1-b) + ab}
$$

The operator is commutative and associative on the open unit interval and satisfies $\sigma(u) \ast \sigma(v) = \sigma(u + v)$ for the logistic function $\sigma$, which is what lets a multivariate sigmoid neuron be written as a rule with univariate antecedents (Benítez et al., 1997).

The undefined corner cases `(0,1)` and `(1,0)` return `0.5`, the neutral element of the operator.

In the book

Explained in [Chapter 9, The model as a fuzzy rule base](https://complexsystemsintelligence.github.io/hingekit/book/09-the-model-as-a-fuzzy.html). Worked examples with parameter studies: [From a hinge tree to a rule base and a tree without jumps](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch09_fuzzy.html#sphx-glr-auto-examples-book-ch09-fuzzy-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use interactive_or

!

[From a hinge tree to a rule base and a tree without jumps](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch09_fuzzy.html)

From a hinge tree to a rule base and a tree without jumps
