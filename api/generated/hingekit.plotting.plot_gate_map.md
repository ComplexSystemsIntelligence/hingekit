> Scatter plot of the map returned by FuzzyHingeModel.gate_map. Gates that fall on the same spot are drawn as rings around one another and their labels are stacked.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_gate_map.html

# hingekit.plotting.plot_gate_map

hingekit.plotting.plot_gate_map(*coords*, *labels=None*, *ax=None*, ***, *share=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/plotting.html#plot_gate_map)

Scatter plot of the map returned by `FuzzyHingeModel.gate_map`.

Gates that fall on the same spot are drawn as rings around one another and their labels are stacked. `share`, the second value of `gate_map`, is written under the map: it says how much of the structure two axes keep, and so how far the map can be trusted.

In the book

Explained in [Chapter 9, The model as a fuzzy rule base](https://complexsystemsintelligence.github.io/hingekit/book/09-the-model-as-a-fuzzy.html). Worked examples with parameter studies: [From a hinge tree to a rule base and a tree without jumps](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch09_fuzzy.html#sphx-glr-auto-examples-book-ch09-fuzzy-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use plot_gate_map

!

[From a hinge tree to a rule base and a tree without jumps](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch09_fuzzy.html)

From a hinge tree to a rule base and a tree without jumps
