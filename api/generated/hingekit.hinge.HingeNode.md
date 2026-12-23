> One node of a HingingHyperplaneTree. The node model is a hinge. In an internal node the hinge also defines the split: samples for which plane 1 is active go to left, the others to right.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeNode.html

# hingekit.hinge.HingeNode

classhingekit.hinge.HingeNode(*node_id*, *depth*, *n_samples*, *hinge*, *sse*, *rmse*, *condition*, *n_iter=0*, *left=None*, *right=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/hinge.html#HingeNode)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One node of a [`HingingHyperplaneTree`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html#hingekit.hinge.HingingHyperplaneTree).

The node model is a hinge. In an internal node the hinge also defines the split: samples for which plane 1 is active go to `left`, the others to `right`.

In the book

Described in Appendix A of the [book](https://complexsystemsintelligence.github.io/hingekit/book/index.html). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).
