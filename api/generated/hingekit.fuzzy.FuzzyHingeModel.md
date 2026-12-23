> A hinge model read, and softened, as a Takagi-Sugeno fuzzy model. A hinge switches between two planes along a hyperplane d @ x_e = 0. Replace the switch by a sigmoid of the distance to that hyperplane,

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html

# hingekit.fuzzy.FuzzyHingeModel

classhingekit.fuzzy.FuzzyHingeModel(*kind*, *gates*, *consequents*, *paths*, *linear*, *reference*, *sharpness=50.0*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/fuzzy.html#FuzzyHingeModel)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A hinge model read, and softened, as a Takagi-Sugeno fuzzy model.

A hinge switches between two planes along a hyperplane `d@x_e=0`. Replace the switch by a sigmoid of the distance to that hyperplane,

$$
\mu(x) = \sigma(\beta \, d^T x_e / s),
$$

and the hinge becomes two fuzzy rules, “IF x is on the positive side THEN plane 1” and “IF x is on the negative side THEN plane 2”, with memberships $\mu$ and $1 - \mu$. For large sharpness $\beta$ the rules reproduce the hinge; a finite value blends the two planes near the hyperplane.

Three things follow, each of which carries a technique from sigmoid networks and kernel models over to hinge models.

- **Univariate fuzzy sets.** With the interactive-or operator `*` of Benítez, Castro and Requena (1997), $\sigma(u + v) = \sigma(u) *
\sigma(v)$, the oblique condition factorises into one sigmoid set per input: “x1 is high * x2 is low”. The centres of the sets are chosen as a point *on* the hinge, the one closest to the centre of the data, so every set reads “above (or below) the value the hinge passes through”.

- **A continuous tree.** A tree of hinges is a hierarchical rule base: the membership of a leaf piece is the product of the memberships along its path. With finite sharpness the model no longer jumps at the splits, and the sharpness can be estimated from data ([`fit_sharpness()`]).

- **A map of the gates.** Two gates are compared by the Jaccard index of their fuzzy sets, and the gates are placed on a plane by multidimensional scaling ([`gate_map()`]).

Build it with [`from_tree()`] or [`from_additive()`].

Attributes:

**gates**ndarray of shape (n_gates, n_features + 1)

Hyperplanes `d`; the positive side is `d@x_e>=0`.

**scales**ndarray of shape (n_gates,)

Spread of `d@x_e` over the reference data; distances are divided by it, which makes the sharpness a number without unit.

**sharpness**float

fit_sharpness(*X*, *y*, *bounds=(0.5,500.0)*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/fuzzy.html#FuzzyHingeModel.fit_sharpness)

Choose the sharpness that minimises the squared error on `(X,y)`.

A value at the upper bound says that the crisp model is the better one for these data; a moderate value says that blending the local models across the splits helps.

classmethodfrom_additive(*model*, *X*, *sharpness=50.0*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/fuzzy.html#FuzzyHingeModel.from_additive)

Rule base of a sum of hinges: one gate and one rule per hinge.

Rule `k` reads “IF x is on the active side of hinge k THEN add the plane `w_k`”; the linear part of the model holds everywhere.

classmethodfrom_tree(*tree*, *X*, *sharpness=50.0*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/fuzzy.html#FuzzyHingeModel.from_tree)

Rule base of a `HingingHyperplaneTree`.

One gate per hinge of the tree and one rule per linear piece.

gate_map(*X*, *n_components=2*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/fuzzy.html#FuzzyHingeModel.gate_map)

Coordinates that place similar gates close together.

Returns the coordinates and the share of the structure of the similarity matrix that the axes keep (see `hingekit._utils.classical_mds()`).

gate_memberships(*X*, *sharpness=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/fuzzy.html#FuzzyHingeModel.gate_memberships)

Membership of every sample in the positive side of every gate.

gate_similarity(*X*, *sharpness=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/fuzzy.html#FuzzyHingeModel.gate_similarity)

Jaccard similarity of the gates as fuzzy sets over the samples `X`.

A gate and its mirror image make the same split, so each pair is compared both ways and the larger value is kept.

local_models(*X*, *sharpness=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/fuzzy.html#FuzzyHingeModel.local_models)

The blend of the consequents at each sample.

This is the linear parameter-varying reading of a fuzzy model: the local model is the membership-weighted mean of the planes, and `predict` evaluates it at the sample.

predict(*X*, *sharpness=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/fuzzy.html#FuzzyHingeModel.predict)

Output of the rule base.

refit_consequents(*X*, *y*, *ridge=1e-08*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/fuzzy.html#FuzzyHingeModel.refit_consequents)

Re-estimate the planes of the rules for the current sharpness.

With the memberships fixed the model is linear in the consequents, and they are estimated together by least squares, as in a Takagi-Sugeno model.

rule_memberships(*X*, *sharpness=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/fuzzy.html#FuzzyHingeModel.rule_memberships)

Degree to which every rule applies, shape `(n_samples,n_rules)`.

For a tree the degrees of the rules sum to one at every sample.

rules(*feature_names=None*, ***, *min_relevance=0.1*, *digits=3*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/fuzzy.html#FuzzyHingeModel.rules)

The rule base as text.

An oblique gate is written through its univariate sets, joined by `*` (the interactive-or); inputs with a relevance below `min_relevance` are left out of the text, not out of the model.

set_memberships(*gate*, *X*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/fuzzy.html#FuzzyHingeModel.set_memberships)

Membership of the samples in the univariate sets of a gate, `(n,n_features)`.

univariate_sets(*gate*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/fuzzy.html#FuzzyHingeModel.univariate_sets)

The fuzzy sets, one per input, that a gate factorises into.

The gate `d@x_e` is rewritten as `sum_id_i(x_i-p_i)`, where `p` is the point of the hinge closest to the centre of the data. Input `i` then contributes the set `sigma(betad_i(x_i-p_i)/s)`, and the membership of the gate is the interactive-or of the sets. Each record holds the input, the centre `p_i`, whether the set means “high” or “low”, its slope and its relevance: the share of the input in the spread of the gate.

In the book

Explained in [Chapter 9, The model as a fuzzy rule base](https://complexsystemsintelligence.github.io/hingekit/book/09-the-model-as-a-fuzzy.html). Worked examples with parameter studies: [From a hinge tree to a rule base and a tree without jumps](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch09_fuzzy.html#sphx-glr-auto-examples-book-ch09-fuzzy-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use FuzzyHingeModel

!

[Reading a hinge model: regions, exact checks, ranking, merging, and fuzzy rules](https://complexsystemsintelligence.github.io/hingekit/auto_examples/08_reading_the_model.html)

Reading a hinge model: regions, exact checks, ranking, merging, and fuzzy rules

!

[From a hinge tree to a rule base and a tree without jumps](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch09_fuzzy.html)

From a hinge tree to a rule base and a tree without jumps
