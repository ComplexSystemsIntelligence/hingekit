# D Parameter reference

> This appendix documents every public class and function of the package: its call with the default values, what it does, where the book explains and uses it, and the meaning of each parameter.

Source: https://complexsystemsintelligence.github.io/hingekit/book/d-parameter-reference.html

## Appendix D
Parameter reference

This appendix documents every public class and function of the package: its call with the default values, what it does, where the book explains and uses it, and the meaning of each parameter. It is generated from the documentation strings of the source, so it describes the version on the title page. The entries are ordered by module, in the order of chapter [B], whose names link here. Every entry ends with a link to its page in the online reference, which adds the full text, the source and the examples of the gallery that use the name.

### D.1 hingekit.hinge

Hinging hyperplane models identified by constrained fuzzy c-regression.

#### HingeFit



```
HingeFit(hinge, membership, sse, condition, n_iter, converged)
```

Result of fit_hinge. Explained in chapter [2]. Worked example: section [2.7]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeFit.html).

Attributes: hinge, membership, sse, condition, n_iter, converged.

#### HingeFunction



```
HingeFunction(theta, kind=’max’)
```

A pair of hyperplanes joined along their intersection. Explained in chapter [2]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeFunction.html).

Attributes: theta, kind.

Methods: active_parameters, first_plane_active, planes.

#### HingeNode



```
HingeNode(node_id, depth, n_samples, hinge, sse, rmse, condition, n_iter=0, left=None,
    right=None)
```

One node of a HingingHyperplaneTree. Described in chapter [A]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeNode.html).

Attributes: is_leaf, left, right.

#### HingingHyperplaneTree



```
HingingHyperplaneTree(max_depth=3, *, growth=’balanced’, max_leaves=None,
    split_criterion=’sse’, min_samples_leaf=None, require_improvement=True, m=2.0,
    max_iter=50, tol=1e-06, n_init=3, init=’gk’, estimation=’local’,
    orientation=’objective’, refine_steps=5, constraints=None, equality_constraints=None,
    method=’fcrm’, random_state=None)
```

Binary regression tree whose nodes are hinging hyperplanes. Explained in chapter [3]; also used in chapter [1], chapter [6], chapter [8], chapter [9]. Worked example: section [3.6], section [6.6], section [8.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| max_depth | Maximum depth of the tree; the root alone is depth 0. A tree of depth d holds at most 2**(d + 1) - 1 hinges. (int; default 3) |
| growth | "balanced" splits every node down to max_depth. "greedy" repeatedly splits the worst-performing leaf until max_leaves leaves exist. ("balanced", "greedy"; default "balanced") |
| max_leaves | Leaf budget for greedy growth. Defaults to 2**max_depth. (int) |
| split_criterion | How greedy growth picks the leaf to split: the largest sum of squared errors, or the largest root mean squared error. ("sse", "rmse"; default "sse") |
| min_samples_leaf | A node is split only if both children receive at least this many samples. Defaults to 4 * (n_features + 1). The hinge of a node is accepted only if each of its two planes is the active one for at least half as many samples, and for no fewer than n_features + 2; otherwise the node gets a single plane. (int) |
| require_improvement | Keep a split only if the two children together have a smaller sum of squared errors than their parent. False splits whenever enough samples are available. (bool; default True) |
| m | Fuzziness exponent of the regression clustering. (float; default 2.0) |
| max_iter | int; default 50 |
| tol | float; default 1e-6 |
| n_init | Number of starts per node. (int; default 3) |
| init | "gk", "random"; default "gk" |
| estimation | How the planes are estimated; see fit_hinge. ("local", "global", "tls"; default "local") |
| orientation | How the orientation of the crossing constraint is chosen; see fit_hinge. ("objective", "error"; default "objective") |
| refine_steps | Crisp hinge-finding steps after the fuzzy clustering; see fit_hinge. 0 switches them off. (int; default 5) |
| constraints | Linear inequality constraints applied to the hinge of every node; see fit_hinge. (tuple (A, b)) |
| equality_constraints | Linear equality constraints applied to the hinge of every node; see fit_hinge. (tuple (A, b)) |
| method | How the hinge of a node is found: by constrained fuzzy c-regression (fit_hinge), or by the damped Newton or the plain hinge-finding algorithm (fit_hinge_classical). Constraints need "fcrm". ("fcrm", "newton", "hfa"; default "fcrm") |
| random_state | int, RandomState instance or None; default None |
|  |
|  |
|  |
|  |

Attributes: tree_, nodes_, leaves_, n_nodes_, n_leaves_, depth_, n_iter_, n_features_in_.

Methods: apply, describe, fit, local_models, node_table, predict.

#### fit_hinge



```
fit_hinge(X, y, *, m=2.0, max_iter=50, tol=1e-06, n_init=3, init=’gk’, estimation=’local’,
    orientation=’objective’, refine_steps=5, min_side=None, constraints=None,
    equality_constraints=None, random_state=None)
```

Identify one hinging hyperplane by constrained fuzzy c-regression. Explained in chapter [2]; also used in chapter [3]. Worked example: section [2.7]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.fit_hinge.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| X | array-like of shape (n_samples, n_features) |
| y | array-like of shape (n_samples,) |
| m | Fuzziness exponent, m > 1. (float; default 2.0) |
| max_iter | Maximum number of alternating-optimisation steps per start. The clustering can need more steps to settle; the crisp steps that follow (refine_steps) finish the work, so a higher limit costs time and was not found to give better or more reproducible trees. (int; default 50) |
| tol | The iteration stops when no membership changes by more than tol. (float; default 1e-6) |
| n_init | Number of starts; the hinge with the smallest squared error is kept. (int; default 3) |
| init | "gk" starts from a two-cluster Gustafson-Kessel partition of the joint input-output data; "random" from a random fuzzy partition. ("gk", "random"; default "gk") |
| estimation | "local" fits each plane by membership-weighted least squares. "global" fits the membership-weighted blend of both planes to the data. "tls" fits each plane by membership-weighted *total* least squares, which allows for errors in the regressors as well as in the output; ("local", "global", "tls"; default "local") |
| orientation | The crossing constraint can hold in two orientations, and both are solved. "objective" keeps the one with the smaller clustering objective, which cannot end in two coincident planes unless a single plane is optimal. "error" keeps the one whose hinge has the smaller squared error; it can settle on two coincident planes. ("objective", "error"; default "objective") |
| refine_steps | Number of additional hinge-finding steps on the *crisp* partition that the hinge induces (least squares on each side, as in Breiman’s algorithm), applied after the fuzzy clustering and kept only while the squared error decreases. The fuzzy clustering locates the hinge; (int; default 5) |
| min_side | Smallest number of samples for which each plane of the hinge has to be the active one. A plane that rests on one or two samples can point almost anywhere, so a hinge with fewer samples on one side is not accepted; if no start gives an accepted hinge, one plane is fitted to all samples and the result is a linear model. (int) |
| constraints | Additional linear inequality constraints A @ theta <= b on the stacked parameter vector theta = [theta_1, theta_2], each block holding n_features coefficients followed by the intercept. Use them to encode prior knowledge such as sign or gain bounds; the functions in hingekit.constraints build them. (tuple (A, b)) |
| equality_constraints | Linear equality constraints A @ theta == b on the same stacked vector. Requiring some coefficients of the two planes to be equal gives both local models the same behaviour in those regressors; (tuple (A, b)) |
| random_state | int, RandomState instance or None; default None |
|  |
|  |
|  |
|  |

Returns [HingeFit](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeFit.html).

### D.2 hingekit.hingefinding

The classical ways of finding one hinge.

#### fit_hinge_classical



```
fit_hinge_classical(X, y, *, method=’newton’, max_iter=100, tol=1e-10, n_init=3, ridge=0.0,
    min_side=None, random_state=None)
```

Find one hinge by the hinge-finding algorithm or its damped Newton form. Explained in chapter [2]. Worked example: section [2.7]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hingefinding.fit_hinge_classical.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| X | array-like of shape (n_samples, n_features) |
| y | array-like of shape (n_samples,) |
| method | "hfa" takes the full alternating step of Breiman. "newton" takes the same direction with a backtracking line search, so that the squared error never increases. ("newton", "hfa"; default "newton") |
| max_iter | int; default 100 |
| tol | Relative decrease of the squared error at which the search stops. (float; default 1e-10) |
| n_init | Starts; each begins from a two-cluster partition of the joint data. Both a convex (max) and a concave (min) hinge are tried. (int; default 3) |
| ridge | Ridge penalty on the slopes (not the intercepts) of each plane, in standardised inputs. (float; default 0.0) |
| min_side | Smallest number of samples each plane has to be active for. Defaults to 2 * (n_features + 1). (int) |
| random_state | int, RandomState instance or None; default None |
|  |
|  |
|  |
|  |

Returns [HingeFit](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingeFit.html): membership holds the crisp partition; condition is 1.

### D.3 hingekit.globalfit

Hinge models fitted to the global optimum by mixed-integer programming.

#### GlobalHingeFit



```
GlobalHingeFit(linear, hinges, signs, sae, optimal, gap)
```

Result of fit_hinges_global. Described in chapter [A]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.globalfit.GlobalHingeFit.html).

Attributes: linear, hinges, signs, sae, optimal, gap.

Methods: predict.

#### fit_hinges_global



```
fit_hinges_global(X, y, *, signs=(1.0,), big_m=20.0, parameter_bound=10.0, time_limit=60.0)
```

Fit a plane plus a sum of hinges by minimising the sum of absolute errors. Explained in chapter [2]. Worked example: section [2.7]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.globalfit.fit_hinges_global.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| X | array-like of shape (n_samples, n_features) |
| y | array-like of shape (n_samples,) |
| signs | One entry per hinge: +1 adds max(0, .) (the surface bends up), -1 subtracts it. (sequence of +1/-1; default (1.0,)) |
| big_m | Bound on the value of a hinge argument, in standardised units; it has to exceed the largest value the argument takes on the data. (float; default 20.0) |
| parameter_bound | Bound on the absolute value of every parameter, in standardised units. (float; default 10.0) |
| time_limit | Seconds the solver may use. (float; default 60.0) |
|  |
|  |
|  |
|  |

Returns [GlobalHingeFit](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.globalfit.GlobalHingeFit.html).

### D.4 hingekit.additive

The additive hinging hyperplane model: one plane plus a sum of hinges.

#### AdditiveHingeRegressor



```
AdditiveHingeRegressor(n_hinges=4, *, n_restarts=5, init=’random’, max_nfev=2000,
    min_active=0.1, random_state=None)
```

Sum of hinge functions fitted by nonlinear least squares. Explained in chapter [4]; also used in chapter [8], chapter [9], chapter [10], chapter [12]. Worked example: section [4.5], section [8.5], section [9.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| n_hinges | Number of hinges added to the linear part. (int; default 4) |
| n_restarts | Number of starts; the fit with the smallest squared error is kept. The problem is not convex, and the sign of every hinge is fixed within a start, so several starts are worth their cost. (int; default 5) |
| init | "random" draws every start at random. "tree" takes the first start from a hingekit.HingingHyperplaneTree grown on the same data: the positions of its hinges become the positions of the units and their amplitudes are set by linear least squares. ("random", "tree"; default "random") |
| max_nfev | Maximum number of residual evaluations per start. (int; default 2000) |
| min_active | Every randomly placed hinge starts so that it is active for at least this fraction of the samples and inactive for at least the same fraction, which keeps units from starting outside the data. (float; default 0.1) |
| random_state | int, RandomState instance or None; default None |
|  |
|  |
|  |
|  |

Attributes: linear_, hinges_, signs_, cost_, n_iter_, n_features_in_.

Methods: active, fit, local_models, predict.

### D.5 hingekit.general

Generalised hinge models: maxima of several planes and their sums.

#### DCHingeRegressor



```
DCHingeRegressor(n_convex=3, n_concave=3, *, n_restarts=5, alternations=30, max_nfev=300,
    ridge=0.0, random_state=None)
```

Difference of two convex piecewise-linear functions. Explained in chapter [4]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.DCHingeRegressor.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| n_convex, n_concave | Planes in the convex part and in the part that is subtracted. (int; default 3) |
| n_restarts, alternations, max_nfev, ridge, random_state | As in GeneralizedHingeRegressor. |
|  |
|  |
|  |
|  |

Attributes: convex_, concave_.

#### GeneralizedHingeRegressor



```
GeneralizedHingeRegressor(n_units=2, *, order=3, signs=’alternate’, n_restarts=5,
    alternations=30, max_nfev=300, ridge=0.0, random_state=None)
```

Sum of generalised hinges: every unit is the max or min of several planes. Explained in chapter [4]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.GeneralizedHingeRegressor.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| n_units | Number of units M. (int; default 2) |
| order | Planes per unit. order=2 gives ordinary hinges; n_features + 1 is enough to represent every continuous piecewise-linear function. (int; default 3) |
| signs | "alternate" makes the units convex, concave, convex, ...; "auto" draws the signs anew at every start. ("auto", "alternate" or sequence of +1/-1; default "alternate") |
| n_restarts | int; default 5 |
| alternations | Alternating least-squares steps before the joint refinement. (int; default 30) |
| max_nfev | Residual evaluations of the joint refinement per start. (int; default 300) |
| ridge | Ridge penalty on all parameters, in standardised variables. A tiny value is always added: planes can be shifted between units without changing the function, and the penalty picks one of the equal fits. (float; default 0.0) |
| random_state | int, RandomState instance or None; default None |
|  |
|  |
|  |
|  |

Attributes: pieces_, signs_, cost_.

#### MaxAffineRegressor



```
MaxAffineRegressor(n_pieces=4, *, convex=True, n_restarts=5, alternations=50, max_nfev=300,
    ridge=0.0, random_state=None)
```

Convex (or concave) piecewise-linear regression: the maximum of n_pieces planes. Explained in chapter [4]. Worked example: section [4.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.general.MaxAffineRegressor.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| n_pieces | int; default 4 |
| convex | False fits the minimum of the planes, a concave function. (bool; default True) |
| n_restarts, alternations, max_nfev, ridge, random_state | As in GeneralizedHingeRegressor. |
|  |
|  |
|  |
|  |

Attributes: planes_.

### D.6 hingekit.lattice

Hinge models that divide the work: EHH networks, PARC and shared hinges.

#### EHHRegressor



```
EHHRegressor(n_knots=8, *, n_intermediate=400, max_degree=2, alpha=None, penalty=3.0,
    random_state=None)
```

Efficient hinging hyperplanes network with Lasso selection of its nodes. Explained in chapter [5]. Worked example: section [5.6]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.EHHRegressor.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| n_knots | Knots, and therefore source nodes, per input. (int; default 8) |
| n_intermediate | Number of randomly drawn candidate intermediate nodes. (int; default 400) |
| max_degree | Largest number of inputs in one intermediate node. (int; default 2) |
| alpha | Lasso penalty. By default the whole Lasso path is computed and the support with the best generalised cross-validation score is kept. (float) |
| penalty | Charge per node in the generalised cross-validation score. (float; default 3.0) |
| random_state | int, RandomState instance or None; default None |
|  |
|  |
|  |
|  |

Attributes: nodes_, coef_, intercept_, alpha_, feature_importances_, selected_features_.

Methods: anova_table, fit, local_models, predict.

#### MultiOutputHingeRegressor



```
MultiOutputHingeRegressor(n_hinges=4, *, n_restarts=3, max_nfev=200, random_state=None)
```

A sum of hinges for several outputs that share the hinges. Explained in chapter [4]. Worked example: section [4.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.MultiOutputHingeRegressor.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| n_hinges | int; default 4 |
| n_restarts | int; default 3 |
| max_nfev | int; default 200 |
| random_state | int, RandomState instance or None; default None |
|  |
|  |
|  |
|  |

Attributes: hinges_, coef_, cost_.

Methods: active, fit, local_models, predict.

#### PARCRegressor



```
PARCRegressor(n_regions=4, *, sigma=1.0, alpha=0.001, max_iter=30, n_init=3,
    random_state=None)
```

Piecewise affine regression with a piecewise-linear partition (PARC). Explained in chapter [5]. Worked example: section [5.6]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.lattice.PARCRegressor.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| n_regions | int; default 4 |
| sigma | Weight of the separation term; 0 clusters on the fit error alone. (float; default 1.0) |
| alpha | Ridge penalty of the local models. (float; default 1e-3) |
| max_iter | int; default 30 |
| n_init | Number of starts; the partition with the smallest training error is kept. The first start clusters local planes fitted through every sample and its neighbours, the second clusters the inputs, the others cluster inputs and output together. (int; default 3) |
| random_state | int, RandomState instance or None; default None |
|  |
|  |
|  |
|  |

Attributes: planes_, separator_, n_regions_, n_iter_.

Methods: apply, fit, local_models, predict.

### D.7 hingekit.adaptive

Adaptive hinging hyperplanes: hinges on single inputs, combined by min.

#### AdaptiveHingeRegressor



```
AdaptiveHingeRegressor(max_terms=21, *, max_degree=2, n_knots=10, penalty=3.0,
    min_span=0.05, pruning=’gcv’)
```

Adaptive hinging hyperplanes (AHH): forward selection and backward deletion. Explained in chapter [5]. Worked example: section [5.6]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.AdaptiveHingeRegressor.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| max_terms | Largest number of basis functions (with the constant) after the forward pass. (int; default 21) |
| max_degree | Largest number of inputs one basis function may combine. 1 gives an additive model, a sum of curves of single inputs. (int; default 2) |
| n_knots | Candidate knots per input, placed at quantiles of the data. (int; default 10) |
| penalty | Cost of a knot in the generalised cross-validation score that the backward pass minimises; larger values give smaller models. (float; default 3.0) |
| pruning | How the forward model is cut back: stepwise deletion scored by GCV, or one Lasso path over the terms scored by GCV (faster with many terms). ("gcv", "lasso"; default "gcv") |
| min_span | A candidate hinge is tried only if it is non-zero for at least this fraction of the samples and zero for at least the same fraction. (float; default 0.05) |
|  |
|  |
|  |
|  |

Attributes: basis_, coef_, gcv_, feature_importances_, selected_features_.

Methods: anova_table, basis_matrix, component, describe, fit, local_models, predict.

#### BasisFunction



```
BasisFunction(features=(), knots=(), directions=())
```

min of one-dimensional hinges max(0, direction * (x[feature] - knot)). Described in chapter [A]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.adaptive.BasisFunction.html).

Attributes: degree.

Methods: describe, extended, factors.

### D.8 hingekit.ensemble

Boosted hinge trees.

#### HingeBoostingRegressor



```
HingeBoostingRegressor(n_estimators=50, *, learning_rate=0.1, max_depth=1, subsample=1.0,
    n_iter_no_change=None, method=’newton’, tree_params=None, random_state=None)
```

Gradient boosting of hinging hyperplane trees for the squared error. Explained in chapter [5]. Worked example: section [5.6]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ensemble.HingeBoostingRegressor.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| n_estimators | int; default 50 |
| learning_rate | float; default 0.1 |
| max_depth | Depth of every tree; 0 boosts single hinges. (int; default 1) |
| subsample | Fraction of the samples, drawn without replacement, each tree sees. (float; default 1.0) |
| n_iter_no_change | Stop when the error on a held-out tenth of the data has not improved for this many stages. (int) |
| method | How the hinges are found; the damped Newton search is the fastest. ("newton", "fcrm", "hfa"; default "newton") |
| tree_params | Further parameters for HingingHyperplaneTree. (dict) |
| random_state | int, RandomState instance or None; default None |
|  |
|  |
|  |
|  |

Attributes: init_, estimators_, train_score_.

Methods: fit, local_models, predict, staged_predict.

### D.9 hingekit.classify

Classification with hinge models.

#### AdditiveHingeClassifier



```
AdditiveHingeClassifier(n_hinges=4, *, alpha=0.001, n_restarts=3, max_iter=500,
    random_state=None)
```

Softmax classifier whose scores are sums of hinges. Explained in chapter [7]. Worked example: section [7.4]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.AdditiveHingeClassifier.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| n_hinges | int; default 4 |
| alpha | L2 penalty on the slopes and output weights, in standardised inputs. (float; default 1e-3) |
| n_restarts | int; default 3 |
| max_iter | int; default 500 |
| random_state | int, RandomState instance or None; default None |
|  |
|  |
|  |
|  |

Attributes: classes_, hinges_, signs_, output_weights_, linear_, loss_.

Methods: active, decision_function, fit, local_models, predict, predict_proba.

#### HingeTreeClassifier



```
HingeTreeClassifier(max_depth=2, *, min_samples_leaf=None, C=1.0, n_init=3,
    random_state=None)
```

Tree with hinge splits and a logistic regression in every leaf. Explained in chapter [7]. Worked example: section [7.4]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.classify.HingeTreeClassifier.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| max_depth | int; default 2 |
| min_samples_leaf | Defaults to 5 * (n_features + 1). (int) |
| C | Inverse regularisation strength of the leaf models. (float; default 1.0) |
| n_init | Starts of the hinge identification at each node. (int; default 3) |
| random_state | int, RandomState instance or None; default None |
|  |
|  |
|  |
|  |

Attributes: classes_, nodes_, n_leaves_, depth_.

Methods: apply, describe, fit, local_models, predict, predict_proba.

### D.10 hingekit.selection

How large should the model be? Pruning, information criteria and cross-validation.

#### information_criteria



```
information_criteria(model, X, y)
```

AIC, BIC and GCV of a fitted model on the data it was fitted to. Explained in chapter [3]; also used in chapter [4]. Worked example: section [3.6], section [4.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.information_criteria.html).

#### n_parameters



```
n_parameters(model)
```

Number of free parameters of a fitted hinge model. Explained in chapter [3]. Worked example: section [3.6]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.n_parameters.html).

#### prune_tree



```
prune_tree(tree, *, alpha=None, n_leaves=None, X_val=None, y_val=None, one_se=False)
```

Cut a hinge tree back to a member of its pruning sequence. Explained in chapter [3]. Worked example: section [3.6]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.prune_tree.html).

Returns [HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html): A pruned copy; the original tree is not changed.

#### pruning_path



```
pruning_path(tree, X=None, y=None)
```

The cost-complexity pruning sequence of a fitted hinge tree. Explained in chapter [3]. Worked example: section [3.6]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.pruning_path.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| tree | fitted HingingHyperplaneTree |
| X, y | Validation data; with it every row reports the validation RMSE. (array-like) |
|  |
|  |
|  |
|  |

Returns list of dict: One row per subtree, from the full tree to the single hinge, with the keys alpha (penalty per leaf at which the subtree becomes optimal), n_leaves, train_sse and, with data, rmse.

#### select_size



```
select_size(make_estimator, X, y, sizes, *, cv=5, random_state=0)
```

Compare model sizes by cross-validation. Explained in chapter [4]. Worked example: section [4.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.select_size.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| make_estimator | make_estimator(size) returns an unfitted estimator of that size, for example lambda k: AdditiveHingeRegressor(k, random_state=0). (callable) |
| sizes | The sizes to compare, ordered from the smallest model to the largest. (sequence) |
| cv | Number of folds. (int; default 5) |
|  |
|  |
|  |
|  |

Returns dict: sizes, mean and std (RMSE over the folds), best (the size with the smallest mean) and best_one_se (the smallest size whose mean is within one standard error of the best).

### D.11 hingekit.constraints

Builders for linear constraints on the local models of a hinge.

#### coefficient_bounds



```
coefficient_bounds(n_features, feature, *, lower=None, upper=None)
```

Keep the coefficient of one feature within [lower, upper] in both planes. Explained in chapter [6]; also used in chapter [10]. Worked example: section [6.6]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.coefficient_bounds.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| n_features | Number of features of the model. (int) |
| feature | Column index of the feature. (int) |
| lower, upper | Bounds on the coefficient; at least one is required. (float) |
|  |
|  |
|  |
|  |

Returns (A, b) for the constraints argument..

#### combine



```
combine(*constraints)
```

Stack several (A, b) pairs of the same kind into one. Explained in chapter [6]; also used in chapter [10]. Worked example: section [6.6]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.combine.html).

#### gain_bounds



```
gain_bounds(n_y, n_u, *, lower=None, upper=None, margin=0.001)
```

Bound the steady-state gain of every local model of a NARX model. Explained in chapter [6]. Worked example: section [6.6]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.gain_bounds.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| n_y, n_u | Numbers of past outputs and past inputs among the regressors. (int) |
| lower, upper | Bounds on the gain; at least one is required. (float) |
| margin | Distance kept between the sum of the output coefficients and 1. (float; default 1e-3) |
|  |
|  |
|  |
|  |

Returns (A, b) for the constraints argument..

#### monotone



```
monotone(n_features, feature, *, increasing=True)
```

Make the model non-decreasing (or non-increasing) in one feature. Explained in chapter [6]; also used in chapter [8], chapter [10]. Worked example: section [6.6], section [8.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.monotone.html).

Returns (A, b) for the constraints argument..

#### shared_coefficients



```
shared_coefficients(n_features, features)
```

Give both planes the same coefficients for the listed features. Explained in chapter [6]; also used in chapter [10]. Worked example: section [6.6], section [10.10]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.shared_coefficients.html).

Returns (A, b) for the equality_constraints argument..

### D.12 hingekit.analysis

Exact analysis of piecewise-linear models.

#### Region



```
Region(A, b, coef, intercept, label, n_samples=-1)
```

A polyhedron A @ x <= b on which the model is coef @ x + intercept. Explained in chapter [8]. Worked example: section [8.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.Region.html).

Methods: contains.

#### continuity_gaps



```
continuity_gaps(model, X, *, eps=1e-07)
```

Size of the jumps of a hinge tree across its splits. Explained in chapter [8]. Worked example: section [8.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.continuity_gaps.html).

#### extrema



```
extrema(model, bounds, X=None, *, max_hinges=14)
```

Smallest and largest value of the model on a box, and where they are taken. Explained in chapter [8]; also used in chapter [12], chapter [13]. Worked example: section [8.5], section [12.8]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.extrema.html).

#### linear_regions



```
linear_regions(model, X=None, *, bounds=None, max_hinges=14)
```

The polyhedral regions of a hinge model and the linear model in each. Explained in chapter [8]; also used in chapter [4], chapter [6]. Worked example: section [4.5], section [6.6], section [8.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.linear_regions.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| model | A tree lists the two sides of every leaf. A sum of hinges or a generalised hinge model lists activation patterns. (fitted hinge model) |
| X | Data. With it every region reports how many samples it holds, and for sums of hinges the regions that the data visit are listed. (array-like) |
| bounds | A box of interest. For a sum of hinges with at most max_hinges hinges, *all* regions that meet the box are then enumerated, whether the data visit them or not; regions outside the box are dropped for every model. (array-like of shape (n_features, 2)) |
| max_hinges | Limit for the exact enumeration. (int; default 14) |
|  |
|  |
|  |
|  |

Returns list of Region.

#### lipschitz_constant



```
lipschitz_constant(regions, ord=2)
```

Largest gradient norm over the regions. Explained in chapter [8]. Worked example: section [8.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.lipschitz_constant.html).

#### region_ids



```
region_ids(model, X)
```

A label of the linear region every sample falls into, as an array of str. Explained in chapter [8]; also used in chapter [11]. Worked example: section [11.4]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.region_ids.html).

#### region_table



```
region_table(regions, feature_names=None)
```

One record per region: label, number of samples, and the local model. Explained in chapter [8]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.region_table.html).

#### verify_monotone



```
verify_monotone(model, feature, *, increasing=True, bounds=None, X=None, n_lines=200,
    random_state=0)
```

Check whether a model is monotone in one input. Explained in chapter [8]; also used in chapter [6]. Worked example: section [6.6], section [8.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.verify_monotone.html).

Returns dict with local (bool), worst_coefficient (float), global; (bool) and largest_violation (the largest wrong-way move seen)..

### D.13 hingekit.interpret

Reading, ranking and simplifying hinge models.

#### describe_additive



```
describe_additive(model, feature_names=None, digits=3)
```

A sum of hinges as text: the plane, then one line per hinge. Explained in chapter [4]. Worked example: section [4.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.describe_additive.html).

#### feature_importance



```
feature_importance(model, X)
```

Importance of every input, from the local linear models. Explained in chapter [8]; also used in chapter [7]. Worked example: section [8.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.feature_importance.html).

#### hinge_similarity



```
hinge_similarity(model, X)
```

How alike the hinges of a model split the data, shape (n_hinges, n_hinges). Explained in chapter [8]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.hinge_similarity.html).

#### local_sensitivity



```
local_sensitivity(model, X)
```

Summary of the local coefficients of a model over the samples X. Explained in chapter [8]. Worked example: section [8.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.local_sensitivity.html).

#### merge_hinges



```
merge_hinges(model, X, y, *, threshold=0.9)
```

Join hinges that make nearly the same split. Explained in chapter [8]. Worked example: section [8.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.merge_hinges.html).

Returns model; log: hinges had at the time.

#### prune_hinges



```
prune_hinges(model, X, y, *, n_keep=None, min_ratio=None)
```

Keep the most important hinges and re-estimate the amplitudes. Explained in chapter [8]. Worked example: section [8.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.prune_hinges.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| model | fitted AdditiveHingeRegressor |
| X, y | data the ranking and the re-estimation use |
| n_keep | Number of hinges to keep. (int) |
| min_ratio | Keep the hinges whose error reduction ratio is at least this value. One of the two has to be given. (float) |
|  |
|  |
|  |
|  |

Returns A copy of the model with fewer hinges; the positions of the kept hinges; are unchanged, their amplitudes and the linear part are re-estimated..

#### rank_hinges



```
rank_hinges(model, X, y)
```

Rank the hinges of a sum of hinges by their error reduction ratio. Explained in chapter [8]. Worked example: section [8.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.interpret.rank_hinges.html).

Returns [OLSResult](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ols.OLSResult.html): order lists the hinges, most important first; err their ratios.

### D.14 hingekit.ols

Orthogonal least squares (OLS) for ranking and selecting regressors.

#### OLSResult



```
OLSResult(order, err)
```

Outcome of an OLS forward selection. Described in chapter [A]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ols.OLSResult.html).

Attributes: order, err.

#### error_reduction_ratios



```
error_reduction_ratios(P, y, *, center=False)
```

Error reduction ratio of every column, orthogonalised in the given order. Explained in chapter [8]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ols.error_reduction_ratios.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| P | array-like of shape (n_samples, n_regressors) |
| y | array-like of shape (n_samples,) |
| center | Remove the mean of y and of every column first, so that the ratios measure explained *variance* and a constant term is not rewarded. (bool; default False) |
|  |
|  |
|  |
|  |

#### forward_selection



```
forward_selection(P, y, n_select=None, *, center=False, tol=1e-10)
```

Rank regressors by greedy forward OLS. Explained in chapter [8]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.ols.forward_selection.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| P | array-like of shape (n_samples, n_regressors) |
| y | array-like of shape (n_samples,) |
| n_select | Number of regressors to select. All of them by default; fewer are returned when the remaining columns are linearly dependent on the selected ones. (int) |
| center | Remove the means first (see error_reduction_ratios). (bool; default False) |
| tol | A column whose remaining squared norm falls below tol times its original squared norm is treated as dependent and skipped. (float; default 1e-10) |
|  |
|  |
|  |
|  |

### D.15 hingekit.fuzzy

Fuzzy-set building blocks: membership functions, the i-or operator, similarity.

#### FuzzyHingeModel



```
FuzzyHingeModel(kind, gates, consequents, paths, linear, reference, sharpness=50.0)
```

A hinge model read, and softened, as a Takagi-Sugeno fuzzy model. Explained in chapter [9]. Worked example: section [9.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.FuzzyHingeModel.html).

Attributes: gates, scales, sharpness.

Methods: fit_sharpness, gate_map, gate_memberships, gate_similarity, local_models, predict, refit_consequents, rule_memberships, rules, set_memberships, univariate_sets.

#### gaussian_membership



```
gaussian_membership(x, center, sigma)
```

Gaussian membership function mu(x) = exp(-(x-z)2^ / (2sigma2^)). Explained in chapter [9]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.gaussian_membership.html).

#### gaussian_similarity



```
gaussian_similarity(center_a, sigma_a, center_b, sigma_b)
```

Distance-based similarity of two Gaussian fuzzy sets (Jin, 2000). Explained in chapter [9]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.gaussian_similarity.html).

#### interactive_or



```
interactive_or(a, b)
```

Interactive-or (i-or) of two membership degrees. Explained in chapter [9]. Worked example: section [9.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.interactive_or.html).

#### interactive_or_reduce



```
interactive_or_reduce(values, axis=-1)
```

Apply interactive_or along axis. Explained in chapter [9]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.interactive_or_reduce.html).

#### jaccard_similarity



```
jaccard_similarity(a, b)
```

Set-theoretic similarity of two fuzzy sets sampled on a common grid. Explained in chapter [9]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.jaccard_similarity.html).

#### merge_similar_values



```
merge_similar_values(values, max_distance)
```

Merge values that lie within max_distance of each other. Explained in chapter [9]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.merge_similar_values.html).

#### sigmoid_membership



```
sigmoid_membership(x, weight, bias)
```

Logistic membership function mu(x) = 1 / (1 + e-^(w x + b)). Explained in chapter [9]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.fuzzy.sigmoid_membership.html).

### D.16 hingekit.dynamics

Helpers for identifying and simulating NARX models of dynamic systems.

#### NARXModel



```
NARXModel(estimator, *, n_y=1, n_u=1, delay=1, sample_time=1.0)
```

A static regressor used as a dynamic model. Explained in chapter [10]; also used in chapter [6], chapter [12], chapter [13]. Worked example: section [6.6], section [10.10]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| estimator | Any regressor with fit and predict; the analysis methods need local_models as well, which every estimator of this package has. (regressor) |
| n_y, n_u, delay | Orders and dead time, as in narx_regressors. (int) |
| sample_time | Sampling period, used for time constants. (float; default 1.0) |
|  |
|  |
|  |
|  |

Attributes: feature_names, lag.

Methods: fit, free_run_rmse, local_arx, predict, simulate, static_curve, steady_state.

#### arx_properties



```
arx_properties(a, b, sample_time=1.0)
```

Gain, poles and time constants of y(k) = sum a_i y(k-i) + sum b_j u(k-d-j+1). Explained in chapter [10]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.arx_properties.html).

Returns dict with; * gain: steady-state gain sum(b) / (1 - sum(a)) (inf if the: model integrates),; * poles: roots of zn^ - a_1 z(^n-1) - ... - a_n,; * stable: whether all poles lie inside the unit circle,; * time_constants: -sample_time / ln|p| for the poles inside the: unit circle, the slowest first,; * oscillatory: whether a pole has an imaginary part or is negative..

#### free_run



```
free_run(predict, y_init, u=None, *, n_y=1, n_u=1, delay=1, n_steps=None, clip=None)
```

Simulate a NARX model on its own predictions (free run, parallel model). Explained in chapter [10]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.free_run.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| predict | Maps a regressor matrix of shape (1, n_y + n_u), laid out as by narx_regressors, to a prediction. Typically model.predict. (callable) |
| y_init | Measured outputs used to start the simulation; at least max(n_y, delay + n_u - 1) values. (array-like) |
| u | Input series aligned with the output series (same time index). (array-like) |
| n_y, n_u, delay | Model orders, as in narx_regressors. (int) |
| n_steps | Total length of the returned series. Defaults to len(u). (int) |
| clip | Bounds applied to every simulated output, to keep an unstable model from running away. (tuple (low, high)) |
|  |
|  |
|  |
|  |

Returns ndarray of shape (n_steps,): The initial values followed by the simulated outputs.

#### narx_regressors



```
narx_regressors(y, u=None, *, n_y=1, n_u=1, delay=1)
```

Arrange a measured series into NARX regressors and targets. Explained in chapter [10]; also used in chapter [6]. Worked example: section [6.6], section [10.10]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.narx_regressors.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| y | Output series. (array-like of shape (n_samples,)) |
| u | Input series. Without it the model is purely autoregressive. (array-like of shape (n_samples,)) |
| n_y | Number of past outputs used. (int; default 1) |
| n_u | Number of past inputs used. (int; default 1) |
| delay | Dead time of the input in samples: the newest input used to predict y(k) is u(k - delay). (int; default 1) |
|  |
|  |
|  |
|  |

Returns X: Columns [y(k-1), ..., y(k-n_y), u(k-delay), ..., u(k-delay-n_u+1)].; target: y(k), where lag = max(n_y, delay + n_u - 1).

#### select_orders



```
select_orders(make_estimator, y_train, u_train, y_valid, u_valid, *, n_y=(1, 2, 3), n_u=(1,
    2), delay=(1,), clip=None)
```

Compare model orders by the free-run error on a validation record. Explained in chapter [10]. Worked example: section [10.10]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.select_orders.html).

### D.17 hingekit.structured

Dynamic models with a structure: Hammerstein, Wiener, and fitting to the free run.

#### HammersteinModel



```
HammersteinModel(n_knots=4, *, n_y=1, n_u=1, delay=1, sample_time=1.0, refine=True)
```

Static piecewise-linear nonlinearity of the input, then linear dynamics. Explained in chapter [10]. Worked example: section [10.10]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.HammersteinModel.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| n_knots | Number of hinges of the static curve. (int; default 4) |
| n_y, n_u, delay | Orders and dead time of the linear part. (int) |
| sample_time | float; default 1.0 |
| refine | Whether to run the nonlinear refinement. (bool; default True) |
|  |
|  |
|  |
|  |

Attributes: a_, b_, c_, weights_, knots_.

Methods: fit, free_run_rmse, linear_properties, nonlinearity, predict, simulate, static_curve.

#### WienerModel



```
WienerModel(n_knots=4, *, n_y=1, n_u=1, delay=1, sample_time=1.0, max_nfev=200)
```

Linear dynamics, then a static piecewise-linear nonlinearity of its output. Explained in chapter [10]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.WienerModel.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| n_knots | int; default 4 |
| n_y, n_u, delay | int |
| sample_time | float; default 1.0 |
| max_nfev | int; default 200 |
|  |
|  |
|  |
|  |

Attributes: a_, b_, c_, weights_, knots_.

Methods: fit, free_run_rmse, linear_properties, nonlinearity, predict, simulate, static_curve.

#### fit_simulation



```
fit_simulation(model, y, u, *, max_nfev=12, ridge=0.001, clip=None)
```

Re-estimate the planes of a fitted NARX hinge model on the free-run error. Explained in chapter [10]. Worked example: section [10.10]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.fit_simulation.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| model | Fitted, with a hingekit.HingingHyperplaneTree or an hingekit.AdditiveHingeRegressor as estimator. It is changed in place. (NARXModel) |
| y, u | The identification record. (array-like) |
| max_nfev | Number of iterations; each needs one simulation per parameter. (int; default 12) |
| ridge | float; default 1e-3 |
| clip | Bounds for the simulated output during the fit. (tuple) |
|  |
|  |
|  |
|  |

Returns dict: Free-run RMSE on the record before and after.

### D.18 hingekit.control

Model predictive control with a locally linearised NARX model.

#### PredictiveController



```
PredictiveController(model, *, n_y, n_u, delay, horizon=9, control_horizon=2,
    move_penalty=1.0, error_filter=0.95, u_bounds=(0.0, 1.0), max_move=None)
```

Receding-horizon controller built on a NARX model and its local linearisation. Explained in chapter [10]. Worked example: section [10.10]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.PredictiveController.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| model | One-step-ahead NARX model with a predict method. Its regressors must be laid out as by hingekit.narx_regressors. (fitted regressor) |
| n_y, n_u, delay | Orders and dead time of the model. (int) |
| horizon | Prediction horizon H_p. (int; default 9) |
| control_horizon | Number of free input moves H_c. (int; default 2) |
| move_penalty | Weight lambda on the squared input moves. (float; default 1.0) |
| error_filter | Coefficient alpha of the first-order filter e_f(k) = alpha,e(k) + (1-alpha),e_f(k-1) applied to the model error e(k) = y(k) - y_m(k), where y_m is the output of the model running in parallel with the process. The filtered error shifts the setpoint; (float in (0, 1]; default 0.95) |
| u_bounds | Limits of the manipulated variable. (tuple (low, high); default (0.0, 1.0)) |
| max_move | Limit on the size of a single move. (float) |
|  |
|  |
|  |
|  |

Attributes: error_, gain_.

Methods: control, reset.

#### arx_step_response



```
arx_step_response(a, b, delay, horizon)
```

Step response of the linear difference equation behind a NARX regressor. Explained in chapter [10]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.arx_step_response.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| a | Coefficients of the lagged outputs, newest first. (array-like of shape (n_y,)) |
| b | Coefficients of the lagged inputs, newest first. (array-like of shape (n_u,)) |
| delay | Dead time d in samples, at least 1. (int) |
| horizon | Number of coefficients H. (int) |
|  |
|  |
|  |
|  |

#### local_linear_model



```
local_linear_model(model, x, *, step=0.0001)
```

Affine model y coef @ x + intercept of a regressor around the point x. Explained in chapter [10]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.local_linear_model.html).

#### run_closed_loop



```
run_closed_loop(controller, process, setpoint, *, u_start, preview=False)
```

Run controller against process along a setpoint sequence. Explained in chapter [10]. Worked example: section [10.10]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.run_closed_loop.html).

Returns y, u: Measured output at every instant and the input applied at that instant.

### D.19 hingekit.uncertainty

How far can a prediction be trusted? Intervals and error monitoring by region.

#### ConformalIntervals



```
ConformalIntervals(model, *, alpha=0.1, by_region=True, min_region=30)
```

Prediction intervals of a fitted model by split conformal prediction. Explained in chapter [11]. Worked example: section [11.4]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| model | fitted estimator with predict |
| alpha | Miscoverage level; 0.1 asks for 90 % intervals. (float; default 0.1) |
| by_region | bool; default True |
| min_region | int; default 30 |
|  |
|  |
|  |
|  |

Attributes: width_, region_width_.

Methods: coverage, fit, predict, widths.

#### PerformanceMonitor



```
PerformanceMonitor(model, *, ratio_threshold=1.5, delta=0.5, threshold=25.0, min_region=20)
```

Watch the prediction error of a model in use, region by region. Explained in chapter [11]; also used in chapter [12]. Worked example: section [11.4]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.PerformanceMonitor.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| model | fitted estimator |
| ratio_threshold | A region is flagged when its RMSE on new data exceeds this multiple of its reference RMSE. (float; default 1.5) |
| delta, threshold | Tolerance and alarm level of the Page-Hinkley test on the stream of absolute errors, both in units of the reference standard deviation of the absolute error. (float) |
| min_region | Regions with fewer new samples are reported but not flagged. (int; default 20) |
|  |
|  |
|  |
|  |

Attributes: reference_rmse_, region_rmse_.

Methods: check, fit, reset, update.

#### local_confidence_band



```
local_confidence_band(model, X_train, y_train, X, *, level=0.95)
```

Half-width of the confidence band of the local linear model at X. Explained in chapter [11]. Worked example: section [11.4]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.local_confidence_band.html).

Returns ndarray of shape (n_samples,): nan where the region of the row holds fewer training samples than two more than the number of parameters of a plane.

### D.20 hingekit.mlops

From a fitted model to a model in use.

#### DriftMonitor



```
DriftMonitor(model, *, psi_threshold=0.25, margin=0.05)
```

Watch how new data fill the regions of a piecewise-linear model. Explained in chapter [12]; also used in chapter [11]. Worked example: section [12.8]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.DriftMonitor.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| model | fitted hinge model |
| psi_threshold | Population stability index above which the occupancy of the regions counts as changed (0.1 and 0.25 are the customary levels for "some" and "marked" change). (float; default 0.25) |
| margin | Fraction of the range of an input by which a new value may lie outside the reference range before it counts as extrapolation. (float; default 0.05) |
|  |
|  |
|  |
|  |

Attributes: regions_, reference_share_, low_, high_.

Methods: check, extrapolation, fit.

#### MILPModel



```
MILPModel(A, lower, upper, lb, ub, integrality, n_features)
```

A hinge model as the constraints of a mixed-integer linear programme. Described in chapter [A]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.MILPModel.html).

Attributes: n_binaries, n_variables, y_index.

#### RecursiveUpdater



```
RecursiveUpdater(model, *, forgetting=0.995, initial_covariance=1.0, X_reference=None)
```

Follow a slowly changing process by recursive least squares. Explained in chapter [12]. Worked example: section [12.8]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.RecursiveUpdater.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| model | Updated in place. (fitted HingingHyperplaneTree or AdditiveHingeRegressor) |
| forgetting | Forgetting factor in (0, 1]; a sample that is 1 / (1 - forgetting) steps old has lost most of its weight. (float; default 0.995) |
| initial_covariance | Scale of the initial covariance, in standardised regressors. Larger values let the first samples move the parameters more. (float; default 1.0) |
| X_reference | Data that define the scaling of the regressors; without it the first batch passed to partial_fit is used. (array-like) |
|  |
|  |
|  |
|  |

Methods: partial_fit.

#### from_dict



```
from_dict(data)
```

Rebuild a model from the dictionary to_dict wrote. Explained in chapter [12]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.from_dict.html).

#### load_model



```
load_model(path)
```

Read a model that save_model wrote. Explained in chapter [12]. Worked example: section [12.8]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.load_model.html).

#### model_card



```
model_card(model, X, y, *, name=’Hinge model’, feature_names=None, target_name=’y’,
    intended_use=’’, X_test=None, y_test=None)
```

A short description of a fitted regression model, as Markdown. Explained in chapter [12]. Worked example: section [12.8]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.model_card.html).

#### optimize_output



```
optimize_output(model, bounds, *, maximize=False, constraints=None, time_limit=60.0)
```

Find the input at which a hinge model is smallest (or largest) on a box. Explained in chapter [12]. Worked example: section [12.8]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.optimize_output.html).

Returns dict with x, y (the optimal value), optimal and the number of; binary variables n_binaries. The optimum of a tree can lie on the; boundary between two leaves, where the tree jumps: y is then the value; of the better of the two pieces, which predict returns on one side of; the boundary only..

#### save_model



```
save_model(model, path)
```

Write a fitted hinge model as JSON; returns the path. Explained in chapter [12]. Worked example: section [12.8]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.save_model.html).

#### to_dict



```
to_dict(model)
```

A fitted hinge model as a dictionary of plain numbers, lists and strings. Explained in chapter [12]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.to_dict.html).

#### to_milp



```
to_milp(model, bounds)
```

Write a hinge model as mixed-integer linear constraints over a box. Explained in chapter [12]; also used in chapter [13]. Worked example: section [12.8]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.to_milp.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| model | fitted HingingHyperplaneTree or AdditiveHingeRegressor |
| bounds | Lower and upper limit of every input. (array-like of shape (n_features, 2)) |
|  |
|  |
|  |
|  |

#### to_onnx



```
to_onnx(model, path=None, *, opset=18)
```

Export the prediction of a hinge model as an ONNX graph. Explained in chapter [12]. Worked example: section [12.8]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.to_onnx.html).

Returns The onnx.ModelProto; it is also written to path if one is given..

### D.21 hingekit.processes

Process simulators for examples, tests and benchmarks.

#### PHProcess



```
PHProcess(acid_flow=81.0, *, volume=1000.0, acid_concentration=0.32,
    base_concentration=0.05, sample_time=0.2)
```

Neutralisation of acetic acid with sodium hydroxide in a stirred tank. Described in chapter [C]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.PHProcess.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| acid_flow | Flow rate of acetic acid in litres per minute. (float; default 81.0) |
| volume | Volume of the tank in litres. (float; default 1000.0) |
| acid_concentration, base_concentration | Inlet concentrations in mol per litre. (float; default 0.32, 0.05) |
| sample_time | Sampling period in minutes. (float; default 0.2) |
|  |
|  |
|  |
|  |

Attributes: state, output.

Methods: ph, reset, simulate, static_output, step.

#### WaterHeater



```
WaterHeater(flow=70.0, *, sample_time=2.0, dead_time=4.0, n_compartments=8,
    max_power=2017.0, inlet_temperature=11.8, ambient_temperature=21.6)
```

Simulation model of a laboratory electrical water heater. Explained in chapter [10]. Worked example: section [10.10]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.processes.WaterHeater.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| flow | Water flow rate in litres per hour. (float; default 70.0) |
| sample_time | Sampling period in seconds. (float; default 2.0) |
| dead_time | Transport delay of the heating signal in seconds; a multiple of sample_time. (float; default 4.0) |
| n_compartments | int; default 8 |
| max_power | Q_M in watts. (float; default 2017.0) |
| inlet_temperature, ambient_temperature | In degrees Celsius. (float; default 11.8, 21.6) |
|  |
|  |
|  |
|  |

Attributes: state, output.

Methods: heating_power, reset, simulate, static_output, steady_state, step.

### D.22 hingekit.datasets

Synthetic data generators for examples, tests and benchmarks.

#### make_hammerstein



```
make_hammerstein(n_samples=500, *, hold=5, amplitude=2.0, random_state=None)
```

Hammerstein system: a static nonlinearity followed by linear dynamics. Described in chapter [C]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_hammerstein.html).

Returns Bunch with the series u and y of shape (n_samples,)..

#### make_hinge



```
make_hinge(n_samples=200, *, noise=0.1, random_state=None)
```

One-input data from a single hinge, y = max(0.8 x, -1.2 x + 1) plus noise. Described in chapter [C]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_hinge.html).

#### make_ph_process



```
make_ph_process(n_samples=1500, *, flow_range=(505.0, 525.0), max_hold=30,
    random_state=None)
```

Identification record of the simulated pH process. Described in chapter [C]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_ph_process.html).

Returns Bunch with the flow rate u and the pH y, both of shape; (n_samples,), and sample_time in minutes..

#### make_piecewise_classes



```
make_piecewise_classes(n_samples=600, *, n_classes=2, noise=0.15, random_state=None)
```

Two-input classification data with a piecewise-linear class boundary. Explained in chapter [7]. Worked example: section [7.4]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_piecewise_classes.html).

#### make_sinc_surface



```
make_sinc_surface(n_samples=2000, *, limit=8.0, noise=0.0, random_state=None)
```

Two-input radial sinc surface, y = sin(r)/r with r = sqrtx_12^ + x_22^. Described in chapter [C]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_sinc_surface.html).

#### make_sine_product



```
make_sine_product(n_samples=3000, *, noise=0.0, random_state=None)
```

Two-input benchmark y = 3 sin(x1) sin(x2) on [-3, 3]2^ ("3DSin"). Explained in chapter [3]; also used in chapter [5]. Worked example: section [3.6], section [5.6]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_sine_product.html).

#### make_water_heater



```
make_water_heater(n_samples=1000, *, flow=70.0, max_hold=11, random_state=None)
```

Identification record of the simulated electrical water heater. Explained in chapter [10]; also used in chapter [6]. Worked example: section [6.6], section [10.10]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_water_heater.html).

Returns Bunch with the heating signal u and the outlet temperature y in; degrees Celsius, both of shape (n_samples,), and sample_time in seconds..

### D.23 hingekit.plotting

Optional plotting helpers; they need matplotlib (pip install hingekit[plot]).

#### plot_additive_units_1d



```
plot_additive_units_1d(model, X, y=None)
```

An additive hinge model with one input, and the parts it is the sum of. Described in chapter [A]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_additive_units_1d.html).

Returns The matplotlib figure..

#### plot_closed_loop



```
plot_closed_loop(setpoint, runs, *, colors=None, y_label=’output’, u_label=’input’)
```

Setpoint, controlled output and input of one or more closed-loop runs. Explained in chapter [10]. Worked example: section [10.10]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_closed_loop.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| setpoint | array-like of shape (n_steps,) |
| runs | For example the results of run_closed_loop for several controllers. (mapping from a label to (output, input)) |
| colors | One colour per run; the palette COLORS in order by default. (sequence of str) |
| y_label, u_label | Axis labels. (str) |
|  |
|  |
|  |
|  |

Returns The matplotlib figure..

#### plot_decision_regions_2d



```
plot_decision_regions_2d(model, X, y, *, feature_names=None, n_grid=301, ax=None)
```

Predicted classes of a classifier with two inputs, with the data on top. Explained in chapter [7]. Worked example: section [7.4]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_decision_regions_2d.html).

#### plot_drift



```
plot_drift(report, ax=None)
```

Share of the samples per region: reference data against new data. Explained in chapter [12]. Worked example: section [12.8]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_drift.html).

#### plot_error_reduction



```
plot_error_reduction(result, ax=None)
```

Bar chart of error reduction ratios on a logarithmic axis, most important first. Explained in chapter [8]. Worked example: section [8.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_error_reduction.html).

#### plot_gate_map



```
plot_gate_map(coords, labels=None, ax=None, *, share=None)
```

Scatter plot of the map returned by FuzzyHingeModel.gate_map. Explained in chapter [9]. Worked example: section [9.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_gate_map.html).

#### plot_hinge_tree_1d



```
plot_hinge_tree_1d(tree, X, y, ax=None)
```

Data, model output and hinge positions of a tree with a single input. Described in chapter [A]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_hinge_tree_1d.html).

#### plot_intervals



```
plot_intervals(x, prediction, lower, upper, y=None, ax=None, x_label=’x’, y_label=’y’)
```

A prediction with its interval along one coordinate, optionally with data. Explained in chapter [11]. Worked example: section [11.4]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_intervals.html).

#### plot_memberships



```
plot_memberships(model, X, *, gates=None, feature_names=None, min_relevance=0.05,
    n_grid=400)
```

The univariate fuzzy sets of the gates of a hinge model, one panel per input. Explained in chapter [9]. Worked example: section [9.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_memberships.html).

#### plot_pruning_path



```
plot_pruning_path(path, ax=None, chosen=None)
```

Validation error along the pruning sequence of a tree. Described in chapter [A]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_pruning_path.html).

#### plot_regions_2d



```
plot_regions_2d(model, lower, upper, *, X=None, feature_names=None, annotate=True,
    n_grid=301, ax=None)
```

Map of the regions in which a model with two inputs is linear. Explained in chapter [3]; also used in chapter [4]. Worked example: section [3.6], section [4.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_regions_2d.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| model | A HingingHyperplaneTree or an AdditiveHingeRegressor with two inputs. (fitted estimator with a local_models method) |
| lower, upper | Corners of the rectangle to draw. (array-like of shape (2,)) |
| X | Data to show as dots. (array-like of shape (n_samples, 2)) |
| feature_names | Axis labels and names in the equations; x1 and x2 by default. (sequence of two str) |
| annotate | Write the local model into each region when there are at most eight regions. (bool; default True) |
| n_grid | Points per axis at which the model is evaluated. (int; default 301) |
| ax | matplotlib axes |
|  |
|  |
|  |
|  |

Returns The matplotlib axes..

#### plot_simulation



```
plot_simulation(measured, simulations, u=None, *, window=None, colors=None,
    y_label=’output’, u_label=’input’)
```

Measured output and the output of one or more models over time. Explained in chapter [10]. Worked example: section [10.10]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_simulation.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| measured | array-like of shape (n_samples,) |
| simulations | For example the results of free_run for several models. (mapping from a label to an array of shape (n_samples,)) |
| u | Input signal, drawn in a second panel. (array-like of shape (n_samples,)) |
| window | Part of the record to draw. (slice) |
| colors | One colour per simulation; the palette COLORS in order by default. (sequence of str) |
| y_label, u_label | Axis labels. (str) |
|  |
|  |
|  |
|  |

Returns The matplotlib figure..

#### plot_static_curve



```
plot_static_curve(grid, curves, ax=None, x_label=’input’, y_label=’steady-state output’)
```

Steady-state curves of several models over one input grid; the first is the reference. Described in chapter [A]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_static_curve.html).

#### plot_tree_1d



```
plot_tree_1d(tree, X, y, *, y_true=None, feature_name=’x’)
```

A tree with one input, drawn as a tree: one small panel per node. Described in chapter [A]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_tree_1d.html).



|  |
|---|
| Parameter | Meaning |
|  |
|  |
|  |  |
| tree | fitted HingingHyperplaneTree with one input |
| X | array-like of shape (n_samples, 1) |
| y | array-like of shape (n_samples,) |
| y_true | Noise-free values, drawn as a dashed line. (array-like of shape (n_samples,)) |
| feature_name | Label of the horizontal axes. (str; default "x") |
|  |
|  |
|  |
|  |

Returns The matplotlib figure..

#### style



```
style()
```

Context manager with the chart settings used in the documentation. Explained in chapter [3]; also used in chapter [1], chapter [2], chapter [4], chapter [5]. Worked example: section [2.7], section [3.6], section [4.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html).

Returns A matplotlib.rc_context object, for use in a with statement..

### D.24 hingekit.utilities

Helper exported at the top level of the package.

#### rmse



```
rmse(y_true, y_pred)
```

Root mean squared error. Explained in chapter [13]; also used in chapter [2], chapter [3], chapter [4], chapter [5]. Worked example: section [2.7], section [3.6], section [4.5]. [Online reference](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html).
