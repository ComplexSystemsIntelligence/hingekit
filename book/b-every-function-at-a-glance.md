# B Every function at a glance

> The table lists every public class and function of the package by module, with the first sentence of its documentation and the chapter or appendix that explains it.

Source: https://complexsystemsintelligence.github.io/hingekit/book/b-every-function-at-a-glance.html

## Appendix B
Every function at a glance

The table lists every public class and function of the package by module, with the first sentence of its documentation and the chapter or appendix that explains it. It is generated from the source, so it is complete for the version on the title page. Each name links to its entry in chapter [D], which gives the call, the parameters and the worked examples that use it. 

|  |
|---|
| Name | What it does | Ch. |
|  |
|  |
|  |  |  |

hingekit.hinge

|  |
|  |  |  |
| [HingeFit] | Result of fit_hinge. | [2] |
| [HingeFunction] | A pair of hyperplanes joined along their intersection. | [2] |
| [HingeNode] | One node of a HingingHyperplaneTree. | [13.4] |
| [HingingHyperplaneTree] | Binary regression tree whose nodes are hinging hyperplanes. | [3] |
| [fit_hinge] | Identify one hinging hyperplane by constrained fuzzy c-regression. | [2] |

hingekit.hingefinding

|  |
|  |  |  |
| [fit_hinge_classical] | Find one hinge by the hinge-finding algorithm or its damped Newton form. | [2] |

hingekit.globalfit

|  |
|  |  |  |
| [GlobalHingeFit] | Result of fit_hinges_global. | [13.4] |
| [fit_hinges_global] | Fit a plane plus a sum of hinges by minimising the sum of absolute errors. | [2] |

hingekit.additive

|  |
|  |  |  |
| [AdditiveHingeRegressor] | Sum of hinge functions fitted by nonlinear least squares. | [4] |

hingekit.general

|  |
|  |  |  |
| [DCHingeRegressor] | Difference of two convex piecewise-linear functions. | [4] |
| [GeneralizedHingeRegressor] | Sum of generalised hinges: every unit is the max or min of several planes. | [4] |
| [MaxAffineRegressor] | Convex (or concave) piecewise-linear regression: the maximum of n_pieces planes. | [4] |

hingekit.lattice

|  |
|  |  |  |
| [EHHRegressor] | Efficient hinging hyperplanes network with Lasso selection of its nodes. | [5] |
| [MultiOutputHingeRegressor] | A sum of hinges for several outputs that share the hinges. | [4] |
| [PARCRegressor] | Piecewise affine regression with a piecewise-linear partition (PARC). | [5] |

hingekit.adaptive

|  |
|  |  |  |
| [AdaptiveHingeRegressor] | Adaptive hinging hyperplanes (AHH): forward selection and backward deletion. | [5] |
| [BasisFunction] | min of one-dimensional hinges max(0, direction * (x[feature] - knot)). | [13.4] |

hingekit.ensemble

|  |
|  |  |  |
| [HingeBoostingRegressor] | Gradient boosting of hinging hyperplane trees for the squared error. | [5] |

hingekit.classify

|  |
|  |  |  |
| [AdditiveHingeClassifier] | Softmax classifier whose scores are sums of hinges. | [7] |
| [HingeTreeClassifier] | Tree with hinge splits and a logistic regression in every leaf. | [7] |

hingekit.selection

|  |
|  |  |  |
| [information_criteria] | AIC, BIC and GCV of a fitted model on the data it was fitted to. | [3] |
| [n_parameters] | Number of free parameters of a fitted hinge model. | [3] |
| [prune_tree] | Cut a hinge tree back to a member of its pruning sequence. | [3] |
| [pruning_path] | The cost-complexity pruning sequence of a fitted hinge tree. | [3] |
| [select_size] | Compare model sizes by cross-validation. | [4] |

hingekit.constraints

|  |
|  |  |  |
| [coefficient_bounds] | Keep the coefficient of one feature within [lower, upper] in both planes. | [6] |
| [combine] | Stack several (A, b) pairs of the same kind into one. | [6] |
| [gain_bounds] | Bound the steady-state gain of every local model of a NARX model. | [6] |
| [monotone] | Make the model non-decreasing (or non-increasing) in one feature. | [6] |
| [shared_coefficients] | Give both planes the same coefficients for the listed features. | [6] |

hingekit.analysis

|  |
|  |  |  |
| [Region] | A polyhedron A @ x <= b on which the model is coef @ x + intercept. | [8] |
| [continuity_gaps] | Size of the jumps of a hinge tree across its splits. | [8] |
| [extrema] | Smallest and largest value of the model on a box, and where they are taken. | [8] |
| [linear_regions] | The polyhedral regions of a hinge model and the linear model in each. | [8] |
| [lipschitz_constant] | Largest gradient norm over the regions. | [8] |
| [region_ids] | A label of the linear region every sample falls into, as an array of str. | [8] |
| [region_table] | One record per region: label, number of samples, and the local model. | [8] |
| [verify_monotone] | Check whether a model is monotone in one input. | [8] |

hingekit.interpret

|  |
|  |  |  |
| [describe_additive] | A sum of hinges as text: the plane, then one line per hinge. | [4] |
| [feature_importance] | Importance of every input, from the local linear models. | [8] |
| [hinge_similarity] | How alike the hinges of a model split the data, shape (n_hinges, n_hinges). | [8] |
| [local_sensitivity] | Summary of the local coefficients of a model over the samples X. | [8] |
| [merge_hinges] | Join hinges that make nearly the same split. | [8] |
| [prune_hinges] | Keep the most important hinges and re-estimate the amplitudes. | [8] |
| [rank_hinges] | Rank the hinges of a sum of hinges by their error reduction ratio. | [8] |

hingekit.ols

|  |
|  |  |  |
| [OLSResult] | Outcome of an OLS forward selection. | [13.4] |
| [error_reduction_ratios] | Error reduction ratio of every column, orthogonalised in the given order. | [8] |
| [forward_selection] | Rank regressors by greedy forward OLS. | [8] |

hingekit.fuzzy

|  |
|  |  |  |
| [FuzzyHingeModel] | A hinge model read, and softened, as a Takagi-Sugeno fuzzy model. | [9] |
| [gaussian_membership] | Gaussian membership function mu(x) = exp(-(x-z)2^ / (2sigma2^)). | [9] |
| [gaussian_similarity] | Distance-based similarity of two Gaussian fuzzy sets (Jin, 2000). | [9] |
| [interactive_or] | Interactive-or (i-or) of two membership degrees. | [9] |
| [interactive_or_reduce] | Apply interactive_or along axis. | [9] |
| [jaccard_similarity] | Set-theoretic similarity of two fuzzy sets sampled on a common grid. | [9] |
| [merge_similar_values] | Merge values that lie within max_distance of each other. | [9] |
| [sigmoid_membership] | Logistic membership function mu(x) = 1 / (1 + e-^(w x + b)). | [9] |

hingekit.dynamics

|  |
|  |  |  |
| [NARXModel] | A static regressor used as a dynamic model. | [10] |
| [arx_properties] | Gain, poles and time constants of y(k) = sum a_i y(k-i) + sum b_j u(k-d-j+1). | [10] |
| [free_run] | Simulate a NARX model on its own predictions (free run, parallel model). | [10] |
| [narx_regressors] | Arrange a measured series into NARX regressors and targets. | [10] |
| [select_orders] | Compare model orders by the free-run error on a validation record. | [10] |

hingekit.structured

|  |
|  |  |  |
| [HammersteinModel] | Static piecewise-linear nonlinearity of the input, then linear dynamics. | [10] |
| [WienerModel] | Linear dynamics, then a static piecewise-linear nonlinearity of its output. | [10] |
| [fit_simulation] | Re-estimate the planes of a fitted NARX hinge model on the free-run error. | [10] |

hingekit.control

|  |
|  |  |  |
| [PredictiveController] | Receding-horizon controller built on a NARX model and its local linearisation. | [10] |
| [arx_step_response] | Step response of the linear difference equation behind a NARX regressor. | [10] |
| [local_linear_model] | Affine model y coef @ x + intercept of a regressor around the point x. | [10] |
| [run_closed_loop] | Run controller against process along a setpoint sequence. | [10] |

hingekit.uncertainty

|  |
|  |  |  |
| [ConformalIntervals] | Prediction intervals of a fitted model by split conformal prediction. | [11] |
| [PerformanceMonitor] | Watch the prediction error of a model in use, region by region. | [11] |
| [local_confidence_band] | Half-width of the confidence band of the local linear model at X. | [11] |

hingekit.mlops

|  |
|  |  |  |
| [DriftMonitor] | Watch how new data fill the regions of a piecewise-linear model. | [12] |
| [MILPModel] | A hinge model as the constraints of a mixed-integer linear programme. | [13.4] |
| [RecursiveUpdater] | Follow a slowly changing process by recursive least squares. | [12] |
| [from_dict] | Rebuild a model from the dictionary to_dict wrote. | [12] |
| [load_model] | Read a model that save_model wrote. | [12] |
| [model_card] | A short description of a fitted regression model, as Markdown. | [12] |
| [optimize_output] | Find the input at which a hinge model is smallest (or largest) on a box. | [12] |
| [save_model] | Write a fitted hinge model as JSON; returns the path. | [12] |
| [to_dict] | A fitted hinge model as a dictionary of plain numbers, lists and strings. | [12] |
| [to_milp] | Write a hinge model as mixed-integer linear constraints over a box. | [12] |
| [to_onnx] | Export the prediction of a hinge model as an ONNX graph. | [12] |

hingekit.processes

|  |
|  |  |  |
| [PHProcess] | Neutralisation of acetic acid with sodium hydroxide in a stirred tank. | [A.6] |
| [WaterHeater] | Simulation model of a laboratory electrical water heater. | [10] |

hingekit.datasets

|  |
|  |  |  |
| [make_hammerstein] | Hammerstein system: a static nonlinearity followed by linear dynamics. | [A.6] |
| [make_hinge] | One-input data from a single hinge, y = max(0.8 x, -1.2 x + 1) plus noise. | [A.6] |
| [make_ph_process] | Identification record of the simulated pH process. | [A.6] |
| [make_piecewise_classes] | Two-input classification data with a piecewise-linear class boundary. | [7] |
| [make_sinc_surface] | Two-input radial sinc surface, y = sin(r)/r with r = sqrtx_12^ + x_22^. | [A.6] |
| [make_sine_product] | Two-input benchmark y = 3 sin(x1) sin(x2) on [-3, 3]2^ ("3DSin"). | [3] |
| [make_water_heater] | Identification record of the simulated electrical water heater. | [10] |

hingekit.plotting

|  |
|  |  |  |
| [plot_additive_units_1d] | An additive hinge model with one input, and the parts it is the sum of. | [13.4] |
| [plot_closed_loop] | Setpoint, controlled output and input of one or more closed-loop runs. | [10] |
| [plot_decision_regions_2d] | Predicted classes of a classifier with two inputs, with the data on top. | [7] |
| [plot_drift] | Share of the samples per region: reference data against new data. | [12] |
| [plot_error_reduction] | Bar chart of error reduction ratios on a logarithmic axis, most important first. | [8] |
| [plot_gate_map] | Scatter plot of the map returned by FuzzyHingeModel.gate_map. | [9] |
| [plot_hinge_tree_1d] | Data, model output and hinge positions of a tree with a single input. | [13.4] |
| [plot_intervals] | A prediction with its interval along one coordinate, optionally with data. | [11] |
| [plot_memberships] | The univariate fuzzy sets of the gates of a hinge model, one panel per input. | [9] |
| [plot_pruning_path] | Validation error along the pruning sequence of a tree. | [13.4] |
| [plot_regions_2d] | Map of the regions in which a model with two inputs is linear. | [3] |
| [plot_simulation] | Measured output and the output of one or more models over time. | [10] |
| [plot_static_curve] | Steady-state curves of several models over one input grid; the first is the reference. | [13.4] |
| [plot_tree_1d] | A tree with one input, drawn as a tree: one small panel per node. | [13.4] |
| [style] | Context manager with the chart settings used in the documentation. | [3] |

hingekit, top level

|  |
|  |  |  |
| [rmse] | Root mean squared error. | [13] |
|  |
|  |
|  |
|  |
