"""hingekit: models built from hinging hyperplanes, from identification to use.

A hinge function is the maximum or the minimum of two hyperplanes; the
rectified linear unit is the special case in which one plane is zero.  Every
model of the package is built from hinges, so every model is piecewise linear:
inside a region it is an ordinary linear model that can be read, checked
against what is known, and handed to a controller or an optimiser.

Models
    :class:`HingingHyperplaneTree` (also :data:`HingeTreeRegressor`),
    :class:`AdditiveHingeRegressor`, :class:`GeneralizedHingeRegressor`,
    :class:`MaxAffineRegressor`, :class:`DCHingeRegressor`,
    :class:`AdaptiveHingeRegressor`, :class:`HingeBoostingRegressor`,
    :class:`AdditiveHingeClassifier`, :class:`HingeTreeClassifier`,
    :class:`EHHRegressor`, :class:`PARCRegressor`,
    :class:`MultiOutputHingeRegressor`.
Model size
    :mod:`hingekit.selection`: pruning of trees, information criteria,
    cross-validated choice of the size.
One hinge
    :func:`fit_hinge` (constrained fuzzy c-regression),
    :func:`fit_hinge_classical` (hinge finding and its damped Newton form),
    :func:`fit_hinges_global` (mixed-integer programming).
Prior knowledge
    :mod:`hingekit.constraints`.
Analysis and reading
    :mod:`hingekit.analysis`, :mod:`hingekit.interpret`,
    :class:`FuzzyHingeModel`.
Dynamic systems and control
    :class:`NARXModel`, :func:`narx_regressors`, :func:`free_run`,
    :class:`PredictiveController`, :class:`HammersteinModel`,
    :class:`WienerModel`, :func:`fit_simulation`.
Uncertainty
    :mod:`hingekit.uncertainty`: conformal prediction intervals, confidence
    bands of the local models, monitoring of the prediction error.
Models in use
    :mod:`hingekit.mlops`: JSON files, ONNX, mixed-integer programmes, drift
    monitoring, recursive updating, model cards.
"""

from . import (
    analysis,
    constraints,
    control,
    datasets,
    dynamics,
    fuzzy,
    interpret,
    lattice,
    mlops,
    ols,
    processes,
    selection,
    structured,
    uncertainty,
)
from ._utils import rmse
from .adaptive import AdaptiveHingeRegressor, BasisFunction
from .additive import AdditiveHingeRegressor
from .analysis import (
    Region,
    continuity_gaps,
    extrema,
    linear_regions,
    lipschitz_constant,
    region_ids,
    region_table,
    verify_monotone,
)
from .classify import AdditiveHingeClassifier, HingeTreeClassifier
from .control import PredictiveController, arx_step_response, local_linear_model, run_closed_loop
from .dynamics import NARXModel, arx_properties, free_run, narx_regressors, select_orders
from .ensemble import HingeBoostingRegressor
from .fuzzy import FuzzyHingeModel
from .general import DCHingeRegressor, GeneralizedHingeRegressor, MaxAffineRegressor
from .globalfit import GlobalHingeFit, fit_hinges_global
from .hinge import (
    HingeFit,
    HingeFunction,
    HingeNode,
    HingeTreeRegressor,
    HingingHyperplaneTree,
    fit_hinge,
)
from .hingefinding import fit_hinge_classical
from .interpret import (
    describe_additive,
    feature_importance,
    hinge_similarity,
    local_sensitivity,
    merge_hinges,
    prune_hinges,
    rank_hinges,
)
from .lattice import EHHRegressor, MultiOutputHingeRegressor, PARCRegressor
from .mlops import (
    DriftMonitor,
    RecursiveUpdater,
    load_model,
    model_card,
    optimize_output,
    save_model,
    to_milp,
    to_onnx,
)
from .ols import OLSResult, error_reduction_ratios, forward_selection
from .selection import information_criteria, prune_tree, pruning_path, select_size
from .structured import HammersteinModel, WienerModel, fit_simulation
from .uncertainty import ConformalIntervals, PerformanceMonitor, local_confidence_band

__version__ = "1.0.1"

__all__ = [
    "AdaptiveHingeRegressor",
    "AdditiveHingeClassifier",
    "AdditiveHingeRegressor",
    "BasisFunction",
    "ConformalIntervals",
    "DCHingeRegressor",
    "DriftMonitor",
    "EHHRegressor",
    "FuzzyHingeModel",
    "GeneralizedHingeRegressor",
    "GlobalHingeFit",
    "HammersteinModel",
    "HingeBoostingRegressor",
    "HingeFit",
    "HingeFunction",
    "HingeNode",
    "HingeTreeClassifier",
    "HingeTreeRegressor",
    "HingingHyperplaneTree",
    "MaxAffineRegressor",
    "MultiOutputHingeRegressor",
    "NARXModel",
    "OLSResult",
    "PARCRegressor",
    "PerformanceMonitor",
    "PredictiveController",
    "RecursiveUpdater",
    "Region",
    "WienerModel",
    "__version__",
    "analysis",
    "arx_properties",
    "arx_step_response",
    "constraints",
    "continuity_gaps",
    "control",
    "datasets",
    "describe_additive",
    "dynamics",
    "error_reduction_ratios",
    "extrema",
    "feature_importance",
    "fit_hinge",
    "fit_hinge_classical",
    "fit_hinges_global",
    "fit_simulation",
    "forward_selection",
    "free_run",
    "fuzzy",
    "hinge_similarity",
    "information_criteria",
    "interpret",
    "lattice",
    "linear_regions",
    "lipschitz_constant",
    "load_model",
    "local_confidence_band",
    "local_linear_model",
    "local_sensitivity",
    "merge_hinges",
    "mlops",
    "model_card",
    "narx_regressors",
    "ols",
    "optimize_output",
    "processes",
    "prune_hinges",
    "prune_tree",
    "pruning_path",
    "rank_hinges",
    "region_ids",
    "region_table",
    "rmse",
    "run_closed_loop",
    "save_model",
    "select_orders",
    "select_size",
    "selection",
    "structured",
    "to_milp",
    "to_onnx",
    "uncertainty",
    "verify_monotone",
]
