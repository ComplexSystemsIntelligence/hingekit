"""From a fitted model to a model in use.

A model that leaves the notebook needs four things that the fit itself does
not give.

* **A stable file format.**  :func:`save_model` writes a hinge model as plain
  JSON with a schema number: readable without Python, safe to load (no code
  is executed, unlike with pickle), and diffable in version control.
* **A way to run elsewhere.**  :func:`to_onnx` exports the prediction as an
  ONNX graph; :func:`to_milp` writes the model as the constraints of a
  mixed-integer linear programme, so that an optimiser can search over its
  inputs (:func:`optimize_output`).
* **A watch on its inputs.**  A piecewise-linear model knows which of its
  regions a sample falls into.  :class:`DriftMonitor` compares how new data
  fill the regions with how the training data did, and flags samples outside
  the range the model has seen.
* **A way to follow the process.**  :class:`RecursiveUpdater` re-estimates the
  local linear models sample by sample with recursive least squares, without
  moving the structure of the model.

:func:`model_card` writes down what was fitted, on what, and how it behaves.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import Bounds, LinearConstraint, milp

from ._utils import FloatArray, add_intercept, rmse
from .adaptive import AdaptiveHingeRegressor, BasisFunction
from .additive import AdditiveHingeRegressor
from .analysis import linear_regions, region_ids
from .classify import AdditiveHingeClassifier, HingeTreeClassifier
from .ensemble import HingeBoostingRegressor
from .general import DCHingeRegressor, GeneralizedHingeRegressor, MaxAffineRegressor
from .hinge import HingeFunction, HingeNode, HingingHyperplaneTree
from .lattice import EHHRegressor, MultiOutputHingeRegressor, PARCRegressor

__all__ = [
    "DriftMonitor",
    "MILPModel",
    "RecursiveUpdater",
    "from_dict",
    "load_model",
    "model_card",
    "optimize_output",
    "save_model",
    "to_dict",
    "to_milp",
    "to_onnx",
]

SCHEMA = 1
_CLASSES: dict[str, type] = {
    cls.__name__: cls
    for cls in (
        HingingHyperplaneTree,
        AdditiveHingeRegressor,
        GeneralizedHingeRegressor,
        MaxAffineRegressor,
        DCHingeRegressor,
        AdaptiveHingeRegressor,
        AdditiveHingeClassifier,
        HingeTreeClassifier,
        HingeBoostingRegressor,
        EHHRegressor,
        PARCRegressor,
        MultiOutputHingeRegressor,
    )
}
# models whose fitted state is a handful of arrays and numbers
_SIMPLE: dict[str, tuple[str, ...]] = {
    "EHHRegressor": (
        "coef_",
        "intercept_",
        "alpha_",
        "feature_importances_",
        "selected_features_",
    ),
    "PARCRegressor": ("planes_", "separator_", "n_regions_", "n_iter_"),
    "MultiOutputHingeRegressor": ("hinges_", "coef_", "cost_", "_single"),
}


# --------------------------------------------------------------------------------------
# JSON
# --------------------------------------------------------------------------------------
def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return None  # a RandomState instance and the like are not stored


def _tree_state(model: HingingHyperplaneTree) -> dict[str, Any]:
    return {
        "nodes": [
            {
                "depth": n.depth,
                "n_samples": n.n_samples,
                "theta": n.hinge.theta.tolist(),
                "kind": n.hinge.kind,
                "sse": n.sse,
                "rmse": n.rmse,
                "condition": n.condition,
                "left": None if n.left is None else n.left.node_id,
                "right": None if n.right is None else n.right.node_id,
            }
            for n in model.nodes_
        ]
    }


def _tree_restore(model: HingingHyperplaneTree, state: dict[str, Any]) -> None:
    nodes = [
        HingeNode(
            i,
            r["depth"],
            r["n_samples"],
            HingeFunction(np.array(r["theta"]), r["kind"]),
            r["sse"],
            r["rmse"],
            r["condition"],
        )
        for i, r in enumerate(state["nodes"])
    ]
    for node, r in zip(nodes, state["nodes"], strict=True):
        if r["left"] is not None:
            node.left, node.right = nodes[r["left"]], nodes[r["right"]]
    model.tree_ = nodes[0]
    model.nodes_ = nodes
    model.leaves_ = [n for n in nodes if n.is_leaf]
    model.n_nodes_, model.n_leaves_ = len(nodes), len(model.leaves_)
    model.depth_ = max(n.depth for n in nodes)
    model.n_iter_ = 0


def to_dict(model: Any) -> dict[str, Any]:
    """A fitted hinge model as a dictionary of plain numbers, lists and strings."""
    from . import __version__

    name = type(model).__name__
    if name not in _CLASSES:
        raise TypeError(f"{name} cannot be stored; supported: {sorted(_CLASSES)}.")
    state: dict[str, Any]
    if isinstance(model, HingeTreeClassifier):
        state = {
            "classes": model.classes_,
            "nodes": [
                {
                    "depth": node.depth,
                    "n_samples": node.n_samples,
                    "counts": node.counts,
                    "theta": None if node.hinge is None else node.hinge.theta,
                    "kind": None if node.hinge is None else node.hinge.kind,
                    "left": None if node.left is None else node.left.node_id,
                    "right": None if node.right is None else node.right.node_id,
                    "present": node.present,
                    "coef": None if node.model is None else node.model.coef_,
                    "intercept": None if node.model is None else node.model.intercept_,
                }
                for node in model.nodes_
            ],
        }
    elif name in _SIMPLE:
        state = {attr: getattr(model, attr) for attr in _SIMPLE[name]}
        if name == "EHHRegressor":
            state["nodes"] = [[[int(f), float(k)] for f, k in node] for node in model.nodes_]
    elif isinstance(model, HingingHyperplaneTree):
        state = _tree_state(model)
    elif isinstance(model, AdditiveHingeRegressor):
        state = {
            "linear": model.linear_,
            "hinges": model.hinges_,
            "signs": model.signs_,
            "cost": model.cost_,
        }
    elif isinstance(model, (GeneralizedHingeRegressor, MaxAffineRegressor, DCHingeRegressor)):
        state = {
            "pieces": [p.tolist() for p in model.pieces_],
            "signs": model.signs_,
            "cost": model.cost_,
        }
    elif isinstance(model, AdaptiveHingeRegressor):
        state = {
            "basis": [[list(b.features), list(b.knots), list(b.directions)] for b in model.basis_],
            "coef": model.coef_,
            "gcv": model.gcv_,
            "feature_importances": model.feature_importances_,
        }
    elif isinstance(model, AdditiveHingeClassifier):
        state = {
            "classes": model.classes_,
            "hinges": model.hinges_,
            "signs": model.signs_,
            "output_weights": model.output_weights_,
            "linear": model.linear_,
            "loss": model.loss_,
        }
    else:
        assert isinstance(model, HingeBoostingRegressor)
        state = {
            "init": model.init_,
            "train_score": model.train_score_,
            "estimators": [_tree_state(t) for t in model.estimators_],
        }
    return {
        "format": "hingekit-model",
        "schema": SCHEMA,
        "hingekit_version": __version__,
        "type": name,
        "params": _jsonable(model.get_params(deep=False)),
        "n_features_in": int(model.n_features_in_),
        "feature_names": _jsonable(getattr(model, "feature_names_in_", None)),
        "state": _jsonable(state),
    }


def from_dict(data: dict[str, Any]) -> Any:
    """Rebuild a model from the dictionary :func:`to_dict` wrote."""
    if data.get("format") != "hingekit-model":
        raise ValueError("Not a hingekit model.")
    if int(data.get("schema", -1)) > SCHEMA:
        raise ValueError(
            f"The file has schema {data['schema']}; this version of hingekit reads up to {SCHEMA}."
        )
    cls = _CLASSES[data["type"]]
    params = dict(data["params"])
    for key in ("constraints", "equality_constraints"):
        if params.get(key) is not None:
            params[key] = (np.array(params[key][0]), np.array(params[key][1]))
    model = cls(**params)
    model.n_features_in_ = int(data["n_features_in"])
    if data.get("feature_names") is not None:
        model.feature_names_in_ = np.array(data["feature_names"], dtype=object)
    s = data["state"]
    if cls is HingeTreeClassifier:
        from sklearn.linear_model import LogisticRegression

        from .classify import _ClassNode

        model.classes_ = np.asarray(s["classes"])
        built = []
        for i, item in enumerate(s["nodes"]):
            node = _ClassNode(
                i, item["depth"], item["n_samples"], np.asarray(item["counts"], float)
            )
            if item["theta"] is not None:
                node.hinge = HingeFunction(np.asarray(item["theta"], float), item["kind"])
            if item["present"] is not None:
                node.present = np.asarray(item["present"], dtype=int)
            if item["coef"] is not None:
                logistic = LogisticRegression(C=model.C, max_iter=500)
                logistic.coef_ = np.asarray(item["coef"], float)
                logistic.intercept_ = np.asarray(item["intercept"], float)
                logistic.classes_ = node.present
                logistic.n_features_in_ = int(data["n_features_in"])
                node.model = logistic
            built.append(node)
        for node, item in zip(built, s["nodes"], strict=True):
            if item["left"] is not None:
                node.left, node.right = built[item["left"]], built[item["right"]]
        model.tree_, model.nodes_ = built[0], built
        model.n_leaves_ = sum(n.left is None for n in built)
        model.depth_ = max(n.depth for n in built)
    elif data["type"] in _SIMPLE:
        for attr in _SIMPLE[data["type"]]:
            value = s[attr]
            setattr(model, attr, np.array(value) if isinstance(value, list) else value)
        if data["type"] == "EHHRegressor":
            model.nodes_ = [tuple((int(f), float(k)) for f, k in node) for node in s["nodes"]]
            model.selected_features_ = model.selected_features_.astype(int)
            model.coef_ = model.coef_.reshape(-1)
    elif cls is HingingHyperplaneTree:
        _tree_restore(model, s)
    elif cls is AdditiveHingeRegressor:
        model.linear_, model.hinges_ = np.array(s["linear"]), np.array(s["hinges"])
        model.hinges_ = model.hinges_.reshape(-1, model.n_features_in_ + 1)
        model.signs_, model.cost_, model.n_iter_ = np.array(s["signs"]), s["cost"], 0
    elif cls in (GeneralizedHingeRegressor, MaxAffineRegressor, DCHingeRegressor):
        model.pieces_ = [np.array(p) for p in s["pieces"]]
        model.signs_, model.cost_ = np.array(s["signs"]), s["cost"]
    elif cls is AdaptiveHingeRegressor:
        model.basis_ = [BasisFunction(tuple(f), tuple(k), tuple(d)) for f, k, d in s["basis"]]
        model.coef_, model.gcv_ = np.array(s["coef"]), s["gcv"]
        model.feature_importances_ = np.array(s["feature_importances"])
        model.selected_features_ = np.flatnonzero(model.feature_importances_ > 0)
    elif cls is AdditiveHingeClassifier:
        model.classes_ = np.array(s["classes"])
        model.hinges_ = np.array(s["hinges"]).reshape(-1, model.n_features_in_ + 1)
        model.signs_ = np.array(s["signs"])
        model.output_weights_ = np.array(s["output_weights"]).reshape(len(model.classes_), -1)
        model.linear_, model.loss_ = np.array(s["linear"]), s["loss"]
    else:
        model.init_, model.train_score_ = s["init"], np.array(s["train_score"])
        model.estimators_ = []
        for tree_state in s["estimators"]:
            tree = HingingHyperplaneTree(max_depth=params["max_depth"])
            tree.n_features_in_ = model.n_features_in_
            _tree_restore(tree, tree_state)
            model.estimators_.append(tree)
    return model


def save_model(model: Any, path: str | Path) -> Path:
    """Write a fitted hinge model as JSON; returns the path."""
    path = Path(path)
    path.write_text(json.dumps(to_dict(model), indent=1), encoding="utf-8")
    return path


def load_model(path: str | Path) -> Any:
    """Read a model that :func:`save_model` wrote."""
    return from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# --------------------------------------------------------------------------------------
# ONNX
# --------------------------------------------------------------------------------------
def to_onnx(model: Any, path: str | Path | None = None, *, opset: int = 18) -> Any:
    """Export the prediction of a hinge model as an ONNX graph.

    Supported: :class:`HingingHyperplaneTree`, :class:`AdditiveHingeRegressor`,
    the generalised hinge models and :class:`AdditiveHingeClassifier` (whose
    graph returns the class probabilities).  The graph takes a float32 tensor
    ``X`` of shape ``(n_samples, n_features)`` and returns ``Y``; it computes
    in single precision, so its output agrees with ``predict`` to about six
    digits.

    Needs the optional dependency ``onnx`` (``pip install hingekit[onnx]``).

    Returns
    -------
    The ``onnx.ModelProto``; it is also written to ``path`` if one is given.
    """
    try:
        import onnx
        from onnx import TensorProto, helper, numpy_helper
    except ImportError as exc:  # pragma: no cover
        raise ImportError("to_onnx needs the package 'onnx'.") from exc

    n = int(model.n_features_in_)
    nodes: list[Any] = []
    inits: list[Any] = []
    counter = [0]

    def const(array: Any, dtype: Any = np.float32) -> str:
        counter[0] += 1
        name = f"c{counter[0]}"
        inits.append(numpy_helper.from_array(np.asarray(array, dtype=dtype), name))
        return name

    def op(kind: str, inputs: list[str], **attrs: Any) -> str:
        counter[0] += 1
        out = f"t{counter[0]}"
        nodes.append(helper.make_node(kind, inputs, [out], **attrs))
        return out

    def affine(theta: FloatArray) -> str:
        theta = np.atleast_2d(theta)
        return op("Gemm", ["X", const(theta[:, :-1]), const(theta[:, -1])], transB=1)

    def reduce(kind: str, tensor: str) -> str:
        return op(kind, [tensor, const([1], np.int64)], keepdims=1)

    def tree_value(tree: Any) -> str:
        zero = const([0.0])
        terms: list[str] = []

        def walk(node: HingeNode, mask: str | None) -> None:
            planes = affine(node.hinge.theta)
            if node.left is None or node.right is None:
                value = reduce("ReduceMax" if node.hinge.kind == "max" else "ReduceMin", planes)
                terms.append(value if mask is None else op("Mul", [value, mask]))
                return
            d = node.hinge.theta[0] - node.hinge.theta[1]
            h = affine(d if node.hinge.kind == "max" else -d)
            first = op("Cast", [op("GreaterOrEqual", [h, zero])], to=TensorProto.FLOAT)
            second = op("Sub", [const([1.0]), first])
            walk(node.left, first if mask is None else op("Mul", [mask, first]))
            walk(node.right, second if mask is None else op("Mul", [mask, second]))

        walk(tree.tree_, None)
        return terms[0] if len(terms) == 1 else op("Sum", terms)

    out_shape: list[Any] = [None, 1]
    if isinstance(model, AdditiveHingeRegressor):
        units = op("Relu", [affine(model.signs_[:, None] * model.hinges_)])
        total = op("MatMul", [units, const(model.signs_[:, None])])
        result = op("Add", [affine(model.linear_), total])
    elif isinstance(model, (GeneralizedHingeRegressor, MaxAffineRegressor, DCHingeRegressor)):
        parts = [
            reduce("ReduceMax" if s > 0 else "ReduceMin", affine(W))
            for W, s in zip(model.pieces_, model.signs_, strict=True)
        ]
        result = parts[0] if len(parts) == 1 else op("Sum", parts)
    elif isinstance(model, AdditiveHingeClassifier):
        units = op("Relu", [affine(model.hinges_)])
        scores = op(
            "Add", [op("MatMul", [units, const(model.output_weights_.T)]), affine(model.linear_)]
        )
        result = op("Softmax", [scores], axis=1)
        out_shape = [None, len(model.classes_)]
    elif isinstance(model, HingingHyperplaneTree):
        result = tree_value(model)
    elif isinstance(model, HingeBoostingRegressor):
        stages = [tree_value(tree) for tree in model.estimators_]
        total = stages[0] if len(stages) == 1 else op("Sum", stages)
        result = op("Add", [op("Mul", [total, const([model.learning_rate])]), const([model.init_])])
    elif isinstance(model, (AdaptiveHingeRegressor, EHHRegressor)):
        # every term is a minimum of one-input hinges max(0, s (x_j - c))
        if isinstance(model, AdaptiveHingeRegressor):
            terms_ = [
                (tuple(zip(b.features, b.knots, b.directions, strict=True)), float(w))
                for b, w in zip(model.basis_, model.coef_, strict=True)
            ]
            offset = sum(w for factors, w in terms_ if not factors)
        else:
            terms_ = [
                (tuple((f, k, 1) for f, k in node), float(w))
                for node, w in zip(model.nodes_, model.coef_, strict=True)
            ]
            offset = float(model.intercept_)
        pieces = []
        for degree in sorted({len(factors) for factors, _ in terms_ if factors}):
            group = [(factors, w) for factors, w in terms_ if len(factors) == degree]
            layers = []
            for position in range(degree):
                theta = np.zeros((len(group), n + 1))
                for row, (factors, _) in enumerate(group):
                    feature, knot, direction = factors[position]
                    theta[row, feature], theta[row, -1] = direction, -direction * knot
                layers.append(op("Relu", [affine(theta)]))
            value = layers[0] if degree == 1 else op("Min", layers)
            pieces.append(op("MatMul", [value, const(np.array([[w] for _, w in group]))]))
        base = op("Add", [op("Mul", [reduce("ReduceSum", "X"), const([0.0])]), const([offset])])
        result = op("Sum", [base, *pieces])
    elif isinstance(model, PARCRegressor):
        scores = affine(model.separator_)
        winner = op(
            "Cast",
            [op("GreaterOrEqual", [scores, reduce("ReduceMax", scores)])],
            to=TensorProto.FLOAT,
        )
        chosen = reduce("ReduceSum", op("Mul", [affine(model.planes_), winner]))
        result = op("Div", [chosen, reduce("ReduceSum", winner)])
    elif isinstance(model, MultiOutputHingeRegressor):
        width = n + 1
        units = op("Relu", [affine(model.hinges_)])
        result = op(
            "Add",
            [
                op("MatMul", [units, const(model.coef_[:, width:].T)]),
                affine(model.coef_[:, :width]),
            ],
        )
        out_shape = [None, int(model.coef_.shape[0])]
    else:
        raise TypeError(f"{type(model).__name__} cannot be exported to ONNX.")
    nodes.append(helper.make_node("Identity", [result], ["Y"]))
    graph = helper.make_graph(
        nodes,
        f"hingekit_{type(model).__name__}",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, n])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, out_shape)],
        initializer=inits,
    )
    proto = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", opset)], producer_name="hingekit"
    )
    proto.ir_version = min(proto.ir_version, 9)
    onnx.checker.check_model(proto)
    if path is not None:
        onnx.save(proto, str(path))
    return proto


# --------------------------------------------------------------------------------------
# Mixed-integer linear programmes
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MILPModel:
    """A hinge model as the constraints of a mixed-integer linear programme.

    The variables are ``[x_1 .. x_n, y, auxiliary ...]``.  Every point
    ``(x, y)`` that satisfies ``lower <= A @ v <= upper`` and the bounds, with
    the variables marked in ``integrality`` taking the values 0 or 1, has
    ``y = model.predict(x)``.  The arrays can be handed to any solver; SciPy's
    is used by :func:`optimize_output`.
    """

    A: FloatArray
    lower: FloatArray
    upper: FloatArray
    lb: FloatArray
    ub: FloatArray
    integrality: np.ndarray
    n_features: int

    @property
    def n_variables(self) -> int:
        return int(self.A.shape[1])

    @property
    def n_binaries(self) -> int:
        return int(self.integrality.sum())

    @property
    def y_index(self) -> int:
        return self.n_features


def _interval(row: FloatArray, low: FloatArray, high: FloatArray) -> tuple[float, float]:
    """Range of ``row[:-1] @ x + row[-1]`` over the box."""
    w = row[:-1]
    lo = float(np.sum(np.where(w > 0, w * low, w * high)) + row[-1])
    hi = float(np.sum(np.where(w > 0, w * high, w * low)) + row[-1])
    return lo, hi


def to_milp(model: Any, bounds: ArrayLike) -> MILPModel:
    """Write a hinge model as mixed-integer linear constraints over a box.

    A sum of hinges gets one binary variable per hinge (the unit is on or
    off); a tree gets one per linear piece (the point lies in that piece).
    The big-M constants are computed from ``bounds`` by interval arithmetic,
    so they are as small as the box allows.

    Parameters
    ----------
    model : fitted HingingHyperplaneTree or AdditiveHingeRegressor
    bounds : array-like of shape (n_features, 2)
        Lower and upper limit of every input.
    """
    n = int(model.n_features_in_)
    box = np.asarray(bounds, dtype=float)
    if box.shape != (n, 2):
        raise ValueError(f"bounds must have shape ({n}, 2).")
    low, high = box[:, 0], box[:, 1]
    rows: list[tuple[dict[int, float], float, float]] = []
    if isinstance(model, AdditiveHingeRegressor):
        K = model.hinges_.shape[0]
        n_var = n + 1 + 2 * K
        h0, z0 = n + 1, n + 1 + K
        lb = np.concatenate([low, [-np.inf], np.zeros(K), np.zeros(K)])
        ub = np.concatenate([high, [np.inf], np.full(K, np.inf), np.ones(K)])
        out: dict[int, float] = {n: 1.0}
        for j in range(n):
            out[j] = -float(model.linear_[j])
        for k in range(K):
            a = model.signs_[k] * model.hinges_[k]  # the unit is max(0, a @ x_e)
            L, U = _interval(a, low, high)
            ax = {j: float(a[j]) for j in range(n)}
            h, z = h0 + k, z0 + k
            rows.append(({h: 1.0, **{j: -v for j, v in ax.items()}}, float(a[-1]), np.inf))
            rows.append(
                ({h: 1.0, **{j: -v for j, v in ax.items()}, z: -L}, -np.inf, float(a[-1]) - L)
            )  # h <= a - L (1 - z)
            rows.append(({h: 1.0, z: -max(U, 0.0)}, -np.inf, 0.0))  # h <= U z
            out[h] = -float(model.signs_[k])
        rows.append((out, float(model.linear_[-1]), float(model.linear_[-1])))
        integrality = np.zeros(n_var, dtype=int)
        integrality[z0:] = 1
    elif isinstance(model, HingingHyperplaneTree):
        regions = [r for r in linear_regions(model, bounds=box)]
        R = len(regions)
        n_var = n + 1 + R
        lb = np.concatenate([low, [-np.inf], np.zeros(R)])
        ub = np.concatenate([high, [np.inf], np.ones(R)])
        rows.append(({n + 1 + r: 1.0 for r in range(R)}, 1.0, 1.0))
        values = [_interval(np.append(r.coef, r.intercept), low, high) for r in regions]
        y_low, y_high = min(v[0] for v in values), max(v[1] for v in values)
        for r, region in enumerate(regions):
            z = n + 1 + r
            for a_row, b in zip(region.A, region.b, strict=True):
                _, hi = _interval(np.append(a_row, -b), low, high)
                big = max(hi, 0.0)  # a x - b <= big (1 - z)
                rows.append(
                    ({**{j: float(a_row[j]) for j in range(n)}, z: big}, -np.inf, float(b) + big)
                )
            lo_r, hi_r = values[r]
            up, down = y_high - lo_r, hi_r - y_low
            fit = {n: 1.0, **{j: -float(region.coef[j]) for j in range(n)}}
            rows.append(({**fit, z: up}, -np.inf, region.intercept + up))
            rows.append(({**fit, z: -down}, region.intercept - down, np.inf))
        integrality = np.zeros(n_var, dtype=int)
        integrality[n + 1 :] = 1
    else:
        raise TypeError("to_milp supports HingingHyperplaneTree and AdditiveHingeRegressor.")
    A = np.zeros((len(rows), n_var))
    lower, upper = np.empty(len(rows)), np.empty(len(rows))
    for i, (entries, lo, hi) in enumerate(rows):
        for col, value in entries.items():
            A[i, col] = value
        lower[i], upper[i] = lo, hi
    return MILPModel(A, lower, upper, lb, ub, integrality, n)


def optimize_output(
    model: Any,
    bounds: ArrayLike,
    *,
    maximize: bool = False,
    constraints: tuple[ArrayLike, ArrayLike] | None = None,
    time_limit: float = 60.0,
) -> dict[str, Any]:
    """Find the input at which a hinge model is smallest (or largest) on a box.

    The model is written as a mixed-integer linear programme (:func:`to_milp`)
    and solved to proven optimality.  ``constraints = (A, b)`` adds linear
    conditions ``A @ x <= b`` on the inputs, for example a budget.

    Returns
    -------
    dict with ``x``, ``y`` (the optimal value), ``optimal`` and the number of
    binary variables ``n_binaries``.  The optimum of a tree can lie on the
    boundary between two leaves, where the tree jumps: ``y`` is then the value
    of the better of the two pieces, which ``predict`` returns on one side of
    the boundary only.
    """
    problem = to_milp(model, bounds)
    cost = np.zeros(problem.n_variables)
    cost[problem.y_index] = -1.0 if maximize else 1.0
    cons = [LinearConstraint(problem.A, problem.lower, problem.upper)]
    if constraints is not None:
        A_user = np.atleast_2d(np.asarray(constraints[0], dtype=float))
        padded = np.zeros((A_user.shape[0], problem.n_variables))
        padded[:, : problem.n_features] = A_user
        cons.append(LinearConstraint(padded, -np.inf, np.asarray(constraints[1], dtype=float)))
    result = milp(
        cost,
        constraints=cons,
        integrality=problem.integrality,
        bounds=Bounds(problem.lb, problem.ub),
        options={"time_limit": time_limit},
    )
    if result.x is None:
        raise RuntimeError(f"The solver returned no solution: {result.message}")
    x = result.x[: problem.n_features]
    return {
        "x": x,
        "y": float(result.x[problem.y_index]),
        "optimal": bool(result.status == 0),
        "n_binaries": problem.n_binaries,
    }


# --------------------------------------------------------------------------------------
# Monitoring
# --------------------------------------------------------------------------------------
class DriftMonitor:
    """Watch how new data fill the regions of a piecewise-linear model.

    The regions of a hinge model are a partition of the input space that was
    fitted to the training data: where the process changes its behaviour,
    there is a boundary.  The share of samples per region is therefore a
    compact description of the operating conditions, and it is compared here
    between the reference (training) data and new data.

    Parameters
    ----------
    model : fitted hinge model
    psi_threshold : float, default=0.25
        Population stability index above which the occupancy of the regions
        counts as changed (0.1 and 0.25 are the customary levels for "some"
        and "marked" change).
    margin : float, default=0.05
        Fraction of the range of an input by which a new value may lie
        outside the reference range before it counts as extrapolation.

    Attributes
    ----------
    regions_ : ndarray of str
        Labels of the regions the reference data visit.
    reference_share_ : ndarray
        Share of the reference samples in each of them.
    low_, high_ : ndarray
        Range of every input in the reference data.
    """

    def __init__(self, model: Any, *, psi_threshold: float = 0.25, margin: float = 0.05) -> None:
        self.model = model
        self.psi_threshold = psi_threshold
        self.margin = margin

    def fit(self, X: ArrayLike) -> DriftMonitor:
        """Record how the reference data ``X`` fill the regions."""
        X = np.asarray(X, dtype=float)
        ids = region_ids(self.model, X)
        self.regions_, counts = np.unique(ids, return_counts=True)
        self.reference_share_ = counts / counts.sum()
        self.low_, self.high_ = X.min(axis=0), X.max(axis=0)
        self.n_reference_ = X.shape[0]
        return self

    def extrapolation(self, X: ArrayLike) -> np.ndarray:
        """Boolean mask of the samples the model has no data for.

        A sample extrapolates if an input lies outside the reference range
        (by more than the margin) or if it falls in a region that no
        reference sample visited.
        """
        X = np.asarray(X, dtype=float)
        pad = self.margin * (self.high_ - self.low_)
        outside = np.any((self.low_ - pad > X) | (self.high_ + pad < X), axis=1)
        unseen = ~np.isin(region_ids(self.model, X), self.regions_)
        return outside | unseen

    def check(self, X: ArrayLike) -> dict[str, Any]:
        """Compare new data with the reference.

        Returns
        -------
        dict with

        * ``psi``: population stability index of the region occupancy,
        * ``reference_share``, ``new_share``: share per region, with a last
          entry for the regions the reference never visited,
        * ``unseen_share``: share of new samples in such regions,
        * ``out_of_range_share``: share of new samples outside the reference
          range, and ``out_of_range_by_feature``,
        * ``drift``: whether ``psi`` exceeds the threshold,
        * ``extrapolation_share``: share of samples flagged by
          :meth:`extrapolation`.
        """
        X = np.asarray(X, dtype=float)
        ids = region_ids(self.model, X)
        counts = np.array([np.sum(ids == r) for r in self.regions_], dtype=float)
        unseen = float(X.shape[0] - counts.sum())
        new = np.append(counts, unseen) / X.shape[0]
        ref = np.append(self.reference_share_, 0.0)
        floor = 0.5 / max(self.n_reference_, X.shape[0])
        p, q = np.maximum(ref, floor), np.maximum(new, floor)
        psi = float(np.sum((q - p) * np.log(q / p)))
        pad = self.margin * (self.high_ - self.low_)
        outside = (self.low_ - pad > X) | (self.high_ + pad < X)
        return {
            "psi": psi,
            "drift": bool(psi > self.psi_threshold),
            "reference_share": ref,
            "new_share": new,
            "unseen_share": unseen / X.shape[0],
            "out_of_range_share": float(np.any(outside, axis=1).mean()),
            "out_of_range_by_feature": outside.mean(axis=0),
            "extrapolation_share": float(self.extrapolation(X).mean()),
        }


class RecursiveUpdater:
    """Follow a slowly changing process by recursive least squares.

    The structure of the model stays as it was identified: the splits of a
    tree and the positions of the hinges of a sum do not move.  What is
    re-estimated, one sample at a time and with exponential forgetting, is
    the part of the model that is linear in its parameters:

    * for a :class:`HingingHyperplaneTree`, the plane of the linear piece a
      sample falls into;
    * for an :class:`AdditiveHingeRegressor`, the linear part and the
      amplitude of every hinge.

    Parameters
    ----------
    model : fitted HingingHyperplaneTree or AdditiveHingeRegressor
        Updated in place.
    forgetting : float, default=0.995
        Forgetting factor in (0, 1]; a sample that is ``1 / (1 - forgetting)``
        steps old has lost most of its weight.
    initial_covariance : float, default=1.0
        Scale of the initial covariance, in standardised regressors.  Larger
        values let the first samples move the parameters more.
    X_reference : array-like, optional
        Data that define the scaling of the regressors; without it the first
        batch passed to :meth:`partial_fit` is used.
    max_trace : float, "auto" or None, default="auto"
        Forgetting stops while the trace of a covariance matrix exceeds this
        limit.  Otherwise the matrix grows exponentially as long as the inputs
        stay constant, and the next informative sample spoils the model.
        ``"auto"`` is ten times the initial trace; ``None`` removes the limit.
    """

    def __init__(
        self,
        model: Any,
        *,
        forgetting: float = 0.995,
        initial_covariance: float = 1.0,
        X_reference: ArrayLike | None = None,
        max_trace: float | str | None = "auto",
    ) -> None:
        if isinstance(max_trace, str) and max_trace != "auto":
            raise ValueError("max_trace must be a number, 'auto' or None.")
        if not 0.0 < forgetting <= 1.0:
            raise ValueError(f"forgetting must lie in (0, 1], got {forgetting}.")
        if not isinstance(model, (HingingHyperplaneTree, AdditiveHingeRegressor)):
            raise TypeError("RecursiveUpdater supports the hinge tree and the additive model.")
        self.model = model
        self.forgetting = forgetting
        self.initial_covariance = initial_covariance
        self.max_trace = max_trace
        self._P: dict[Any, FloatArray] = {}
        self._mean: FloatArray | None = None
        self._scale: FloatArray | None = None
        self.n_updates_ = 0
        if X_reference is not None:
            self._set_scaling(np.asarray(X_reference, dtype=float))

    def _set_scaling(self, X: FloatArray) -> None:
        self._mean = X.mean(axis=0)
        scale = X.std(axis=0)
        self._scale = np.where(scale > 0, scale, 1.0)

    def _rls(self, key: Any, phi: FloatArray, theta: FloatArray, error: float) -> FloatArray:
        P = self._P.get(key)
        if P is None:
            P = self.initial_covariance * np.eye(phi.size)
        if self.max_trace is None:
            limit = np.inf
        elif isinstance(self.max_trace, str):
            limit = 10.0 * self.initial_covariance * phi.size
        else:
            limit = float(self.max_trace)
        lam = 1.0 if np.trace(P) > limit else self.forgetting
        gain = P @ phi / (lam + phi @ P @ phi)
        P = (P - np.outer(gain, phi @ P)) / lam
        self._P[key] = 0.5 * (P + P.T)
        return theta + gain * error

    def partial_fit(self, X: ArrayLike, y: ArrayLike) -> RecursiveUpdater:
        """Update the model with the samples ``(X, y)``, in the order given."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float).ravel()
        if self._mean is None:
            self._set_scaling(X)
        assert self._mean is not None and self._scale is not None
        model = self.model
        if isinstance(model, HingingHyperplaneTree):
            # Planes are updated in standardised coordinates, where one covariance
            # scale suits all inputs.
            T = np.eye(X.shape[1] + 1)
            T[:-1, :-1] = np.diag(1.0 / self._scale)
            T[-1, :-1] = -self._mean / self._scale  # theta_orig = T @ theta_std
            T_inv = np.linalg.inv(T)
            for x, target in zip(X, y, strict=True):
                leaf = model.nodes_[int(model._route(x[None, :])[0])]
                side = (
                    0 if leaf.hinge.is_linear or leaf.hinge.first_plane_active(x[None, :])[0] else 1
                )
                phi = np.append((x - self._mean) / self._scale, 1.0)
                theta_s = T_inv @ leaf.hinge.theta[side]
                error = float(target - phi @ theta_s)
                theta_s = self._rls((leaf.node_id, side), phi, theta_s, error)
                theta = leaf.hinge.theta.copy()
                theta[side] = T @ theta_s
                if leaf.hinge.is_linear:
                    theta[1 - side] = theta[side]
                leaf.hinge = HingeFunction(theta, leaf.hinge.kind)
                self.n_updates_ += 1
        else:
            n1 = X.shape[1] + 1
            T = np.eye(n1)
            T[:-1, :-1] = np.diag(1.0 / self._scale)
            T[-1, :-1] = -self._mean / self._scale
            if not hasattr(self, "_params"):
                # The positions of the hinges are frozen at the first call; the state is
                # the linear part and one amplitude per hinge, in scaled regressors.
                self._W, self._s = model.hinges_.copy(), model.signs_.copy()
                reach = np.abs(add_intercept(X) @ self._W.T).mean(axis=0)
                self._unit_scale = np.maximum(reach, 1e-12)
                self._params = np.concatenate([np.linalg.solve(T, model.linear_), self._unit_scale])
            W0, s0 = self._W, self._s
            for x, target in zip(X, y, strict=True):
                units = s0 * np.maximum(s0 * (W0 @ np.append(x, 1.0)), 0.0) / self._unit_scale
                phi = np.concatenate([np.append((x - self._mean) / self._scale, 1.0), units])
                error = float(target - phi @ self._params)
                self._params = self._rls("additive", phi, self._params, error)
                self.n_updates_ += 1
            model.linear_ = T @ self._params[:n1]
            amplitude = self._params[n1:] / self._unit_scale
            flip = amplitude < 0
            model.signs_ = np.where(flip, -s0, s0)
            model.hinges_ = np.abs(amplitude)[:, None] * W0 * np.where(flip, -1.0, 1.0)[:, None]
        return self


# --------------------------------------------------------------------------------------
# Model card
# --------------------------------------------------------------------------------------
def model_card(
    model: Any,
    X: ArrayLike,
    y: ArrayLike,
    *,
    name: str = "Hinge model",
    feature_names: list[str] | None = None,
    target_name: str = "y",
    intended_use: str = "",
    X_test: ArrayLike | None = None,
    y_test: ArrayLike | None = None,
) -> str:
    """A short description of a fitted regression model, as Markdown.

    The card states what the model is, how large it is, how it performs on
    the data given, the range of the inputs it was fitted on, and what its
    local linear models say about every input.
    """
    from . import __version__
    from .interpret import feature_importance, local_sensitivity

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    names = feature_names or [f"x{j + 1}" for j in range(X.shape[1])]
    n_regions = len(np.unique(region_ids(model, X)))
    lines = [
        f"# {name}",
        "",
        f"- Model: `{type(model).__name__}` (hingekit {__version__}), described {date.today()}",
        f"- Target: {target_name}; inputs: {', '.join(names)}",
        f"- Linear regions visited by the data: {n_regions}",
    ]
    if intended_use:
        lines.append(f"- Intended use: {intended_use}")
    lines += ["", "## Performance", "", "| Data | Samples | RMSE | R² |", "|---|---|---|---|"]
    sets = [("training", X, y)]
    if X_test is not None and y_test is not None:
        sets.append(("test", np.asarray(X_test, dtype=float), np.asarray(y_test, dtype=float)))
    for label, Xs, ys in sets:
        pred = model.predict(Xs)
        ss = float(np.sum((ys - ys.mean()) ** 2))
        r2 = 1.0 - float(np.sum((ys - pred) ** 2)) / ss if ss > 0 else float("nan")
        lines.append(f"| {label} | {Xs.shape[0]} | {rmse(ys, pred):.4g} | {r2:.3f} |")
    importance = feature_importance(model, X)
    sens = local_sensitivity(model, X)
    lines += [
        "",
        "## Inputs",
        "",
        "The local coefficient of an input is the change of the output per unit of the "
        "input inside one region.",
        "",
        "| Input | Range in the data | Importance | Local coefficient: min | mean | max |",
        "|---|---|---|---|---|---|",
    ]
    for j, feature in enumerate(names):
        lines.append(
            f"| {feature} | {X[:, j].min():.4g} to {X[:, j].max():.4g} | {importance[j]:.2f} | "
            f"{sens['min'][j]:.3g} | {sens['mean'][j]:.3g} | {sens['max'][j]:.3g} |"
        )
    lines += [
        "",
        "## Limits",
        "",
        "- Outside the ranges above the model extrapolates its outermost linear pieces.",
        "- A region that holds few samples has a local model with little support; "
        "see `DriftMonitor` for watching the regions in use.",
    ]
    return "\n".join(lines) + "\n"
