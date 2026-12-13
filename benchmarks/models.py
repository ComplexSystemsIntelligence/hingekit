"""All regression models of the package on the same data, with fixed settings.

Run:  python benchmarks/models.py [--data file.csv --name Name ...]

Shuffled five-fold cross-validation; test RMSE (mean and standard deviation over the
folds) and fitting time.  Without arguments the three generated data sets are used.  A
CSV file is read as a table of numbers with the target in the last column.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import load_diabetes, make_friedman1
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor

from hingekit import (
    AdaptiveHingeRegressor,
    AdditiveHingeRegressor,
    DCHingeRegressor,
    EHHRegressor,
    HingeBoostingRegressor,
    HingingHyperplaneTree,
    PARCRegressor,
    prune_tree,
    rmse,
)
from hingekit.datasets import make_sinc_surface, make_sine_product


class PrunedHingeTree:
    """A tree grown to depth 4 and pruned on a quarter of the training data."""

    def fit(self, X, y):
        n = X.shape[0]
        cut = (3 * n) // 4
        tree = HingingHyperplaneTree(4, method="newton", random_state=0).fit(X[:cut], y[:cut])
        self.tree_ = prune_tree(tree, X_val=X[cut:], y_val=y[cut:], one_se=True)
        return self

    def predict(self, X):
        return self.tree_.predict(X)


MODELS = {
    "Hinge tree, depth 3 (clustering)": lambda: HingingHyperplaneTree(3, random_state=0),
    "Hinge tree, depth 3 (Newton)": lambda: HingingHyperplaneTree(
        3, method="newton", random_state=0
    ),
    "Sum of 8 hinges": lambda: AdditiveHingeRegressor(8, n_restarts=2, init="tree", random_state=0),
    "Difference of convex, 6 + 6": lambda: DCHingeRegressor(6, 6, n_restarts=3, random_state=0),
    "Hinge tree, depth 4, pruned": lambda: PrunedHingeTree(),
    "Adaptive hinges": lambda: AdaptiveHingeRegressor(),
    "Adaptive hinges, Lasso": lambda: AdaptiveHingeRegressor(31, pruning="lasso"),
    "EHH network": lambda: EHHRegressor(random_state=0),
    "PARC, 8 regions": lambda: PARCRegressor(8, random_state=0),
    "Boosted hinge trees, 100 x depth 1": lambda: HingeBoostingRegressor(100, random_state=0),
    "CART, at least 10 per leaf": lambda: DecisionTreeRegressor(
        min_samples_leaf=10, random_state=0
    ),
    "Linear regression": lambda: LinearRegression(),
    "Gradient boosting (black box)": lambda: GradientBoostingRegressor(random_state=0),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", action="append", default=[])
    parser.add_argument("--name", action="append", default=[])
    args = parser.parse_args()
    sets = {}
    if args.data:
        for path, name in zip(args.data, args.name, strict=True):
            table = np.loadtxt(path, delimiter=",", skiprows=1)
            sets[name] = (table[:, :-1], table[:, -1])
    else:
        sets["Friedman"] = make_friedman1(2000, noise=1.0, random_state=0)
        sets["Sine product"] = make_sine_product(2000, noise=0.1, random_state=0)
        sets["Sinc surface"] = make_sinc_surface(2000, noise=0.05, random_state=0)
        real = load_diabetes()  # the one real data set that ships with scikit-learn
        sets["Diabetes"] = (real.data, real.target)
    lines = ["| Model | " + " | ".join(sets) + " |", "|---|" + "---|" * len(sets)]
    times = ["| Model | " + " | ".join(sets) + " |", "|---|" + "---|" * len(sets)]
    rows = {name: [] for name in MODELS}
    seconds = {name: [] for name in MODELS}
    for X, y in sets.values():
        folds = list(KFold(5, shuffle=True, random_state=0).split(X))
        for name, make in MODELS.items():
            errors, start = [], time.perf_counter()
            for train, test in folds:
                errors.append(rmse(y[test], make().fit(X[train], y[train]).predict(X[test])))
            seconds[name].append((time.perf_counter() - start) / len(folds))
            rows[name].append(f"{np.mean(errors):.3f} ({np.std(errors):.3f})")
    for name in MODELS:
        lines.append(f"| {name} | " + " | ".join(rows[name]) + " |")
        times.append(f"| {name} | " + " | ".join(f"{s:.2f}" for s in seconds[name]) + " |")
    text = (
        "Test RMSE, mean (standard deviation) over five folds\n\n"
        + "\n".join(lines)
        + "\n\nFitting time per fold in seconds\n\n"
        + "\n".join(times)
        + "\n"
    )
    out = Path(__file__).parent / "results" / "models.md"
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
