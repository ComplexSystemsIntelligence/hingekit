"""Cross-validated comparison of the hinge models with common references.

Run:  python benchmarks/benchmark.py
      python benchmarks/benchmark.py --data my_table.csv --name mydata

Without arguments two synthetic data sets are generated: Friedman's function (ten
inputs, five of them irrelevant, noise of standard deviation 1) and a radial sinc
surface.  ``--data`` adds a table of your own: comma-separated, one row per sample,
the target in the last column, an optional header line; ``.gz`` files are read
directly.  The option can be repeated; ``--no-synthetic`` leaves the generated sets out.

Every model is fitted with fixed settings (no tuning) in a shuffled ten-fold
cross-validation, and the mean training and test RMSE are reported.  Gradient
boosting is included as a black-box reference: it shows what accuracy is available
when the model does not have to be read.
"""

from __future__ import annotations

import argparse
import gzip
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.datasets import make_friedman1
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor

from hingekit import AdditiveHingeRegressor, HingingHyperplaneTree, rmse
from hingekit.datasets import make_sinc_surface

HERE = Path(__file__).parent
MODELS = {
    "Hinge tree, depth 3": HingingHyperplaneTree(max_depth=3, random_state=0),
    "Additive hinge model, 4 hinges": AdditiveHingeRegressor(4, random_state=0),
    "Additive hinge model, 8 hinges": AdditiveHingeRegressor(8, random_state=0),
    "CART, at least 10 samples per leaf": DecisionTreeRegressor(
        min_samples_leaf=10, random_state=0
    ),
    "Linear regression": LinearRegression(),
    "Gradient boosting (black box)": HistGradientBoostingRegressor(random_state=0),
}


def model_size(model: object) -> str:
    """Leaves of a tree, hinges of an additive model, empty otherwise."""
    if hasattr(model, "n_leaves_"):
        return f"{model.n_leaves_} leaves"
    if hasattr(model, "get_n_leaves"):
        return f"{model.get_n_leaves()} leaves"
    if hasattr(model, "hinges_"):
        return f"{len(model.hinges_)} hinges"
    return ""


def read_table(path: Path) -> tuple[np.ndarray, np.ndarray]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        lines = handle.read().splitlines()
    try:
        [float(cell) for cell in lines[0].split(",")]
    except ValueError:
        lines = lines[1:]  # a header line
    table = np.loadtxt(lines, delimiter=",", ndmin=2)
    return table[:, :-1], table[:, -1]


def evaluate(name: str, X: np.ndarray, y: np.ndarray, folds: int) -> list[str]:
    rows = []
    for label, prototype in MODELS.items():
        start = time.perf_counter()
        train, test, sizes = [], [], []
        for a, b in KFold(folds, shuffle=True, random_state=0).split(X):
            model = clone(prototype).fit(X[a], y[a])
            train.append(rmse(y[a], model.predict(X[a])))
            test.append(rmse(y[b], model.predict(X[b])))
            sizes.append(model_size(model))
        numbers = sorted({int(s.split()[0]) for s in sizes if s})
        unit = sizes[0].split()[1] if sizes[0] else ""
        size = (
            ""
            if not numbers
            else (
                f"{numbers[0]} {unit}"
                if len(numbers) == 1
                else f"{numbers[0]} to {numbers[-1]} {unit}"
            )
        )
        row = (
            f"| {name} | {label} | {np.mean(train):.3f} | {np.mean(test):.3f} "
            f"| {np.std(test):.3f} | {size} |"
        )
        rows.append(row)
        print(f"{row}   ({time.perf_counter() - start:.0f} s)", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, action="append", default=[], help="CSV table")
    parser.add_argument("--name", action="append", default=[], help="label for a --data table")
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--no-synthetic", action="store_true", help="only the --data tables")
    parser.add_argument("--output", type=Path, default=HERE / "results" / "benchmark.md")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    sets: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if not args.no_synthetic:
        sets["Friedman"] = make_friedman1(3000, noise=1.0, random_state=0)
        sets["Sinc surface"] = make_sinc_surface(3000, noise=0.05, random_state=0)
    for index, path in enumerate(args.data):
        label = args.name[index] if index < len(args.name) else path.name.split(".")[0]
        sets[label] = read_table(path)

    lines = [
        "| Data set | Model | Train RMSE | Test RMSE | Std. dev. over folds | Size |",
        "|---|---|---|---|---|---|",
    ]
    for name, (X, y) in sets.items():
        print(f"\n{name}: {X.shape[0]} samples, {X.shape[1]} inputs", flush=True)
        lines += evaluate(name, X, y, args.folds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n")
    print(f"\nWritten to {args.output}")


if __name__ == "__main__":
    main()
