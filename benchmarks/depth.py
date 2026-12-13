"""Accuracy of the hinging hyperplane tree against its depth.

Run:  python benchmarks/depth.py

The two generated data sets of ``benchmark.py`` in the same shuffled ten-fold
cross-validation, with trees of depth 3 to 6.  The table is written to
``results/depth.md``.
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.datasets import make_friedman1
from sklearn.model_selection import KFold

from hingekit import HingingHyperplaneTree, rmse
from hingekit.datasets import make_sinc_surface

HERE = Path(__file__).parent
DEPTHS = (3, 4, 5, 6)


def evaluate(X: np.ndarray, y: np.ndarray, depth: int, folds: int) -> tuple[float, str]:
    """Mean test RMSE and the range of the number of leaves over the folds."""
    errors, leaves = [], []
    for a, b in KFold(folds, shuffle=True, random_state=0).split(X):
        model = HingingHyperplaneTree(max_depth=depth, random_state=0).fit(X[a], y[a])
        errors.append(rmse(y[b], model.predict(X[b])))
        leaves.append(model.n_leaves_)
    size = str(min(leaves)) if min(leaves) == max(leaves) else f"{min(leaves)} to {max(leaves)}"
    return float(np.mean(errors)), size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--output", type=Path, default=HERE / "results" / "depth.md")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    sets = {
        "Sinc surface": make_sinc_surface(3000, noise=0.05, random_state=0),
        "Friedman": make_friedman1(3000, noise=1.0, random_state=0),
    }
    lines = [
        "| Depth | " + " | ".join(f"{name}: test RMSE | Leaves" for name in sets) + " |",
        "|---|" + "---|---|" * len(sets),
    ]
    for depth in DEPTHS:
        start = time.perf_counter()
        cells = []
        for X, y in sets.values():
            error, size = evaluate(X, y, depth, args.folds)
            cells += [f"{error:.3f}", size]
        lines.append(f"| {depth} | " + " | ".join(cells) + " |")
        print(f"{lines[-1]}   ({time.perf_counter() - start:.0f} s)", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n")
    print(f"\nWritten to {args.output}")


if __name__ == "__main__":
    main()
