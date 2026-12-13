"""How should the additive hinge model (a shallow ReLU network) be started?

Run:  python benchmarks/starts.py
      python benchmarks/starts.py --data my_table.csv --name mydata

Four ways of starting the fit are compared: one random start, the best of five random
starts, one start from a hinging hyperplane tree, and the best of one tree start and
four random starts.  Every variant is fitted 15 times (five-fold cross-validation,
three repetitions) with a separate seed for every fit, so that the random starts
differ between fits.  Tables with more than ``--max-samples`` rows are subsampled.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
from benchmark import read_table
from sklearn.datasets import make_friedman1
from sklearn.model_selection import KFold

from hingekit import AdditiveHingeRegressor, rmse
from hingekit.datasets import make_sinc_surface

HERE = Path(__file__).parent
VARIANTS = {
    "1 random": {"n_restarts": 1, "init": "random"},
    "5 random": {"n_restarts": 5, "init": "random"},
    "1 tree": {"n_restarts": 1, "init": "tree"},
    "1 tree + 4 random": {"n_restarts": 5, "init": "tree"},
}
REPETITIONS, FOLDS = 3, 5


def summary(results: dict[str, dict[str, list[float]]]) -> str:
    """The table of the documentation and, under it, what the table shows in numbers."""
    labels = list(VARIANTS)
    lines = [
        "| Data set | Hinges | " + " | ".join(labels) + " | Time, 5 random | Time, 1 tree |",
        "|---|---|" + "---|" * (len(labels) + 2),
    ]
    error: list[float] = []  # one tree start against five random starts, in per cent
    share: list[float] = []  # its fitting time, in per cent of theirs
    beats_one = beats_five = mixed_best = 0
    for row in dict.fromkeys(key.rsplit("|", 1)[0] for key in results):
        name, n_hinges = row.split("|")
        cells = {
            label: results[f"{row}|{label}"] for label in labels if f"{row}|{label}" in results
        }
        if len(cells) < len(labels):
            continue
        means = {label: float(np.mean(cell["test"])) for label, cell in cells.items()}
        seconds = {label: float(np.mean(cell["seconds"])) for label, cell in cells.items()}
        best = min(means, key=lambda label: means[label])
        shown = [
            (f"**{means[label]:.3f}**" if label == best else f"{means[label]:.3f}")
            + f" ({np.std(cells[label]['test']):.3f})"
            for label in labels
        ]
        times = [f"{seconds[label]:.1f}" for label in ("5 random", "1 tree")]
        lines.append(f"| {name} | {n_hinges} | " + " | ".join(shown + times) + " |")
        error.append(100.0 * (means["1 tree"] / means["5 random"] - 1.0))
        share.append(100.0 * seconds["1 tree"] / seconds["5 random"])
        beats_one += means["1 tree"] < means["1 random"]
        beats_five += means["1 tree"] < means["5 random"]
        mixed_best += best == "1 tree + 4 random"
    if error:
        n_rows = len(error)

        def signed(value: float) -> str:
            return f"{abs(value):.0f} % {'lower' if value < 0 else 'higher'}"

        lines += [
            "",
            f"One tree start against one random start: lower test RMSE in {beats_one} of the"
            f" {n_rows} rows.",
            "",
            f"One tree start against the best of five random starts: lower test RMSE in"
            f" {beats_five} of the {n_rows} rows, between {signed(min(error))} and"
            f" {signed(max(error))}, in {min(share):.0f} to {max(share):.0f} % of the time.",
            "",
            f"One tree start with four random starts: the lowest test RMSE of the four in"
            f" {mixed_best} of the {n_rows} rows.",
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, action="append", default=[], help="CSV table")
    parser.add_argument("--name", action="append", default=[], help="label for a --data table")
    parser.add_argument("--sets", default="Friedman,Sinc surface", help="generated sets to use")
    parser.add_argument("--hinges", default="4,8")
    parser.add_argument("--max-samples", type=int, default=3000)
    parser.add_argument("--output", type=Path, default=HERE / "results" / "starts.json")
    parser.add_argument(
        "--summary", action="store_true", help="only rewrite the table from the saved results"
    )
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    table = args.output.with_suffix(".md")
    if args.summary:
        table.write_text(summary(json.loads(args.output.read_text())))
        print(table.read_text())
        return

    generated = {
        "Friedman": lambda: make_friedman1(3000, noise=1.0, random_state=0),
        "Sinc surface": lambda: make_sinc_surface(3000, noise=0.05, random_state=0),
    }
    sets = {name: generated[name]() for name in args.sets.split(",") if name in generated}
    for index, path in enumerate(args.data):
        label = args.name[index] if index < len(args.name) else path.name.split(".")[0]
        sets[label] = read_table(path)

    results: dict[str, dict[str, list[float]]] = {}
    for name, (X, y) in sets.items():
        if len(X) > args.max_samples:
            keep = np.random.default_rng(0).choice(len(X), args.max_samples, replace=False)
            X, y = X[keep], y[keep]
        for n_hinges in (int(k) for k in args.hinges.split(",")):
            for label, settings in VARIANTS.items():
                test, seconds = [], []
                for repetition in range(REPETITIONS):
                    folds = KFold(FOLDS, shuffle=True, random_state=repetition).split(X)
                    for fold, (a, b) in enumerate(folds):
                        model = AdditiveHingeRegressor(
                            n_hinges, random_state=1000 * repetition + fold, **settings
                        )
                        start = time.perf_counter()
                        model.fit(X[a], y[a])
                        seconds.append(time.perf_counter() - start)
                        test.append(rmse(y[b], model.predict(X[b])))
                results[f"{name}|{n_hinges}|{label}"] = {"test": test, "seconds": seconds}
                print(
                    f"{name:14s} K={n_hinges} {label:18s} test {np.mean(test):.3f}"
                    f" (sd {np.std(test):.3f})  {np.mean(seconds):.1f} s",
                    flush=True,
                )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results))
    table.write_text(summary(results))
    print(f"\nWritten to {args.output} and {table}")


if __name__ == "__main__":
    main()
