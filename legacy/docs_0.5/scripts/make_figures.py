"""Regenerate the figures of the documentation in docs/img.

Run:  python scripts/make_figures.py

Every example is run with ``--plot`` in a temporary folder and the PNG files it saves
are copied to ``docs/img``.  The benchmark figure is drawn from
``benchmarks/results/benchmark.md``.  Needs matplotlib; takes about two minutes.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parent.parent
TARGET = ROOT / "docs" / "img"
SHORT = {
    "Hinge tree, depth 3": "Hinge tree, depth 3",
    "Additive hinge model, 4 hinges": "Additive hinge, 4 hinges",
    "Additive hinge model, 8 hinges": "Additive hinge, 8 hinges",
    "CART, at least 10 samples per leaf": "CART",
    "Linear regression": "Linear regression",
    "Gradient boosting (black box)": "Gradient boosting",
}


def run_examples() -> list[str]:
    """Run every example with --plot and collect the figures it saves."""
    saved = []
    env = {**os.environ, "MPLBACKEND": "Agg"}
    with tempfile.TemporaryDirectory() as folder:
        for script in sorted((ROOT / "examples").glob("0*.py")):
            subprocess.run(
                [sys.executable, str(script), "--plot"],
                cwd=folder,
                env=env,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            print(f"ran {script.name}")
        for figure in sorted(Path(folder).glob("*.png")):
            shutil.copy(figure, TARGET / figure.name)
            saved.append(figure.name)
    return saved


def benchmark_figure() -> str:
    """Bar chart of the test errors in benchmarks/results/benchmark.md."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from hingekit import plotting

    table: dict[str, list[tuple[str, float, float]]] = {}
    for line in (ROOT / "benchmarks" / "results" / "benchmark.md").read_text().splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) >= 5 and cells[1] in SHORT:
            table.setdefault(cells[0], []).append(
                (SHORT[cells[1]], float(cells[3]), float(cells[4]))
            )
    with plotting.style():
        fig, axes = plt.subplots(
            1, len(table), figsize=(11.0, 3.4), layout="constrained", sharey=True
        )
        for ax, (dataset, rows) in zip(axes, table.items(), strict=True):
            names = [name for name, _, _ in rows][::-1]
            values = [value for _, value, _ in rows][::-1]
            spread = [s for _, _, s in rows][::-1]
            colors = [
                plotting.COLORS[0] if "hinge" in name.lower() else plotting.REFERENCE
                for name in names
            ]
            ax.barh(names, values, color=colors, height=0.62)
            ax.errorbar(
                values,
                names,
                xerr=spread,
                fmt="none",
                ecolor=plotting.INK,
                elinewidth=0.9,
                capsize=2,
            )
            for name, value, s in zip(names, values, spread, strict=True):
                ax.annotate(
                    f"{value:.3f}",
                    (value + s, name),
                    xytext=(4, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=7.5,
                )
            ax.set_xlim(0, max(v + s for v, s in zip(values, spread, strict=True)) * 1.28)
            ax.set_title(dataset)
            ax.set_xlabel("test RMSE")
            ax.grid(axis="x")
            ax.set_axisbelow(True)
        handles = [
            plt.Rectangle((0, 0), 1, 1, color=plotting.COLORS[0]),
            plt.Rectangle((0, 0), 1, 1, color=plotting.REFERENCE),
        ]
        fig.legend(
            handles,
            ["models of the package", "reference models"],
            loc="outside upper center",
            ncols=2,
        )
        fig.savefig(TARGET / "benchmark.png", dpi=150)
    plt.close("all")
    return "benchmark.png"


def main() -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    saved = [*run_examples(), benchmark_figure()]
    print(f"{len(saved)} figures in {TARGET.relative_to(ROOT)}: " + ", ".join(saved))


if __name__ == "__main__":
    main()
