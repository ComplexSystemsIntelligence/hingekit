> hingekit requires Python 3.10 or newer and depends on NumPy, SciPy and scikit-learn.

Source: https://complexsystemsintelligence.github.io/hingekit/installation.html

# Installation

`hingekit` requires Python 3.10 or newer and depends on NumPy, SciPy and scikit-learn.

```bash
pip install hingekit

```

## Optional extras

```bash
pip install "hingekit[plot]"   # matplotlib, for hingekit.plotting
pip install "hingekit[onnx]"   # onnx, for the ONNX export
pip install "hingekit[dev]"    # everything, plus pytest, ruff, mypy, build and twine

```

## From source

```bash
git clone https://github.com/ComplexSystemsIntelligence/hingekit.git
cd hingekit
pip install -e ".[dev]"
pytest

```
