# Contributing

## Setting up

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,docs]"
```

## Checks

Every change should pass the same checks as the continuous integration:

```bash
ruff check .                # lint
ruff format --check .       # formatting
mypy src                    # types
pytest --cov                # tests, with coverage
python scripts/check_docs.py  # the documentation against the code
mkdocs build --strict       # documentation
```

`pre-commit install` runs the lint and format checks before every commit.

## Conventions

- **Interface.** Estimators follow the scikit-learn conventions: parameters are stored
  unchanged in `__init__`, validated in `fit`, and fitted attributes end in an
  underscore. `tests/test_sklearn_api.py` runs scikit-learn's estimator checks; add a
  new estimator to the list there.
- **Units.** Reported parameters are in the units of the data, intercept last.
  Standardisation is internal.
- **Docstrings.** NumPy style. `docs/api.md` is generated from them:
  `python scripts/generate_api.py`.
- **Documentation examples.** `python scripts/check_docs.py` runs every Python block in
  `docs` and in the README, and it holds the text to the code. What the examples print
  is recorded in `examples/output`, the benchmarks write their tables to
  `benchmarks/results`, and the documentation marks what it quotes from them:

  ```markdown
  <!-- output: 03_constraints -->          before a block of output
  <!-- numbers: 03_constraints -->         before a paragraph, a list, a table or a caption
  <!-- numbers: benchmarks/results/benchmark.md; also 3000 -->
  ```

  Every number of a marked passage has to occur in the source it names, to the digits
  quoted; `also` lists numbers that are not results. Put a marker before every passage
  that quotes a result. When behaviour changes, run `python scripts/check_docs.py
  --update` on the platform named in `examples/output/PLATFORM.txt`: it records the
  outputs anew and reports every passage that no longer agrees. On another platform the
  script lists what differs and fails only on the documentation itself.
- **Figures.** The figures in `docs/img` are saved by the examples when they are run with
  `--plot`. `python scripts/make_figures.py` runs all of them and refreshes the folder.
  Draw with `hingekit.plotting.style()` and the palette `plotting.COLORS`, and give the
  same model the same colour in every figure.
- **Tests.** A new feature comes with tests of its behaviour and of its input
  validation. Tests must not depend on the network.

## Layout

```text
src/hingekit/       the package
tests/              unit tests
examples/           runnable scripts quoted in the documentation
benchmarks/         benchmark script and its results
docs/               user guide (MkDocs)
scripts/            maintenance scripts
```

## Releasing

1. Update `CHANGELOG.md` and the version in `pyproject.toml`, `src/hingekit/__init__.py`
   and `CITATION.cff`.
2. `python -m build` and check the contents of the archives in `dist/`.
3. Tag the commit with the version number.
