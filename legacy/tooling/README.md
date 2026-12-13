# Configuration files to put in place

Three configuration files of the project are kept here, because the tool that wrote this
folder is not allowed to create them at their active locations. Copy them once:

```bash
mkdir -p .github/workflows
cp tooling/ci.yml .github/workflows/ci.yml
cp tooling/pre-commit-config.yaml .pre-commit-config.yaml
```

and save the following as `mkdocs.yml` in the project folder:

```yaml
site_name: hingekit
site_description: Interpretable regression models - hinge models and rule bases
docs_dir: docs
use_directory_urls: false
theme:
  name: material
  features:
    - navigation.sections
    - navigation.top
    - content.code.copy
  palette:
    - scheme: default
      primary: indigo
      toggle:
        icon: material/weather-night
        name: Dark mode
    - scheme: slate
      primary: indigo
      toggle:
        icon: material/weather-sunny
        name: Light mode
markdown_extensions:
  - admonition
  - tables
  - toc:
      permalink: true
  - pymdownx.highlight
  - pymdownx.superfences
  - pymdownx.arithmatex:
      generic: true
extra_javascript:
  - https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js
nav:
  - Home: index.md
  - Getting started: getting-started.md
  - Concepts: concepts.md
  - User guide:
      - Hinging hyperplane tree: guide/hinge-tree.md
      - Additive hinge model: guide/additive-model.md
      - Constraints: guide/constraints.md
      - Dynamic models: guide/dynamic-models.md
      - Predictive control: guide/predictive-control.md
      - Neural networks as rule bases: guide/neural-network-rules.md
      - Support vector regression as a rule base: guide/support-vector-rules.md
  - Examples: examples.md
  - Benchmarks: benchmarks.md
  - API reference: api.md
  - Background and literature: background.md
```

The archive `hingekit-0.2.0.zip` already contains all three in place, together with the
built HTML documentation (`site/index.html`) and the distribution files (`dist/`). Once the
files are in place this folder can be deleted.
