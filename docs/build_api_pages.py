"""Generate docs/api/*.rst (autosummary stubs) from the public API of every module."""

from __future__ import annotations

import importlib
import inspect
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent / "api"
ROOT.mkdir(exist_ok=True)

SECTIONS = [
    ("hingekit.hinge", "Hinges and hinge trees", "Identification by fuzzy clustering with a crossing constraint; the tree estimator."),
    ("hingekit.hingefinding", "Classical hinge finding", "Breiman's hinge-finding algorithm and its damped Newton form."),
    ("hingekit.globalfit", "Global identification", "Mixed-integer programme with a proven optimum for small problems."),
    ("hingekit.additive", "Sums of hinges", "Breiman's additive model, a one-hidden-layer ReLU network with a linear path."),
    ("hingekit.general", "Generalised hinges", "Max-affine, difference-of-convex and generalised hinging hyperplane models."),
    ("hingekit.lattice", "EHH, PARC and shared hinges", "The EHH network, PARC and the multi-output model with shared hinges."),
    ("hingekit.adaptive", "Adaptive hinges", "Adaptive hinging hyperplanes with input selection and an ANOVA decomposition."),
    ("hingekit.ensemble", "Boosting", "Boosted ensembles of shallow hinge trees."),
    ("hingekit.classify", "Classification", "Additive and tree-structured hinge classifiers."),
    ("hingekit.selection", "Model size", "Pruning of trees, information criteria, cross-validated choice of the size."),
    ("hingekit.constraints", "Constraints", "Prior knowledge as linear conditions on the local models."),
    ("hingekit.analysis", "Analysis of regions", "Linear regions, exact extrema, monotonicity, Lipschitz constant, continuity."),
    ("hingekit.interpret", "Interpretation", "Ranking, pruning and merging of hinges; sensitivities and importances."),
    ("hingekit.ols", "Orthogonal least squares", "Error reduction ratios and forward selection."),
    ("hingekit.fuzzy", "Fuzzy view", "Rules, membership functions, the soft tree and the map of hinges."),
    ("hingekit.dynamics", "Dynamic models", "NARX regressors, free-run simulation, local ARX properties, order selection."),
    ("hingekit.structured", "Structured dynamics", "Hammerstein and Wiener models; fitting a model to its free run."),
    ("hingekit.control", "Predictive control", "Model predictive controller scheduled by the local linear models."),
    ("hingekit.uncertainty", "Uncertainty", "Conformal intervals by region, confidence bands, monitoring of the prediction error."),
    ("hingekit.mlops", "Deployment", "JSON and ONNX export, mixed-integer export, drift monitor, recursive update, model card."),
    ("hingekit.processes", "Process simulators", "The water heater and the pH neutralisation process."),
    ("hingekit.datasets", "Data sets", "Synthetic benchmark data."),
    ("hingekit.plotting", "Plotting", "The figures of the book and the examples."),
]


def kind(obj):
    if inspect.isclass(obj):
        return "class"
    return "function" if callable(obj) else "data"


def main():
    index = ["API reference", "=" * 13, "",
             "The public API of ``hingekit`` by module. Estimators follow the scikit-learn conventions; every model "
             "exposes ``local_models(X)``, the linear model in force at each row, on which the analysis tools build. "
             "The notation is the one of the :doc:`book <../book>`.", "",
             ".. toctree::", "   :maxdepth: 1", ""]
    for modname, title, blurb in SECTIONS:
        mod = importlib.import_module(modname)
        names = list(getattr(mod, "__all__", []))
        if not names:
            names = [k for k, v in vars(mod).items() if not k.startswith("_")
                     and (inspect.isclass(v) or inspect.isfunction(v)) and getattr(v, "__module__", "") == modname]
        slug = modname.split(".")[-1]
        lines = [title, "=" * len(title), "", f".. currentmodule:: {modname}", "",
                 f".. automodule:: {modname}", "   :no-members:", "", blurb, ""]
        for heading, wanted, tmpl in [("Classes", "class", "autosummary/class.rst"),
                                      ("Functions", "function", "autosummary/function.rst")]:
            items = [n for n in names if kind(getattr(mod, n)) == wanted]
            if not items:
                continue
            lines += [heading, "-" * len(heading), "", ".. autosummary::", "   :toctree: generated/",
                      f"   :template: {tmpl}", ""]
            lines += [f"   {n}" for n in items] + [""]
        (ROOT / f"{slug}.rst").write_text("\n".join(lines))
        index.append(f"   {slug}")
    (ROOT / "utilities.rst").write_text("\n".join([
        "Utilities", "=========", "", ".. currentmodule:: hingekit", "",
        "Helper exported at the top level of the package.", "", ".. autosummary::", "   :toctree: generated/",
        "   :template: autosummary/function.rst", "", "   rmse", ""]))
    index.append("   utilities")
    (ROOT / "index.rst").write_text("\n".join(index) + "\n")
    print("api pages written")


def book_links():
    """One note per name: the chapters, worked examples and appendix entry that cover it."""
    import json

    book = ROOT.parent.parent / "book"
    chapters = {c["n"]: c for c in json.loads((book / "chapters.json").read_text(encoding="utf-8"))}
    xref = json.loads((book / "crossref.json").read_text(encoding="utf-8"))
    out = ROOT / "book_links"
    out.mkdir(exist_ok=True)
    up = "../../"

    def link(n, text=None):
        chapter = chapters[n]
        label = text or "Chapter {}, {}".format(n, chapter["title"])
        return "`{} <{}book/{}>`__".format(label, up, chapter["web"])

    for name, entry in xref.items():
        parts = []
        if entry["chapter"] is not None:
            text = f"Explained in {link(entry['chapter'])}"
            others = [n for n in entry["chapters"] if n != entry["chapter"]]
            if others:
                text += "; also used in " + ", ".join(link(n, f"Chapter {n}") for n in others)
            parts.append(text + ".")
        elif entry["appendix"] is not None:
            parts.append(f"Described in Appendix {entry['appendix']} of the `book <{up}book/index.html>`__.")
        if entry["worked"]:
            refs = ", ".join(f":ref:`sphx_glr_auto_examples_book_{stem}.py`" for stem in entry["worked"])
            parts.append(f"Worked examples with parameter studies: {refs}.")
        parts.append(f"All parameters are tabulated in Appendix D, *Parameter reference*, of the "
                     f"`PDF <{up}hingekit-book.pdf>`__.")
        body = ".. admonition:: In the book\n   :class: seealso\n\n   " + " ".join(parts) + "\n"
        (out / f"{entry['module']}.{name}.rst").write_text(body, encoding="utf-8")
    blurbs = {
        1: "the hinge, the rectified linear unit, the model family",
        2: "hinge finding, damped Newton, fuzzy clustering with a crossing constraint, the proven optimum",
        3: "structure, growing, reading, pruning, information criteria",
        4: "sums of hinges, convex and difference-of-convex models, several outputs, the number of hinges",
        5: "adaptive hinges, EHH networks, PARC, boosting",
        6: "monotonicity, gain bounds, shared dynamics",
        7: "class scores, bent boundaries, reading a classifier",
        8: "regions, exact answers, sensitivities, ranking and merging",
        9: "rules, one-input sets, similar gates, the tree without jumps",
        10: "NARX models, local linear models, Hammerstein and Wiener models, fitting to the free run, "
            "predictive control",
        11: "conformal intervals by region, confidence bands, error monitoring",
        12: "scikit-learn, JSON, model card, ONNX, mixed-integer export, drift monitoring, recursive updating",
        13: "the protocol, accuracy and cost, where hinge models are the wrong tool",
    }
    worked = {int(p.stem[2:4]): p.stem for p in (ROOT.parent.parent / "examples" / "book").glob("ch*.py")}
    lines = [".. list-table::", "   :header-rows: 1", "   :widths: 6 62 32", "",
             "   * - ", "     - Chapter", "     - Worked example"]
    for n, chapter in chapters.items():
        example = f":ref:`sphx_glr_auto_examples_book_{worked[n]}.py`" if n in worked else ""
        lines += [f"   * - {n}", f"     - `{chapter['title']} <book/{chapter['web']}>`__: {blurbs[n]}",
                  f"     - {example}"]
    (ROOT.parent / "book_contents.rst").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(xref)} book notes written")


if __name__ == "__main__":
    book_links()
    main()
