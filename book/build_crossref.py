"""Map every public name of hingekit to the book chapters, the API page and the examples that use it.

The result, ``crossref.json``, is the single source of the links between the book,
the web edition, the API reference and the example gallery::

    python book/build_crossref.py
"""

from __future__ import annotations

import importlib
import inspect
import json
import pathlib
import re

import hingekit

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
DOCS = "https://complexsystemsintelligence.github.io/hingekit"
MODULES = [
    "hinge", "hingefinding", "globalfit", "additive", "general", "lattice", "adaptive", "ensemble",
    "classify", "selection", "constraints", "analysis", "interpret", "ols", "fuzzy", "dynamics",
    "structured", "control", "uncertainty", "mlops", "processes", "datasets", "plotting",
]


def public_names() -> dict[str, dict]:
    """Public classes and functions by name, with the module that defines them."""
    names: dict[str, dict] = {}
    for short in MODULES:
        module = importlib.import_module(f"hingekit.{short}")
        public = getattr(module, "__all__", None) or [
            key for key, value in vars(module).items()
            if not key.startswith("_") and (inspect.isclass(value) or inspect.isfunction(value))
            and getattr(value, "__module__", "") == module.__name__
        ]
        for key in public:
            obj = getattr(module, key)
            if not (inspect.isclass(obj) or inspect.isfunction(obj)) or key in names:
                continue
            names[key] = {
                "module": module.__name__,
                "kind": "class" if inspect.isclass(obj) else "function",
                "top_level": key in hingekit.__all__,
                "api": f"{DOCS}/api/generated/{module.__name__}.{key}.html",
            }
    names["rmse"] = {"module": "hingekit", "kind": "function", "top_level": True,
                     "api": f"{DOCS}/api/generated/hingekit.rmse.html"}
    return names


def main() -> None:
    chapters = json.loads((HERE / "chapters.json").read_text(encoding="utf-8"))
    names = public_names()
    texts = {}
    for chapter in chapters:
        text = (HERE / "chapters" / f"{chapter['file']}.tex").read_text(encoding="utf-8").replace("\\_", "_")
        scripts = sorted((ROOT / "examples" / "book").glob(f"ch{chapter['n']:02d}_*.py"))
        texts[chapter["n"]] = (text, [s.read_text(encoding="utf-8") for s in scripts], [s.stem for s in scripts])
    gallery = {p.stem: p.read_text(encoding="utf-8") for p in sorted((ROOT / "examples").glob("[0-9][0-9]_*.py"))}
    for key, entry in names.items():
        pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(key)}(?![A-Za-z0-9_])")
        counts = {}
        worked = []
        for n, (text, scripts, stems) in texts.items():
            count = len(pattern.findall(text)) + sum(len(pattern.findall(s)) for s in scripts)
            if count:
                counts[n] = count
            worked += [stem for s, stem in zip(scripts, stems, strict=True) if pattern.search(s)]
        entry["chapters"] = sorted(counts)
        in_text = {n: len(pattern.findall(texts[n][0])) for n in counts if pattern.search(texts[n][0])}
        ranked = in_text or counts
        entry["chapter"] = max(ranked, key=lambda n: (ranked[n], -n)) if ranked else None
        entry["appendix"] = None
        if entry["chapter"] is None:
            for letter, stem in (("A", "A_software"), ("C", "C_processes")):
                text = (HERE / "chapters" / f"{stem}.tex").read_text(encoding="utf-8").replace("\\_", "_")
                if pattern.search(text):
                    entry["appendix"] = letter
                    break
        entry["worked"] = worked
        entry["examples"] = [stem for stem, text in gallery.items() if pattern.search(text)]
    (HERE / "crossref.json").write_text(json.dumps(names, indent=1), encoding="utf-8")
    missing = [k for k, v in names.items() if v["chapter"] is None and v["appendix"] is None]
    print(f"{len(names)} names; not in the book: {missing}")


if __name__ == "__main__":
    main()
