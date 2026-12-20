"""Sphinx configuration of the hingekit documentation."""

import os
import sys
from datetime import date

sys.path.insert(0, os.path.abspath("../src"))

import hingekit

project = "hingekit"
author = "Tamás Kenesei, János Abonyi"
copyright = f"{date.today().year}, {author}"
release = hingekit.__version__
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "numpydoc",
    "sphinx_gallery.gen_gallery",
    "sphinx_copybutton",
    "sphinx_design",
    "myst_parser",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "_gallery_src", "api/book_links", "book_contents.rst", "Thumbs.db", ".DS_Store"]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}

autosummary_generate = True
autodoc_default_options = {"members": True, "inherited-members": False, "show-inheritance": True}
autodoc_typehints = "none"
numpydoc_show_class_members = False
numpydoc_class_members_toctree = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "sklearn": ("https://scikit-learn.org/stable/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
}

# --- sphinx-gallery: the example scripts are run with --plot from a staged copy in which
# the closing plt.close("all") is dropped, so their figures are shown on the pages
import re  # noqa: E402
import shutil  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_GAL = os.path.join(_HERE, "_gallery_src")
shutil.rmtree(_GAL, ignore_errors=True)
shutil.copytree(os.path.join(_HERE, "..", "examples"), _GAL, ignore=shutil.ignore_patterns("output", "*.png"))
import json  # noqa: E402

with open(os.path.join(_HERE, "..", "book", "chapters.json"), encoding="utf-8") as _fh:
    _CHAPTERS = {c["n"]: c for c in json.load(_fh)}
# the chapter of the book that explains what each example of the main gallery shows
_EXAMPLE_CHAPTER = {"01": 3, "02": 4, "03": 6, "04": 10, "05": 10, "06": 5, "07": 7, "08": 8, "09": 12,
                    "10": 10, "11": 3, "12": 11, "13": 10, "14": 5}
_WORKED = {int(n[2:4]): n[:-3] for n in os.listdir(os.path.join(_GAL, "book")) if n.startswith("ch")}


def _chapter_link(n, up, text=None):
    chapter = _CHAPTERS[n]
    return f"`{text or f'Chapter {n} of the book'} <{up}book/{chapter['web']}>`__"


def _add_to_docstring(text, addition):
    """Append a paragraph to the module docstring of an example."""
    end = text.index('"""', text.index('"""') + 3)
    return text[:end].rstrip() + "\n\n" + addition + "\n" + text[end:]


for _folder, _up in ((_GAL, "../"), (os.path.join(_GAL, "book"), "../../")):
    for _name in sorted(os.listdir(_folder)):
        if not _name.endswith(".py"):
            continue
        _path = os.path.join(_folder, _name)
        with open(_path, encoding="utf-8") as _fh:
            _text = _fh.read()
        _text = re.sub(r'^\s*plt\.close\("all"\)\s*\n', "", _text, flags=re.M)
        if _name.startswith("ch"):
            _n = int(_name[2:4])
            _text = re.sub(r"\{book:(\d+)\}", lambda m, up=_up: _chapter_link(int(m.group(1)), up), _text)
            _text = re.sub(r"^# Figure: ", "# ", _text, flags=re.M)
            _text = _add_to_docstring(_text, (
                f".. admonition:: In the book\n\n"
                f"   This page is the worked example of {_chapter_link(_n, _up)}, "
                f"*{_CHAPTERS[_n]['title']}*, which gives the theory, the algorithms and the parameters behind it. "
                f"The same code and output close the chapter in the `web edition <{_up}book/{_CHAPTERS[_n]['web']}"
                f"#worked-example>`__ and in the `PDF <{_up}hingekit-book.pdf>`__. Every function used below links to "
                f"its page in the API reference."))
        else:
            _n = _EXAMPLE_CHAPTER.get(_name[:2])
            if _n is not None:
                _note = (f".. admonition:: In the book\n\n   {_chapter_link(_n, _up)}, *{_CHAPTERS[_n]['title']}*, "
                         f"explains the method.")
                if _n in _WORKED:
                    _note += (f" Its worked example, :ref:`sphx_glr_auto_examples_book_{_WORKED[_n]}.py`, goes "
                              f"through the functions and their parameters step by step.")
                _text = _add_to_docstring(_text, _note)
        with open(_path, "w", encoding="utf-8") as _fh:
            _fh.write(_text)


def _plot_argv(gallery_conf, script_vars):
    return ["--plot"]


sphinx_gallery_conf = {
    "examples_dirs": "_gallery_src",
    "gallery_dirs": "auto_examples",
    "filename_pattern": r"/(ch)?\d\d_",
    "ignore_pattern": r"/output/",
    "within_subsection_order": "FileNameSortKey",
    "reset_argv": _plot_argv,
    "download_all_examples": True,
    "remove_config_comments": True,
    "image_scrapers": ("matplotlib",),
    "reference_url": {"hingekit": None},
    "backreferences_dir": os.path.join("api", "generated"),
    "doc_module": ("hingekit",),
    "first_notebook_cell": "%pip install -q hingekit[plot]",
    "default_thumb_file": os.path.join(os.path.dirname(__file__), "_static", "logo.png"),
}

# --- HTML: the book (PDF built from book/ with XeLaTeX) is served next to the pages
html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_extra_path = ["_extra"]
html_css_files = ["custom.css"]
html_js_files = ["new-tab.js"]
html_logo = "_static/logo.svg"
html_favicon = "_static/favicon.png"
html_title = "hingekit"
html_theme_options = {
    "github_url": "https://github.com/ComplexSystemsIntelligence/hingekit",
    "logo": {"text": "hingekit"},
    "external_links": [
        {"name": "All textbooks", "url": "https://complexsystemsintelligence.github.io/#textbooks"},
    ],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "show_toc_level": 2,
    "navigation_with_keys": False,
    "secondary_sidebar_items": ["page-toc", "sourcelink"],
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version"],
}
html_context = {"github_user": "ComplexSystemsIntelligence", "github_repo": "hingekit",
                "github_version": "main", "doc_path": "docs"}

# --- search and AI-assistant metadata (docs/_ext/csi_seo.py) -----------------
import os as _os  # noqa: E402
import sys as _sys  # noqa: E402

_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "_ext"))
extensions = list(extensions) + ["csi_seo"]

# GoatCounter page-view counter (added by add_goatcounter.py)
html_js_files = list(globals().get("html_js_files", [])) + [
    ("https://gc.zgo.at/count.js", {"async": "async", "data-goatcounter": "https://complexsystemsintelligence.goatcounter.com/count"}),
]
