"""Build the user guide as one PDF from the pages in docs/.

Run:  python scripts/build_guide.py [output.pdf]

Needs pandoc and XeLaTeX with the fonts Fira Sans and DejaVu Sans Mono.  The pages are
joined in the order of the navigation; links between pages become plain text, figures
are set to the width of the page and the column widths of the tables follow their
content.
"""

from __future__ import annotations

import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import hingekit

ROOT = Path(__file__).parent.parent
PAGES = [
    "index.md",
    "getting-started.md",
    "concepts.md",
    "guide/hinge-tree.md",
    "guide/additive-model.md",
    "guide/constraints.md",
    "guide/dynamic-models.md",
    "guide/predictive-control.md",
    "guide/neural-network-rules.md",
    "guide/support-vector-rules.md",
    "examples.md",
    "benchmarks.md",
    "background.md",
    "api.md",
]
AUTHORS = ["Tamás Kenesei (tamas.kenesei@gmail.com)", "János Abonyi"]  # title page
FIGURE_DPI = 150  # the resolution at which the examples save their figures
TEXT_WIDTH_IN = 6.38  # A4 with margins of 24 mm
HEADER = r"""
\usepackage{fvextra}
\DefineVerbatimEnvironment{Highlighting}{Verbatim}{breaklines,commandchars=\\\{\},fontsize=\small}
\fvset{breaklines=true,fontsize=\small}
\usepackage{etoolbox}
\AtBeginEnvironment{longtable}{\small}
\usepackage{titlesec}
\titleformat{\chapter}{\huge\bfseries}{}{0pt}{}
\titlespacing*{\chapter}{0pt}{-10pt}{14pt}
\renewcommand{\arraystretch}{1.25}
"""


def widen_tables(text: str) -> str:
    """Give every pipe table a separator line whose dashes follow the cell lengths."""
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        if (
            lines[i].startswith("|")
            and i + 1 < len(lines)
            and re.match(r"^\|[-| :]+\|$", lines[i + 1])
        ):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            rows = [
                re.split(r"(?<!\\)\|", row.strip()[1:-1])
                for row in lines[i:j]
                if row != lines[i + 1]
            ]
            n_cols = len(rows[0])
            widths = [
                min(
                    60,
                    max(
                        8,
                        max(
                            len(re.sub(r"[`*\[\]]|\(http[^)]*\)", "", r[c]))
                            for r in rows
                            if c < len(r)
                        ),
                    ),
                )
                for c in range(n_cols)
            ]
            out.append(lines[i])
            out.append("|" + "|".join("-" * w for w in widths) + "|")
            out.extend(lines[i + 2 : j])
            i = j
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out)


def figure(alt: str, path: Path) -> str:
    """Pandoc image with an absolute path, at its drawn size but no wider than the page."""
    with path.open("rb") as handle:
        width_px = struct.unpack(">I", handle.read(24)[16:20])[0]  # PNG header
    share = min(100, round(100 * (width_px / FIGURE_DPI) / TEXT_WIDTH_IN))
    return f"![{alt}]({path.as_posix()}){{width={share}%}}"


def main() -> None:
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "hingekit-user-guide.pdf"
    parts = []
    for page in PAGES:
        text = (ROOT / "docs" / page).read_text(encoding="utf-8")
        folder = (ROOT / "docs" / page).parent
        text = re.sub(
            r"!\[([^\]]*)\]\(([^)]+\.png)\)",
            lambda m, folder=folder: figure(m.group(1), (folder / m.group(2)).resolve()),
            text,
        )
        text = re.sub(r"(?<!!)\[([^\]]+)\]\((?!http)[^)]*\)", r"\1", text)  # links between pages
        text = text.replace("```pycon", "```python").replace("```text", "```")
        parts.append(widen_tables(text))
    parts[0] = parts[0].replace("# hingekit", "# Overview", 1)
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "guide.md"
        source.write_text("\n\n".join(parts), encoding="utf-8")
        header = Path(folder) / "header.tex"
        header.write_text(HEADER)
        subprocess.run(
            [
                "pandoc",
                str(source),
                "-o",
                str(output),
                "--from",
                "markdown+pipe_tables+tex_math_dollars-implicit_figures",
                "--pdf-engine",
                "xelatex",
                "--toc",
                "--toc-depth",
                "2",
                "--top-level-division",
                "chapter",
                "--highlight-style",
                "tango",
                "-H",
                str(header),
                "-V",
                "documentclass=report",
                "-V",
                "papersize=a4",
                "-V",
                "fontsize=10pt",
                "-V",
                "geometry:margin=24mm",
                "-V",
                "mainfont=Fira Sans",
                "-V",
                "monofont=DejaVu Sans Mono",
                "-V",
                "monofontoptions=Scale=0.8",
                "-V",
                "colorlinks=true",
                "-V",
                "linkcolor=black",
                "-V",
                "urlcolor=blue",
                "-M",
                "title=hingekit",
                "-M",
                "subtitle=Interpretable regression models: hinge models and rule bases",
                *[part for author in AUTHORS for part in ("-M", f"author={author}")],
                "-M",
                f"date=User guide for version {hingekit.__version__}, December 2026",
            ],
            check=True,
        )
    print(f"Written to {output}")


if __name__ == "__main__":
    main()
