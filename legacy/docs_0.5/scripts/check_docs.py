"""Check the documentation against what the code does.

Run:  python scripts/check_docs.py             # everything
      python scripts/check_docs.py --no-run    # do not run the examples again
      python scripts/check_docs.py --update    # record the outputs of this machine
      python scripts/check_docs.py --strict    # every difference is an error

Three things are checked.

1. **Every Python block of the documentation runs.**  The blocks of one page share a
   namespace and run in order, as a reader would run them.

2. **The documentation quotes the examples correctly.**  The printed output of every
   example is recorded in ``examples/output``.  In the documentation a code block that
   shows such output is marked with an HTML comment, which the rendered pages do not
   show::

       <!-- output: 03_constraints -->

   Every line of the block has to be a line of the recorded output, in the same order.
   A paragraph, a list or a table that quotes numbers is marked ::

       <!-- numbers: 03_constraints -->

   Every number in it has to be a number of the recorded output, rounded to the digits
   quoted.  Several sources can be named, also files such as
   ``benchmarks/results/benchmark.md``; ``; also 20 300`` after the sources admits
   numbers that describe the set-up and are not printed.  Inline code, formulas and
   link targets are not read.  The source ``page`` stands for what the Python blocks of
   the same page print and for the values of the expressions in them, so that a page
   can quote its own snippets; before a Python block the marker checks the numbers in
   its comments.

3. **The recorded outputs are what the examples print now.**  On the platform they
   were recorded on (``examples/output/PLATFORM.txt``) any difference is an error.  On
   another platform differences are listed and are no error: the fits are not convex,
   and another processor or linear-algebra library can tip some of them into a
   different solution.  ``--strict`` makes them errors everywhere.

``--update`` records the outputs of this machine, makes it the reference platform and
rewrites the lines of the marked output blocks whose numbers have changed.  It finds a
line by its text without the numbers, so a block has to be replaced by hand when an
example prints a different layout.  Paragraphs and tables are then checked as usual;
what they report has to be corrected by hand as well.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import os
import platform
import re
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

ROOT = Path(__file__).parent.parent
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
OUTPUTS = ROOT / "examples" / "output"
EXAMPLES = sorted((ROOT / "examples").glob("0*.py"))

BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)
MARKER = re.compile(r"^<!--\s*(output|numbers):\s*(.*?)\s*-->\s*$")
NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?!\w)")
TIMING = re.compile(r"\d+(?:\.\d+)? s\b")  # run times differ from run to run
MINUS_SIGN = chr(0x2212)  # the typographic minus, as it may be written in prose
NOT_READ = [
    re.compile(r"`[^`]*`"),  # inline code
    re.compile(r"\$[^$]*\$"),  # formulas
    re.compile(r"\]\([^)]*\)"),  # link and image targets
    re.compile(r"<[^>]*>"),  # HTML
]


# --------------------------------------------------------------------------------------
# Part 1: the Python blocks
# --------------------------------------------------------------------------------------
PAGE_OUTPUT: dict[Path, str] = {}  # what the blocks of a page print and evaluate to


def run_block(source: str, name: str, namespace: dict[str, object]) -> None:
    """Run a block as an interactive session would: expression values are shown."""
    for node in ast.parse(source, name).body:
        if isinstance(node, ast.Expr):
            value = eval(compile(ast.Expression(node.value), name, "eval"), namespace)
            if value is not None:
                print(repr(value))
        else:
            exec(compile(ast.Module([node], []), name, "exec"), namespace)


def run_code_blocks() -> int:
    failures = 0
    total = 0
    for page in PAGES:
        if page.name == "api.md":
            continue
        blocks = BLOCK.findall(page.read_text(encoding="utf-8"))
        namespace: dict[str, object] = {}
        shown = io.StringIO()
        for number, block in enumerate(blocks, start=1):
            try:
                with contextlib.redirect_stdout(shown):
                    run_block(block, f"{page.name}:block{number}", namespace)
            except Exception as error:
                failures += 1
                print(f"FAILED {page.relative_to(ROOT)} block {number}: {error!r}")
        PAGE_OUTPUT[page] = shown.getvalue()
        total += len(blocks)
    print(f"1. Python blocks: {total} run, {failures} failed")
    return failures


# --------------------------------------------------------------------------------------
# Part 3: the examples, and the record of what they print
# --------------------------------------------------------------------------------------
def this_platform() -> list[str]:
    import numpy
    import scipy
    import sklearn

    return [
        f"system: {platform.system()} {platform.machine()}",
        f"python: {platform.python_version()}",
        f"numpy: {numpy.__version__}",
        f"scipy: {scipy.__version__}",
        f"scikit-learn: {sklearn.__version__}",
    ]


def same_platform(recorded: list[str], current: list[str]) -> bool:
    """Same system and processor, and the same minor versions of the three libraries."""

    def key(lines: list[str]) -> list[str]:
        fields = dict(line.split(": ", 1) for line in lines if ": " in line)
        libraries = [
            ".".join(fields.get(name, "?").split(".")[:2])
            for name in ("numpy", "scipy", "scikit-learn")
        ]
        return [fields.get("system", "?"), *libraries]

    return key(recorded) == key(current)


def run_examples() -> dict[str, str]:
    """The printed output of every example, by the name of the script."""
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONWARNINGS": "ignore"}
    printed = {}
    with tempfile.TemporaryDirectory() as folder:
        for script in EXAMPLES:
            done = subprocess.run(
                [sys.executable, str(script)], cwd=folder, env=env, capture_output=True, text=True
            )
            if done.returncode != 0:
                raise SystemExit(f"{script.name} failed:\n{done.stderr}")
            printed[script.stem] = done.stdout
    return printed


def without_timings(text: str) -> list[str]:
    return [TIMING.sub("# s", line.rstrip()) for line in text.rstrip("\n").split("\n")]


def compare_with_record(printed: dict[str, str], strict: bool) -> int:
    recorded_platform = (OUTPUTS / "PLATFORM.txt").read_text(encoding="utf-8").splitlines()
    same = same_platform(recorded_platform, this_platform())
    differences = []
    for name, text in printed.items():
        record = OUTPUTS / f"{name}.txt"
        if not record.exists():
            differences.append(f"   {record.relative_to(ROOT)} is missing; run with --update")
            continue
        old, new = without_timings(record.read_text(encoding="utf-8")), without_timings(text)
        if len(old) != len(new):
            differences.append(f"   {name}: {len(old)} lines recorded, {len(new)} printed now")
        for number, (a, b) in enumerate(zip(old, new, strict=False), start=1):
            if a != b:
                differences.append(
                    f"   {name} line {number}\n      recorded: {a}\n      now     : {b}"
                )
    count = len(differences)
    if not differences:
        print(f"3. Examples: {len(printed)} run, all print what is recorded")
        return 0
    if same or strict:
        print(f"3. Examples: {count} differences to the recorded output")
        print("\n".join(differences))
        return count
    print(
        f"3. Examples: {count} differences to the recorded output, which was made on another\n"
        f"   platform ({recorded_platform[0].split(': ', 1)[-1]}; here "
        f"{this_platform()[0].split(': ', 1)[-1]}).  They are listed, not counted as errors:"
    )
    print("\n".join(differences))
    return 0


def record(printed: dict[str, str]) -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    for name, text in printed.items():
        (OUTPUTS / f"{name}.txt").write_text(text, encoding="utf-8")
    (OUTPUTS / "PLATFORM.txt").write_text("\n".join(this_platform()) + "\n", encoding="utf-8")
    print(f"   recorded {len(printed)} outputs in {OUTPUTS.relative_to(ROOT)}")


# --------------------------------------------------------------------------------------
# Part 2: what the documentation quotes
# --------------------------------------------------------------------------------------
def source_text(name: str, page: Path) -> str:
    if name == "page":
        return PAGE_OUTPUT[page]
    for candidate in (OUTPUTS / f"{name}.txt", ROOT / name):
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8")
    raise FileNotFoundError(name)


def skeleton(line: str) -> str:
    """A line with its numbers taken out, to find the same line with other numbers."""
    return re.sub(r"\s+", " ", NUMBER.sub("#", TIMING.sub("# s", line))).strip()


def numbers_of(text: str) -> list[tuple[float, float]]:
    """Every number of ``text`` with half a unit of its last quoted digit."""
    found = []
    for token in NUMBER.findall(text.replace(MINUS_SIGN, "-")):
        mantissa, _, exponent = token.lower().partition("e")
        decimals = len(mantissa.partition(".")[2])
        found.append((float(token), 0.5 * 10.0 ** (int(exponent or 0) - decimals)))
    return found


def quoted_block(lines: list[str], start: int) -> tuple[int, int]:
    """First and one-past-last line of the block that follows a marker at ``start``."""
    first = start + 1
    while first < len(lines) and not lines[first].strip():
        first += 1
    last = first
    if first < len(lines) and lines[first].startswith("```"):
        last = first + 1
        while last < len(lines) and not lines[last].startswith("```"):
            last += 1
        return first, min(last + 1, len(lines))
    while last < len(lines) and lines[last].strip():
        last += 1
    return first, last


def check_quotes(update: bool, strict: bool) -> int:
    """Check the marked blocks; quotes of a page's own snippets are lenient elsewhere.

    A page's snippets are run on this machine and have no recorded output.  On another
    platform than the recorded one a number of theirs may differ for the same reason as
    an example's, so there a mismatch is listed and not counted.
    """
    recorded = (OUTPUTS / "PLATFORM.txt").read_text(encoding="utf-8").splitlines()
    lenient = not strict and not same_platform(recorded, this_platform())
    failures = 0
    n_output = n_numbers = n_listed = 0
    for page in PAGES:
        lines = page.read_text(encoding="utf-8").split("\n")
        where = page.relative_to(ROOT)
        changed = False
        for index, line in enumerate(lines):
            marker = MARKER.match(line)
            if not marker:
                continue
            kind, argument = marker.groups()
            names, _, extra = argument.partition(";")
            named = [name for name in re.split(r"[,\s]+", names.strip()) if name]
            soft = lenient and "page" in named
            if "page" in named and page not in PAGE_OUTPUT:
                continue  # the snippets of the page were not run (a caller's choice)
            try:
                sources = [source_text(name, page) for name in named]
            except FileNotFoundError as missing:
                failures += 1
                print(f"   {where}:{index + 1}: no source named {missing}")
                continue
            first, last = quoted_block(lines, index)
            if kind == "output":
                n_output += 1
                available = "\n".join(sources).split("\n")
                position = 0
                for at in range(first + 1, last - 1):  # between the fences
                    if not lines[at].strip():
                        continue
                    wanted = skeleton(lines[at])
                    hit = next(
                        (
                            k
                            for k in range(position, len(available))
                            if skeleton(available[k]) == wanted
                        ),
                        None,
                    )
                    if hit is None:
                        failures += not soft
                        n_listed += soft
                        print(f"   {where}:{at + 1}: not a line of the output: {lines[at].strip()}")
                        continue
                    position = hit + 1
                    if without_timings(lines[at]) != without_timings(available[hit]):
                        if update:
                            lines[at] = available[hit].rstrip()
                            changed = True
                        else:
                            failures += not soft
                            n_listed += soft
                            print(
                                f"   {where}:{at + 1}: the output differs\n"
                                f"      quoted : {lines[at]}\n      printed: {available[hit]}"
                            )
            else:
                n_numbers += 1
                quoted = lines[first:last]
                if quoted and quoted[0].startswith("```python"):  # only the comments
                    quoted = [row.partition("#")[2] for row in quoted[1:-1]]
                text = "\n".join(quoted)
                for pattern in NOT_READ:
                    text = pattern.sub(" ", text)
                allowed = [pair for source in sources for pair in numbers_of(source)]
                allowed += [(value, 0.0) for value, _ in numbers_of(extra.replace("also", " "))]
                for value, half_unit in numbers_of(text):
                    tolerance = half_unit * (1.0 + 1e-9) + 1e-12 * abs(value)
                    # A source vouches for a quote only if it prints as many digits:
                    # a noise level of 0.1 in the output is not a result of 0.100.
                    if not any(
                        abs(value - other) <= tolerance and printed <= tolerance
                        for other, printed in allowed
                    ):
                        failures += not soft
                        n_listed += soft
                        print(
                            f"   {where}:{first + 1}: {value:g} is quoted, but is not in "
                            f"{names.strip()}"
                        )
        if changed:
            page.write_text("\n".join(lines), encoding="utf-8")
            print(f"   rewrote the output blocks of {where}")
    print(
        f"2. Quotes: {n_output} output blocks and {n_numbers} paragraphs or tables checked, "
        f"{failures} wrong"
        + (f"; {n_listed} differ on this platform and are not counted" if n_listed else "")
    )
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--no-run", action="store_true", help="do not run the examples")
    parser.add_argument("--update", action="store_true", help="record this machine's outputs")
    parser.add_argument("--strict", action="store_true", help="differences are errors everywhere")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    failures = run_code_blocks()
    printed = None if args.no_run and not args.update else run_examples()
    if args.update and printed is not None:
        record(printed)
    failures += check_quotes(args.update, args.strict)
    if printed is None:
        print("3. Examples: not run")
    else:
        failures += compare_with_record(printed, args.strict)
    print("FAILED" if failures else "All checks passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
