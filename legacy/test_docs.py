"""The documentation against the code.

These tests read ``docs``, ``examples`` and ``scripts``, which are part of the source
tree and of the source distribution, not of an installed wheel.  The full check, which
also runs every snippet and every example, is ``python scripts/check_docs.py``.
"""

import importlib.util
import re
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
pytestmark = pytest.mark.skipif(
    not (ROOT / "scripts" / "check_docs.py").is_file() or not (ROOT / "docs").is_dir(),
    reason="needs the source tree with docs and scripts",
)


@pytest.fixture
def checker():
    spec = importlib.util.spec_from_file_location("check_docs", ROOT / "scripts" / "check_docs.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_example_has_a_recorded_output():
    # QA H4: the numbers in the documentation had no record to be compared with.
    examples = sorted(path.stem for path in (ROOT / "examples").glob("[0-9]*.py"))
    assert len(examples) == 7
    for name in examples:
        assert (ROOT / "examples" / "output" / f"{name}.txt").read_text().strip(), name
    platform = (ROOT / "examples" / "output" / "PLATFORM.txt").read_text()
    for entry in ("system", "numpy", "scipy", "scikit-learn"):
        assert entry in platform


def test_the_documentation_quotes_the_recorded_outputs(checker, capsys):
    # QA H4: five examples printed other numbers than the pages quoted from them, and
    # the benchmark tables had no results file behind them.
    failures = checker.check_quotes(update=False, strict=False)
    report = capsys.readouterr().out
    assert failures == 0, report
    checked = re.search(r"(\d+) output blocks and (\d+) paragraphs or tables", report)
    assert checked is not None
    assert int(checked.group(1)) >= 5 and int(checked.group(2)) >= 20  # the markers are there
    marked = {
        page.name for page in checker.PAGES if "<!-- numbers:" in page.read_text(encoding="utf-8")
    }
    assert {  # every page that reports results is marked
        "benchmarks.md",
        "constraints.md",
        "dynamic-models.md",
        "predictive-control.md",
        "neural-network-rules.md",
        "support-vector-rules.md",
        "additive-model.md",
        "hinge-tree.md",
        "getting-started.md",
    } <= marked


def _page(tmp_path, checker, text):
    """A documentation tree of one page next to one recorded output."""
    outputs = tmp_path / "examples" / "output"
    outputs.mkdir(parents=True)
    shutil.copy(checker.OUTPUTS / "PLATFORM.txt", outputs / "PLATFORM.txt")
    (outputs / "demo.txt").write_text(
        "Noise level 0.1, 60 samples\n"
        "  no constraint          -3.068   0.0947    7\n"
        "  monotone increasing     0.000   0.0534    3\n"
        "  rule 4: 6.21e-01\n"
    )
    page = tmp_path / "docs" / "page.md"
    page.parent.mkdir()
    page.write_text(text)
    checker.ROOT, checker.OUTPUTS, checker.PAGES = tmp_path, outputs, [page]
    return page


@pytest.mark.parametrize(
    ("sentence", "wrong"),
    [
        ("The slope is -3.07 and the RMSE 0.095 with 7 local models.", 0),
        ("The first rule explains 0.62 of the variance.", 0),
        ("The RMSE is 0.097.", 1),  # the stale number of the review
        ("The RMSE is 0.100.", 1),  # the noise level 0.1 does not vouch for three digits
        ("There are 8 local models and 60 samples.", 1),
        ("With `max_depth=2` and $x_1 \\le 4$ the RMSE is 0.053.", 0),  # code and formulas
    ],
)
def test_a_marked_paragraph_is_held_to_the_recorded_numbers(
    tmp_path, checker, capsys, sentence, wrong
):
    _page(tmp_path, checker, f"# Page\n\n<!-- numbers: demo -->\n{sentence}\n\nNot marked: 99.\n")
    assert checker.check_quotes(update=False, strict=True) == wrong, capsys.readouterr().out


def test_a_marked_output_block_is_held_to_the_record_and_can_be_updated(tmp_path, checker, capsys):
    block = "<!-- output: demo -->\n```text\n  no constraint          -3.068   0.0999    8\n```\n"
    page = _page(tmp_path, checker, f"# Page\n\n{block}")
    assert checker.check_quotes(update=False, strict=True) == 1
    assert "the output differs" in capsys.readouterr().out
    assert checker.check_quotes(update=True, strict=True) == 0
    assert "  no constraint          -3.068   0.0947    7" in page.read_text()
    assert checker.check_quotes(update=False, strict=True) == 0
    page.write_text("<!-- output: demo -->\n```text\nA line the example never printed\n```\n")
    assert checker.check_quotes(update=False, strict=True) == 1
    page.write_text("<!-- numbers: no_such_output -->\nThe RMSE is 0.0947.\n")
    assert checker.check_quotes(update=False, strict=True) == 1
