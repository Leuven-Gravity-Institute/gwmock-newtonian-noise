"""The README example runs as written, and its markers are present exactly once."""

from __future__ import annotations

import re
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

README = Path(__file__).resolve().parents[2] / "README.md"
START = "<!-- twelve-tm-example:start -->"
END = "<!-- twelve-tm-example:end -->"


def _marked_block() -> str:
    text = README.read_text(encoding="utf-8")
    between = text.split(START, 1)[1].split(END, 1)[0]
    match = re.search(r"```python\n(.*?)```", between, flags=re.DOTALL)
    assert match, "no python block between the markers"
    return match.group(1)


def test_markers_occur_exactly_once() -> None:
    """A missing or duplicated marker fails, so the block cannot silently stop being tested."""
    text = README.read_text(encoding="utf-8")
    assert text.count(START) == 1
    assert text.count(END) == 1
    assert text.index(START) < text.index(END)


def test_exactly_one_python_block_is_marked() -> None:
    """The markers enclose one example."""
    text = README.read_text(encoding="utf-8")
    between = text.split(START, 1)[1].split(END, 1)[0]
    assert between.count("```python") == 1


def test_example_runs_quickly_and_prints_alpha(capsys: pytest.CaptureFixture[str]) -> None:
    """The block executes in a fresh namespace in under ten seconds and prints one alpha per frequency."""
    start = time.perf_counter()
    exec(compile(_marked_block(), "README.md", "exec"), {"__name__": "__readme__"})  # noqa: S102 -- the README block
    assert time.perf_counter() - start < 10.0
    lines = capsys.readouterr().out.strip().splitlines()
    assert [line.split("=")[0].strip() for line in lines] == [
        "alpha(1 Hz)",
        "alpha(3 Hz)",
        "alpha(5 Hz)",
        "alpha(10 Hz)",
    ]
    assert all(re.fullmatch(r"alpha\(\d+ Hz\) = [+-]\d\.\d{3}", line) for line in lines)


def test_readme_has_no_version_number() -> None:
    """The README names no release (a version in the text goes stale); only the old series "0.1" is named."""
    text = README.read_text(encoding="utf-8")
    prose = "\n".join(line for line in text.splitlines() if not line.startswith("[!["))
    assert "0.1" in prose  # the migration note refers to the old series by name, not to a release number
    prose = re.sub(r"```.*?```", "", prose, flags=re.DOTALL)  # code blocks hold floats, not versions
    remaining = prose.replace("Migrating from 0.1", "").replace("stored with 0.1", "").replace("Python 3.13", "")
    assert not re.search(r"\bv?\d+\.\d+(\.\d+)?\b", remaining)


def test_readme_math_survived_the_formatter() -> None:
    r"""The conjugates in the migration note are written ``\ast``; ``^_`` or ``\_`` inside math is a formatter accident."""
    text = README.read_text(encoding="utf-8")
    assert "^_" not in text
    assert "\\_{" not in text
    assert text.count("^{\\ast}") >= 3
