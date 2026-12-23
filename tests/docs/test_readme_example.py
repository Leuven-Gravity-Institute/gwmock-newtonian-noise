"""The README example runs as written, its markers are present exactly once, and its text stays short and plain."""

from __future__ import annotations

import re
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

README = Path(__file__).resolve().parents[2] / "README.md"
START = "<!-- twelve-tm-example:start -->"
END = "<!-- twelve-tm-example:end -->"
MIGRATION = README.parents[0] / "docs" / "migration.md"
SITE = "https://leuven-gravity-institute.github.io/gwmock-newtonian-noise"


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
    """The README names no release (a version in the text goes stale); only the old series "0.1" may be named."""
    text = README.read_text(encoding="utf-8")
    prose = "\n".join(line for line in text.splitlines() if not line.startswith("[!["))
    prose = re.sub(r"```.*?```", "", prose, flags=re.DOTALL)  # code blocks hold floats, not versions
    remaining = prose.replace("Migrating from 0.1", "").replace("Python 3.13", "")
    assert not re.search(r"\bv?\d+\.\d+(\.\d+)?\b", remaining)


def test_readme_links_to_the_documentation() -> None:
    """The short README points to the pages that hold the text it no longer carries."""
    text = README.read_text(encoding="utf-8")
    for page in ("quickstart/", "backends/", "twelve_test_mass_model/", "migration/", "api/"):
        assert f"{SITE}/{page})" in text, page


def test_readme_has_no_tex_math() -> None:
    """The README is also shown on PyPI, which renders no math: its formulas are plain text, not TeX."""
    text = README.read_text(encoding="utf-8")
    prose = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    assert not re.search(r"\$[^$\n]+\$", prose)
    assert "$$" not in prose
    assert "\\(" not in prose
    assert "\\[" not in prose


def test_migration_conjugate_identities_are_plain_text() -> None:
    """The migration page states the CSD convention and its scipy counterpart with explicit conjugates."""
    text = MIGRATION.read_text(encoding="utf-8")
    assert "`S_ab ∝ E[X_a conj(X_b)]`" in text
    assert "`x_b(t) = x_a(t \u2212 τ)`" in text  # U+2212 MINUS SIGN, as on the migration page
    assert "`S_ab = S_aa exp(+2πi f τ)`" in text
    assert "`E[conj(X) Y] = conj(S_xy)`" in text
