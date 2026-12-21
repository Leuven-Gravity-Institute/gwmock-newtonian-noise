"""Harness for the documentation examples: run a script of ``docs/examples`` and compare it with its page.

A page shows the output of its script between two markers, around one ``text`` code block::

    <!-- output:quickstart:start -->

    ```text
    ...the printed lines...
    ```

    <!-- output:quickstart:end -->

The ``docs_example`` fixture runs the script in a fresh, isolated, single-thread interpreter with a time limit
and asserts that its standard output equals that block (trailing whitespace ignored).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
EXAMPLES = DOCS / "examples"
#: One thread for every numerical library, so that the time limit means the same on any machine.
SINGLE_THREAD = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
#: The default time limit of a tutorial script in seconds (single thread).
DEFAULT_LIMIT = 30.0


@dataclass(frozen=True)
class ExampleRun:
    """The result of one run of an example script."""

    stdout: str
    seconds: float


def run_example(script: str, *, limit: float = DEFAULT_LIMIT) -> ExampleRun:
    """Run ``docs/examples/<script>`` single-threaded and return its output and wall time.

    Args:
        script: File name of the script in ``docs/examples``.
        limit: Time limit in seconds; a slower run fails.

    Returns:
        The standard output and the elapsed time.
    """
    path = EXAMPLES / script
    assert path.is_file(), f"no example {path}"
    environment = {**os.environ, **SINGLE_THREAD}
    start = time.perf_counter()
    done = subprocess.run(  # noqa: S603 -- runs this interpreter on a file of the repository
        [sys.executable, "-I", str(path)],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
        timeout=max(4.0 * limit, 60.0),
    )
    seconds = time.perf_counter() - start
    assert done.returncode == 0, done.stderr
    assert seconds < limit, f"{script} took {seconds:.1f} s (limit {limit:g} s)"
    return ExampleRun(stdout=done.stdout, seconds=seconds)


def output_block(page: str, name: str) -> str:
    """Return the text of the ``text`` code block between the ``output:<name>`` markers of a docs page.

    Args:
        page: Path of the page relative to ``docs``.
        name: Name used in the markers.

    Returns:
        The lines of the block, without the fences.
    """
    text = (DOCS / page).read_text(encoding="utf-8")
    start, end = f"<!-- output:{name}:start -->", f"<!-- output:{name}:end -->"
    assert text.count(start) == 1, f"{page}: marker {start} must occur once"
    assert text.count(end) == 1, f"{page}: marker {end} must occur once"
    between = text.split(start, 1)[1].split(end, 1)[0]
    blocks = re.findall(r"```text\n(.*?)```", between, flags=re.DOTALL)
    assert len(blocks) == 1, f"{page}: the {name} markers must enclose exactly one ```text block"
    return blocks[0]


def _lines(text: str) -> list[str]:
    """Split into lines without trailing whitespace and without leading or trailing empty lines."""
    return [line.rstrip() for line in text.strip("\n").splitlines()]


def check_example(script: str, page: str, name: str, *, limit: float = DEFAULT_LIMIT) -> ExampleRun:
    """Run a script and assert that its output equals the marked block of its page.

    Args:
        script: File name of the script in ``docs/examples``.
        page: Path of the page relative to ``docs``.
        name: Name used in the page's output markers.
        limit: Time limit in seconds.

    Returns:
        The run, for further checks.
    """
    run = run_example(script, limit=limit)
    assert _lines(run.stdout) == _lines(output_block(page, name)), (
        f"the output of {script} differs from the block '{name}' on {page}; paste the new output there:\n{run.stdout}"
    )
    return run


@pytest.fixture
def docs_example() -> Callable[..., ExampleRun]:
    """The :func:`check_example` helper, for tests of tutorial pages."""
    return check_example
