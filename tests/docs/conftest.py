"""Harness for the documentation examples: run a script of ``docs/examples`` and compare it with its page.

A page shows the output of its script between two markers, around one ``text`` code block::

    <!-- output:quickstart:start -->

    ```text
    ...the printed lines...
    ```

    <!-- output:quickstart:end -->

The ``docs_example`` fixture runs the script in a fresh, isolated, single-thread interpreter and asserts that its
standard output equals that block (trailing whitespace ignored).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
EXAMPLES = DOCS / "examples"
#: One thread for every numerical library.
SINGLE_THREAD = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
#: Seconds after which a script counts as hung. The scripts take 1 to 15 s; how long exactly depends on how busy the
#: machine is, so no test checks it.
HUNG_AFTER = 600.0


def run_example(script: str) -> subprocess.CompletedProcess[str]:
    """Run ``docs/examples/<script>`` single-threaded and assert that it succeeds.

    Args:
        script: File name of the script in ``docs/examples``.

    Returns:
        The finished process, with its standard output as text.
    """
    path = EXAMPLES / script
    assert path.is_file(), f"no example {path}"
    environment = {**os.environ, **SINGLE_THREAD}
    done = subprocess.run(  # noqa: S603 -- runs this interpreter on a file of the repository
        [sys.executable, "-I", str(path)],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
        timeout=HUNG_AFTER,
    )
    assert done.returncode == 0, done.stderr
    return done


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


def check_example(script: str, page: str, name: str) -> subprocess.CompletedProcess[str]:
    """Run a script and assert that its output equals the marked block of its page.

    Args:
        script: File name of the script in ``docs/examples``.
        page: Path of the page relative to ``docs``.
        name: Name used in the page's output markers.

    Returns:
        The run, for further checks.
    """
    run = run_example(script)
    assert _lines(run.stdout) == _lines(output_block(page, name)), (
        f"the output of {script} differs from the block '{name}' on {page}; paste the new output there:\n{run.stdout}"
    )
    return run


@pytest.fixture
def docs_example() -> Callable[..., subprocess.CompletedProcess[str]]:
    """The :func:`check_example` helper, for tests of tutorial pages."""
    return check_example
