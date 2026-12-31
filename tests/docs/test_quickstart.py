"""The quick-start script prints what the quick-start page shows."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


def test_quickstart_output_equals_the_page(docs_example) -> None:
    """``docs/examples/quickstart.py`` runs single-threaded; its output is the page's block."""
    run = docs_example("quickstart.py", "quickstart.md", "quickstart")
    assert "same seed, same samples: True" in run.stdout
