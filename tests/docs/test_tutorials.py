"""The tutorial scripts run in the time limit and print what their pages show."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


def test_newtonian_noise_tutorial_output_equals_the_page(docs_example) -> None:
    """``docs/examples/tutorial_newtonian_noise.py`` runs single-threaded in time; its output is the page's block."""
    run = docs_example("tutorial_newtonian_noise.py", "tutorials/newtonian_noise.md", "tutorial_newtonian_noise")
    assert "same seed, same samples: True" in run.stdout
