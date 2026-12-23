"""The tutorial scripts run in the time limit and print what their pages show."""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

EXAMPLES = Path(__file__).resolve().parents[2] / "docs" / "examples"


def test_newtonian_noise_tutorial_output_equals_the_page(docs_example) -> None:
    """``docs/examples/tutorial_newtonian_noise.py`` runs single-threaded in time; its output is the page's block."""
    run = docs_example("tutorial_newtonian_noise.py", "tutorials/newtonian_noise.md", "tutorial_newtonian_noise")
    assert "same seed, same samples: True" in run.stdout


def test_gwmock_tutorial_output_equals_the_page(docs_example) -> None:
    """``docs/examples/tutorial_gwmock.py`` builds the backend from the tutorial YAML; its output is the page's block."""
    run = docs_example("tutorial_gwmock.py", "tutorials/gwmock.md", "tutorial_gwmock")
    assert "same seed, same samples: True" in run.stdout


def test_gwmock_tutorial_configuration_validates_in_gwmock() -> None:
    """Gwmock's own loader accepts the tutorial configuration and its backend name (nothing is simulated)."""
    config_module = pytest.importorskip("gwmock.cli.utils.config")
    config = config_module.load_config(EXAMPLES / "tutorial_gwmock.yaml")
    assert config.orchestration.noise.backend == "newtonian_body12_et"


def test_seismometers_tutorial_output_equals_the_page(docs_example) -> None:
    """``docs/examples/tutorial_seismometers.py`` runs single-threaded in time; its output is the page's block."""
    run = docs_example("tutorial_seismometers.py", "tutorials/seismometers.md", "tutorial_seismometers")
    assert "same seed, same samples: True" in run.stdout


def test_mitigation_lfhf_tutorial_output_equals_the_page(docs_example) -> None:
    """``docs/examples/tutorial_mitigation_lfhf.py`` runs without gwmock in time; its output is the page's block."""
    run = docs_example("tutorial_mitigation_lfhf.py", "tutorials/mitigation_lfhf.md", "tutorial_mitigation_lfhf")
    assert "a_ac = 0 equals no cavern files: True" in run.stdout
