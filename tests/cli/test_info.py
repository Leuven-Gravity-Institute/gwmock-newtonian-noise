"""Tests for the ``info`` CLI command."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from gwmock_newtonian_noise.cli import info as info_module
from gwmock_newtonian_noise.cli.main import app

pytestmark = pytest.mark.unit

runner = CliRunner()


class _FakeDist:
    """Minimal stand-in for an entry point's distribution."""

    def __init__(self, name: str) -> None:
        self.name = name


class _FakeEntryPoint:
    """Entry-point stand-in whose ``load`` raises."""

    name = "broken_backend"
    value = "gwmock_newtonian_noise.missing:Nothing"
    dist = _FakeDist("gwmock_newtonian_noise")

    def load(self) -> None:
        """Fail like a broken import."""
        raise ImportError("no module named missing")


def test_info_lists_own_backends_from_entry_points() -> None:
    """Both registered backends are listed with their target and ``ok``."""
    result = runner.invoke(app, ["info"])
    assert result.exit_code == 0
    assert "Backends of this package" in result.output
    lines = {line.split()[0]: line for line in result.output.splitlines() if "  " in line}
    assert lines["newtonian_scaffold"].split() == [
        "newtonian_scaffold",
        "gwmock_newtonian_noise.simulator:NewtonianScaffoldSimulator",
        "ok",
    ]
    assert lines["newtonian_rayleigh"].split() == [
        "newtonian_rayleigh",
        "gwmock_newtonian_noise.joint:NewtonianJointSimulator",
        "ok",
    ]


def test_info_reports_broken_backend_without_crashing(monkeypatch: pytest.MonkeyPatch) -> None:
    """A backend that fails to import shows its error class and message; exit code stays 0."""
    monkeypatch.setattr(info_module, "own_backends", lambda: [_FakeEntryPoint()])
    result = runner.invoke(app, ["info"])
    assert result.exit_code == 0
    assert "broken_backend" in result.output
    assert "ImportError: no module named missing" in result.output


def test_info_without_own_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no matching entry point a clear note is printed."""
    monkeypatch.setattr(info_module, "own_backends", list)
    result = runner.invoke(app, ["info"])
    assert result.exit_code == 0
    assert "no joint backends of gwmock-newtonian-noise" in result.output


def test_own_backends_filters_other_distributions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Entry points of other distributions in the group are not listed."""
    other = _FakeEntryPoint()
    other.dist = _FakeDist("some-other-package")  # type: ignore[assignment]
    monkeypatch.setattr(info_module, "entry_points", lambda group: [other])
    assert info_module.own_backends() == []
