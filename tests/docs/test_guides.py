"""The tables of the guide "Choosing parameters" list every input and agree with the code.

The fields, arguments and defaults are read from the configuration classes and the constructor signatures. The
allowed ranges are checked by behaviour: the code accepts the values at a closed end of a range and refuses those
at an open end or just outside.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pytest
from pydantic import BaseModel

from gwmock_newtonian_noise.detector.twelve import InnerArm
from gwmock_newtonian_noise.gwmock_wrapper import DEFAULT_LOW_FREQUENCY_CUTOFF as WRAPPER_LOW_CUTOFF
from gwmock_newtonian_noise.gwmock_wrapper import MODES, NewtonianNoiseWithInstrument
from gwmock_newtonian_noise.twelve import (
    TwelveTestMassConfig,
    TwelveTestMassJointSimulator,
    compute_twelve_tm_covariance,
    list_presets,
)
from gwmock_newtonian_noise.twelve import backend as simulator_module
from gwmock_newtonian_noise.twelve import covariance as grid_module
from gwmock_newtonian_noise.twelve import quadrature as quadrature_module
from gwmock_newtonian_noise.twelve.config import (
    Engine,
    FieldConfig,
    GeometryConfig,
    MediumConfig,
    NormalisationConfig,
    NormalisationMode,
    NumericsConfig,
)

pytestmark = pytest.mark.unit

PAGE = Path(__file__).resolve().parents[2] / "docs" / "guides" / "choosing_parameters.md"
#: Illustrative configuration, varied one value at a time.
BASE: dict[str, Any] = {
    "medium": {"c_p": 5000.0, "c_s": 2500.0, "density": 2700.0},
    "geometry": {
        "d_itm": 64.0,
        "d_etm": 536.0,
        "cavity_length": 10_000.0,
        "tube_spacing": 4.0,
        "inner_arm": "positive",
        "depth": 300.0,
    },
    "cavern_radius": 10.0,
    "field": {"spectrum": 1e-19, "p": 0.3},
}
#: The section of each table and the configuration class it documents.
MODELS: dict[str, type[BaseModel]] = {
    "The configuration": TwelveTestMassConfig,
    "`medium`": MediumConfig,
    "`geometry`": GeometryConfig,
    "`field`": FieldConfig,
    "`normalisation`": NormalisationConfig,
    "Numerics": NumericsConfig,
}
#: The section of each table and the constructor it documents.
CALLABLES: dict[str, Callable[..., Any]] = {
    "`TwelveTestMassJointSimulator`": TwelveTestMassJointSimulator,
    "`NewtonianNoiseWithInstrument`": NewtonianNoiseWithInstrument,
}
#: Values the code uses when an input whose formal default is ``None`` is left out.
EFFECTIVE: dict[tuple[str, str], Any] = {
    ("Numerics", "tolerance"): quadrature_module.DEFAULT_TOLERANCE,
    ("Numerics", "n_theta"): "automatic",
    ("Numerics", "n_polar"): grid_module.DEFAULT_N_POLAR,
    ("Numerics", "n_azimuth"): grid_module.DEFAULT_N_AZIMUTH,
    ("`TwelveTestMassJointSimulator`", "block_duration"): simulator_module.DEFAULT_BLOCK_DURATION,
    ("`TwelveTestMassJointSimulator`", "low_frequency_cutoff"): simulator_module.DEFAULT_LOW_FREQUENCY_CUTOFF,
    ("`TwelveTestMassJointSimulator`", "detectors"): "ET1 to ET3",
    ("`NewtonianNoiseWithInstrument`", "block_duration"): simulator_module.DEFAULT_BLOCK_DURATION,
    ("`NewtonianNoiseWithInstrument`", "low_frequency_cutoff"): WRAPPER_LOW_CUTOFF,
    ("The configuration", "numerics"): "see below",
    ("The configuration", "normalisation"): "none",
}


def _table(section: str) -> dict[str, dict[str, str]]:
    """Return the table of a section as ``name -> {column: cell}``, names without backticks."""
    text = PAGE.read_text(encoding="utf-8")
    body = re.split(r"^#{2,3} ", text.split(f"# {section}\n", 1)[1], maxsplit=1, flags=re.MULTILINE)[0]
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in body.splitlines() if line.startswith("|")]
    header = rows[0]
    return {row[0].strip("`"): dict(zip(header, row, strict=True)) for row in rows[2:]}


def _code_defaults(section: str) -> dict[str, Any]:
    """Return ``name -> default`` from the code; ``"required"`` if there is none, the effective value for ``None``."""
    if section in MODELS:
        defaults = {
            name: "required" if field.is_required() else field.default
            for name, field in MODELS[section].model_fields.items()
        }
    else:
        defaults = {
            name: "required" if parameter.default is inspect.Parameter.empty else parameter.default
            for name, parameter in inspect.signature(CALLABLES[section]).parameters.items()
        }
    resolved = {name: EFFECTIVE.get((section, name), default) for name, default in defaults.items()}
    return {name: "none" if default is None else default for name, default in resolved.items()}


@pytest.mark.parametrize("section", [*MODELS, *CALLABLES])
def test_tables_list_every_input_with_its_default(section: str) -> None:
    """Each table has exactly the fields or arguments of the code, with the default of the code."""
    table, code = _table(section), _code_defaults(section)
    assert set(table) == set(code)
    for name, default in code.items():
        cell = table[name]["Default"].strip("`")
        if isinstance(default, int | float):
            assert float(cell) == pytest.approx(default, rel=1e-12), (section, name)
        else:
            assert cell == default, (section, name)


def test_effective_defaults_are_formal_none() -> None:
    """The inputs with a separately listed effective default are still optional in the code."""
    for section, name in EFFECTIVE:
        if section in MODELS:
            assert not MODELS[section].model_fields[name].is_required()
        else:
            assert inspect.signature(CALLABLES[section]).parameters[name].default is None
    layout = TwelveTestMassConfig.model_validate(BASE).geometry.to_layout()
    assert tuple(layout.geometry.names) == ("ET1", "ET2", "ET3")


def test_choices_equal_the_code() -> None:
    """The listed engines, modes, arms, syntheses and presets are those of the code."""

    def listed(section: str, name: str) -> list[str]:
        return re.findall(r"`(\w+)`", _table(section)[name]["Allowed"])

    assert listed("Numerics", "engine") == list(get_args(Engine))
    assert listed("`normalisation`", "mode") == list(get_args(NormalisationMode))
    assert listed("`geometry`", "inner_arm") == list(get_args(InnerArm))
    assert listed("`TwelveTestMassJointSimulator`", "synthesis") == list(simulator_module.SYNTHESES)
    assert listed("`NewtonianNoiseWithInstrument`", "mode") == list(MODES)
    text = PAGE.read_text(encoding="utf-8")
    assert all(f"`{name}`" in text for name in list_presets())


def _compute(changes: dict[str, Any]) -> None:
    """Evaluate the model at one frequency with top-level ``changes`` to :data:`BASE`."""
    compute_twelve_tm_covariance(TwelveTestMassConfig.model_validate({**BASE, **changes}), [5.0])


def _nested(group: str, **fixed: Any) -> Callable[[str, float], None]:
    """Return a probe that sets one field of a configuration group."""
    return lambda name, value: _compute({group: {**BASE.get(group, {}), **fixed, name: value}})


def _simulate(name: str, value: float) -> None:
    """Build a small ``newtonian_body12`` simulator with one argument changed."""
    arguments = {"sampling_frequency": 8.0, "synthesis": "seamless", "n_grid_points": 4, name: value}
    TwelveTestMassJointSimulator(TwelveTestMassConfig.model_validate(BASE), **arguments)


@pytest.fixture
def wrapper(tmp_path) -> Callable[..., NewtonianNoiseWithInstrument]:
    """Return a builder of a small ``newtonian_body12_et`` backend with some arguments changed."""
    frequencies = np.geomspace(0.1, 100.0, 50)
    path = tmp_path / "psd.txt"
    np.savetxt(path, np.column_stack([frequencies, 1e-45 * (1.0 + (5.0 / frequencies) ** 4)]))
    files = dict.fromkeys(("E1", "E2", "E3"), path)

    def build(**changes: Any) -> NewtonianNoiseWithInstrument:
        arguments = {
            "nn_config": BASE,
            "instrument_psd_files": files,
            "detectors": list(files),
            "duration": 64.0,
            "sampling_frequency": 8.0,
            "n_grid_points": 4,
        }
        if changes.get("mode") == "lfhf":
            arguments |= {"hf_psd_files": files, "cavern_psd_files": files}
        return NewtonianNoiseWithInstrument(**{**arguments, **changes})

    return build


def _check_range(cell: str, probe: Callable[[float], None], step: float) -> None:
    """Check the range written in ``cell`` (``> a``, ``≥ a``, ``a ≤ x ≤ b`` or ``a ≤ x < b``) at its ends.

    Args:
        cell: The text of the "Allowed" cell; text after a comma or semicolon is ignored.
        probe: Calls the code with one value; the code must raise ``ValueError`` for a value outside.
        step: How far from an end a value is tried on either side.
    """
    text = re.split(r"[,;]", cell)[0]
    number = r"(\d+(?:\.\d+)?)"
    if two_sided := re.fullmatch(rf"{number} ≤ x (≤|<) {number}", text):
        ends = [(float(two_sided[1]), True, 1.0), (float(two_sided[3]), two_sided[2] == "≤", -1.0)]
    else:
        one_sided = re.fullmatch(rf"(>|≥) {number}", text)
        assert one_sided, f"cannot read the range {cell!r}"
        ends = [(float(one_sided[2]), one_sided[1] == "≥", 1.0)]
    whole = step >= 1.0
    for end, closed, inward in ends:
        accepted, refused = [end + inward * step], [end - inward * step]
        (accepted if closed else refused).append(end)
        for value in accepted:
            probe(int(value) if whole else value)
        for value in refused:
            with pytest.raises(ValueError):  # noqa: PT011 -- pydantic and the constructors word it differently.
                probe(int(value) if whole else value)


@pytest.mark.parametrize(
    ("section", "group", "fixed", "names", "step"),
    [
        ("`geometry`", "geometry", {}, ("d_itm", "d_etm", "cavity_length", "tube_spacing"), 1e-3),
        ("`field`", "field", {}, ("p", "rayleigh_share", "level_factor"), 1e-3),
        ("`field`", "field", {}, ("spectrum",), 1e-20),
        ("Numerics", "numerics", {}, ("n_theta",), 1.0),
        ("Numerics", "numerics", {}, ("tolerance",), 1e-3),
        ("Numerics", "numerics", {}, ("rayleigh_n_azimuth",), 1.0),
        ("Numerics", "numerics", {"engine": "grid"}, ("n_polar",), 1.0),
        ("Numerics", "numerics", {"engine": "grid"}, ("n_azimuth",), 2.0),
    ],
)
def test_configuration_ranges(section: str, group: str, fixed: dict, names: tuple[str, ...], step: float) -> None:
    """The configuration accepts and refuses values as the "Allowed" column says."""
    probe = _nested(group, **fixed)
    for name in names:
        _check_range(_table(section)[name]["Allowed"], lambda value, name=name: probe(name, value), step)


def test_medium_ranges() -> None:
    """The medium accepts and refuses values as the "Allowed" column says (validation only, no evaluation)."""
    for name in ("c_s", "density"):
        _check_range(
            _table("`medium`")[name]["Allowed"],
            lambda value, name=name: MediumConfig(**{**BASE["medium"], name: value}),
            1e-3,
        )


def test_related_configuration_limits() -> None:
    """The limits that involve two fields hold: the speeds, the depth with a cavern, an odd grid."""
    assert _table("`medium`")["c_p"]["Allowed"] == "> `c_s`"
    with pytest.raises(ValueError, match="exceed"):
        _nested("medium")("c_p", BASE["medium"]["c_s"])
    assert _table("`geometry`")["depth"]["Allowed"] == "≥ 0"
    _compute({"cavern_radius": None, "geometry": {**BASE["geometry"], "depth": 0.0}})
    with pytest.raises(ValueError, match="smaller than the depth"):
        _compute({"cavern_radius": BASE["geometry"]["depth"]})
    with pytest.raises(ValueError, match="positive"):
        _compute({"cavern_radius": 0.0})
    with pytest.raises(ValueError, match="even"):
        _nested("numerics", engine="grid")("n_azimuth", 13)


def test_result_does_not_depend_on_the_cavern_radius() -> None:
    """The radius only enters the validity checks, as the guide says; removing the cavern changes the result."""

    def matrix(radius: float | None) -> np.ndarray:
        config = TwelveTestMassConfig.model_validate({**BASE, "cavern_radius": radius})
        return compute_twelve_tm_covariance(config, [5.0]).channel_matrix

    np.testing.assert_array_equal(matrix(10.0), matrix(20.0))
    assert not np.allclose(matrix(10.0), matrix(None), rtol=1e-2, atol=0.0)


def test_simulator_ranges() -> None:
    """``newtonian_body12`` accepts and refuses values as the "Allowed" column says."""
    table = _table("`TwelveTestMassJointSimulator`")
    for name, step in (("block_duration", 1.0), ("low_frequency_cutoff", 0.5), ("n_grid_points", 1.0)):
        _check_range(table[name]["Allowed"], lambda value, name=name: _simulate(name, value), step)
    with pytest.raises(ValueError, match="greater than zero"):
        _simulate("sampling_frequency", 0.0)
    config = TwelveTestMassConfig.model_validate(BASE)
    TwelveTestMassJointSimulator(config, sampling_frequency=8.0, segment_duration=0.25)
    with pytest.raises(ValueError, match="two samples"):
        TwelveTestMassJointSimulator(config, sampling_frequency=8.0, segment_duration=0.125)


def test_high_frequency_cutoff_limits(wrapper) -> None:
    """The cutoff lies more than 2 Hz above the low edge and at most at half the sampling frequency."""
    assert "more than 2 Hz above `low_frequency_cutoff`" in " ".join(PAGE.read_text(encoding="utf-8").split())
    assert simulator_module.MIN_BAND_WIDTH == 2.0
    for build in (
        lambda value: _simulate("high_frequency_cutoff", value),
        lambda value: wrapper(nn_high_frequency_cutoff=value),
    ):
        build(3.5)
        build(4.0)
        for value in (3.0, 4.5):
            with pytest.raises(ValueError, match="high_frequency_cutoff"):
                build(value)


def test_wrapper_ranges(wrapper) -> None:
    """``newtonian_body12_et`` accepts and refuses values as the "Allowed" column says."""
    table = _table("`NewtonianNoiseWithInstrument`")
    for name, step in (("block_duration", 1.0), ("low_frequency_cutoff", 0.5), ("n_grid_points", 1.0), ("kappa", 0.5)):
        _check_range(table[name]["Allowed"], lambda value, name=name: wrapper(**{name: value}), step)
    _check_range(table["a_ac"]["Allowed"], lambda value: wrapper(mode="lfhf", a_ac=value), 0.5)
    wrapper(kappa=(3.0, 1.0, 1.0))
    for change in ({"kappa": (3.0, 1.0)}, {"mode": "lfhf", "low_frequency_cutoff": 0.0}):
        with pytest.raises(ValueError):  # noqa: PT011 -- two different messages.
            wrapper(**change)


def test_numbers_in_the_text() -> None:
    """The warning threshold, the example of ``kR`` and the arguments of the typical settings match the code."""
    text = " ".join(PAGE.read_text(encoding="utf-8").split())
    threshold = f"{simulator_module.ENGINE_EVALUATION_WARNING_THRESHOLD:,}".replace(",", " ")
    assert f"warn above {threshold} evaluations" in text
    radius, speed, frequency = (
        float(value)
        for value in re.search(
            r"radius of (\d+) m and `c_s` = (\d+) m/s, `kR` reaches 1 at about (\d+) Hz", text
        ).groups()
    )
    assert speed / (2.0 * np.pi * radius) == pytest.approx(frequency, rel=0.02)
    raw = PAGE.read_text(encoding="utf-8")
    yaml_block = re.search(r"```yaml\n(.*?)```", raw, flags=re.DOTALL)[1]
    assert set(re.findall(r"^(\w+):", yaml_block, flags=re.MULTILINE)) <= set(
        inspect.signature(NewtonianNoiseWithInstrument).parameters
    )
    python_block = re.search(r"```python\n(.*?)```", raw, flags=re.DOTALL)[1]
    config = TwelveTestMassConfig.model_validate(BASE)
    simulator = eval(python_block, {"TwelveTestMassJointSimulator": TwelveTestMassJointSimulator, "config": config})  # noqa: S307 -- the page's own snippet.
    assert simulator.sampling_frequency == 32.0
