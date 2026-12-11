"""Tests for the public twelve-test-mass API: configuration, presets, the one-call covariance, save/load.

Spectra, targets and the explicit site in the non-preset tests are UNANCHORED: illustrative values chosen to exercise
the code, not a representative site. The preset values are asserted against their documented table. Grid runs use a
small direction grid to keep the CPU load low.
"""

from __future__ import annotations

import copy
import hashlib
import json
import warnings

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

import gwmock_newtonian_noise as package
from gwmock_newtonian_noise.families import CavityModel, equipartition_shear_to_p_ratio
from gwmock_newtonian_noise.seismic.medium import ElasticHalfSpace
from gwmock_newtonian_noise.twelve import (
    Curve,
    FieldConfig,
    TwelveCornerCovariance,
    TwelveTestMassConfig,
    compute_twelve_tm_covariance,
    list_presets,
    load_twelve_result,
    p_equipartition,
    per_type_psd,
    preset,
    read_curve_csv,
    save_twelve_result,
    twelve_corner_covariance,
)
from gwmock_newtonian_noise.twelve.config import MediumConfig

FREQUENCIES = np.array([1.0, 3.0, 5.0])
GRID = {"engine": "grid", "n_polar": 6, "n_azimuth": 12}
SITE = {
    "medium": {"c_p": 5000.0, "c_s": 2500.0, "density": 2700.0},
    "geometry": {
        "d_itm": 64.12,
        "d_etm": 536.35,
        "cavity_length": 10_000.0,
        "tube_spacing": 3.8,
        "inner_arm": "positive",
        "depth": 300.0,
    },
    "cavern_radius": 10.0,
}
SPECTRUM_TABLE = {"frequencies": [0.1, 100.0], "values": [1e-12, 1e-18]}
TARGET_TABLE = {"frequencies": [0.1, 100.0], "values": [1e-40, 1e-46]}


def _explicit(**overrides):
    """Return the data of a complete explicit configuration (no preset), with top-level ``overrides``."""
    data = {**copy.deepcopy(SITE), "field": {"spectrum": 2.0, "p": 1.0 / 3.0}}
    data.update(copy.deepcopy(overrides))
    return data


def _config(**overrides) -> TwelveTestMassConfig:
    return TwelveTestMassConfig.model_validate(_explicit(**overrides))


def _preset_config(name: str, **overrides) -> TwelveTestMassConfig:
    return TwelveTestMassConfig.model_validate({"preset": name, "field": {"spectrum": 2.0}, **overrides})


# --- presets ---------------------------------------------------------------------------------------------------


PRESET_TABLE = {
    "et_lf_triangle": {
        "medium": {"c_p": 5000.0, "c_s": 2500.0, "density": 2700.0},
        "geometry": {
            "d_itm": 64.12,
            "d_etm": 536.35,
            "cavity_length": 10_000.0,
            "tube_spacing": 3.8,
            "inner_arm": "positive",
            "depth": 300.0,
        },
        "cavern_radius": 10.0,
        "p": 1.0 / 3.0,
    },
    "simplified_400m": {
        "medium": {"c_p": 6000.0, "c_s": 3500.0, "density": 2500.0},
        "geometry": {
            "d_itm": 65.0,
            "d_etm": 465.0,
            "cavity_length": 10_000.0,
            "tube_spacing": 0.0,
            "inner_arm": "positive",
            "depth": 300.0,
        },
        "cavern_radius": 10.0,
        "p": 0.3,
    },
}


def test_presets_are_listed():
    """Presets are listed."""
    assert list_presets() == ("et_lf_triangle", "simplified_400m")


@pytest.mark.parametrize("name", sorted(PRESET_TABLE))
def test_preset_carries_every_documented_value(name):
    """Preset carries every documented value."""
    assert preset(name) == PRESET_TABLE[name]


@pytest.mark.parametrize("name", sorted(PRESET_TABLE))
def test_resolved_config_carries_the_preset_values(name):
    """Resolved config carries the preset values."""
    config = _preset_config(name)
    table = PRESET_TABLE[name]
    assert config.medium.model_dump() == table["medium"]
    assert {k: v for k, v in config.geometry.model_dump().items() if k != "orientation"} == table["geometry"]
    assert config.cavern_radius == table["cavern_radius"]
    assert config.fields[0].p == table["p"]
    assert config.numerics.engine == "quadrature"
    assert not config.has_rayleigh


def test_et_lf_triangle_chiral_distances():
    """Et lf triangle chiral distances."""
    distances = _preset_config("et_lf_triangle").geometry.to_layout().pair_distances(0)
    wanted = [64.148, 472.245, 505.398, 509.293, 536.353]
    found = np.sort(distances[np.triu_indices(4, 1)])
    assert [d for d in wanted if not np.isclose(found, d, atol=1e-3).any()] == []


def test_simplified_400m_pairs_on_one_arm_line_are_400_m_apart():
    """Simplified 400m pairs on one arm line are 400 m apart."""
    layout = _preset_config("simplified_400m").geometry.to_layout()
    distances = layout.pair_distances(0)
    assert np.isclose(distances, 400.0, atol=1e-9).any()
    assert np.isclose(distances.max(), 465.0)


def test_preset_returns_a_copy():
    """Preset returns a copy."""
    values = preset("et_lf_triangle")
    values["medium"]["c_p"] = 1.0
    assert preset("et_lf_triangle")["medium"]["c_p"] == 5000.0


def test_non_string_preset_is_a_validation_error():
    """A non-string preset (for example a YAML list) is rejected like an unknown name."""
    for bad in (["a"], {"a": 1}, 3):
        with pytest.raises(ValidationError, match="unknown preset"):
            TwelveTestMassConfig.model_validate({"preset": bad, "field": {"spectrum": 1.0}})
    with pytest.raises(ValueError, match="unknown preset"):
        preset(["a"])


def test_unknown_preset_lists_the_available_ones():
    """Unknown preset lists the available ones."""
    with pytest.raises(ValueError, match=r"unknown preset 'nope'.*et_lf_triangle.*simplified_400m"):
        preset("nope")
    with pytest.raises(ValidationError, match="unknown preset"):
        _preset_config("nope")


def test_explicit_values_override_the_preset():
    """Explicit values override the preset."""
    config = _preset_config("et_lf_triangle", geometry={"depth": 400.0}, field={"spectrum": 2.0, "p": 0.2})
    assert config.geometry.depth == 400.0
    assert config.geometry.d_itm == 64.12
    assert config.fields[0].p == 0.2


def test_preset_p_fills_every_corner_of_a_per_corner_field():
    """Preset p fills every corner of a per corner field."""
    fields = [{"spectrum": 1.0}, {"spectrum": 2.0, "p": 0.5}, {"spectrum": 3.0}]
    config = TwelveTestMassConfig.model_validate({"preset": "simplified_400m", "field": fields})
    assert [field.p for field in config.fields] == [0.3, 0.5, 0.3]


# --- configuration ---------------------------------------------------------------------------------------------


def test_explicit_config_needs_every_site_parameter():
    """Explicit config needs every site parameter."""
    for missing in ("medium", "geometry", "cavern_radius"):
        data = _explicit()
        del data[missing]
        with pytest.raises(ValidationError, match=missing):
            TwelveTestMassConfig.model_validate(data)
    with pytest.raises(ValidationError, match="p"):
        TwelveTestMassConfig.model_validate({**SITE, "field": {"spectrum": 1.0}})
    data = _explicit()
    del data["geometry"]["depth"]
    with pytest.raises(ValidationError, match="depth"):
        TwelveTestMassConfig.model_validate(data)


def test_spectrum_is_required_even_with_a_preset():
    """Spectrum is required even with a preset."""
    with pytest.raises(ValidationError, match="spectrum"):
        TwelveTestMassConfig.model_validate({"preset": "et_lf_triangle", "field": {}})


def test_cavern_may_be_switched_off_explicitly():
    """Cavern may be switched off explicitly."""
    config = _config(cavern_radius=None)
    assert config.to_cavity() is None
    assert _config().to_cavity() == CavityModel(radius=10.0)


@pytest.mark.parametrize(
    "overrides",
    [
        {"cavern_radius": 300.0},
        {"cavern_radius": -1.0},
        {"unknown": 1},
        {"medium": {"c_p": 2000.0, "c_s": 2500.0, "density": 2700.0}},
        {"geometry": {**SITE["geometry"], "inner_arm": "left"}},
        {"field": {"spectrum": -1.0, "p": 0.3}},
        {"field": {"spectrum": 1.0, "p": 1.5}},
        {"field": {"spectrum": 1.0, "p": 0.3, "rayleigh_share": 1.0}},
        {"field": {"spectrum": 1.0, "p": 0.3, "level_factor": -1.0}},
        {"numerics": {"tolerance": 1e-6, "engine": "grid"}},
        {"numerics": {"n_polar": 4}},
        {"numerics": {"engine": "closed_form"}, "field": {"spectrum": 1.0, "p": 0.3, "rayleigh_share": 0.2}},
        {"normalisation": {"mode": "test_mass"}},
        {"normalisation": {"mode": "none", "provenance": "x"}},
        {"normalisation": {"mode": "channel_mean", "provenance": "x", "target": [TARGET_TABLE] * 3}},
    ],
)
def test_invalid_configs_are_rejected(overrides):
    """Invalid configs are rejected."""
    with pytest.raises(ValidationError):
        _config(**overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"field": {"spectrum": True, "p": 0.3}},
        {"field": {"spectrum": 1.0, "p": True}},
        {"field": {"spectrum": 1.0, "p": 0.3, "level_factor": True}},
        {"field": {"spectrum": 1.0, "p": 0.3, "rayleigh_share": False}},
        {"cavern_radius": True},
        {"medium": {"c_p": True, "c_s": 0.5, "density": 2700.0}},
        {"geometry": {**SITE["geometry"], "depth": True}},
        {"numerics": {"n_theta": True}},
        {"field": {"spectrum": {"frequencies": [1.0, True], "values": [1.0, 2.0]}, "p": 0.3}},
    ],
)
def test_booleans_are_not_numbers(overrides):
    """A boolean (a YAML ``yes`` / ``true``) is rejected where a number is required."""
    with pytest.raises(ValidationError):
        _config(**overrides)


def test_integers_and_numeric_strings_are_accepted_as_numbers():
    """Integers and scientific notation without a dot (read as a string by YAML) are valid numbers."""
    config = TwelveTestMassConfig.from_yaml(
        "preset: et_lf_triangle\nfield: {spectrum: 2, p: 1e-1}\nnumerics: {n_theta: 8, tolerance: 1e-5}\n"
    )
    assert config.fields[0].spectrum == 2.0
    assert config.fields[0].p == 0.1
    assert config.numerics.tolerance == 1e-5
    assert config.numerics.n_theta == 8


def test_preset_with_a_ready_made_field_object():
    """A field given as a FieldConfig object keeps its own p; the preset only fills dict entries."""
    field = FieldConfig(spectrum=1.0, p=0.2)
    config = TwelveTestMassConfig.model_validate({"preset": "et_lf_triangle", "field": field})
    assert config.fields[0].p == 0.2
    assert config.geometry.depth == 300.0


def test_per_corner_field_needs_exactly_three_entries():
    """Per corner field needs exactly three entries."""
    entry = {"spectrum": 1.0, "p": 0.3}
    assert len(_config(field=[entry, entry, entry]).fields) == 3
    for bad in ([entry], [entry, entry], [entry] * 4):
        with pytest.raises(ValidationError):
            _config(field=bad)


def test_equivalent_spellings_hash_differently_but_compute_the_same():
    """The hash identifies the configuration as written; equivalent spellings give equal results."""
    shared = _config()
    spelled = _config(field=[{"spectrum": 2.0, "p": 1.0 / 3.0}] * 3)
    assert shared.config_hash != spelled.config_hash
    first = compute_twelve_tm_covariance(shared, FREQUENCIES)
    second = compute_twelve_tm_covariance(spelled, FREQUENCIES)
    np.testing.assert_array_equal(first.corner_blocks, second.corner_blocks)


def test_shared_field_is_used_by_all_corners():
    """Shared field is used by all corners."""
    config = _config()
    assert config.fields[0] is config.fields[1] is config.fields[2]


@pytest.mark.parametrize(
    "data",
    [
        _explicit(),
        _explicit(
            field=[
                {"spectrum": SPECTRUM_TABLE, "p": 0.2, "rayleigh_share": 0.1, "level_factor": 1.5},
                {"spectrum": 1e-15, "p": {"frequencies": [1.0, 10.0], "values": [0.1, 0.4]}},
                {"spectrum": 3e-15, "p": 0.05},
            ],
            numerics={"engine": "grid", "n_polar": 6, "n_azimuth": 12, "rayleigh_n_azimuth": 16},
            normalisation={"mode": "test_mass", "target": [TARGET_TABLE] * 3, "provenance": "illustrative"},
        ),
        {"preset": "simplified_400m", "field": {"spectrum": 2.0}, "numerics": {"tolerance": 1e-5}},
    ],
)
def test_yaml_round_trip(data):
    """Yaml round trip."""
    config = TwelveTestMassConfig.model_validate(data)
    text = config.to_yaml()
    again = TwelveTestMassConfig.from_yaml(text)
    assert again == config
    assert again.config_hash == config.config_hash
    assert again.to_yaml() == text
    assert isinstance(yaml.safe_load(text), dict)


def test_saved_yaml_is_complete_without_the_preset_values():
    """Saved yaml is complete without the preset values."""
    config = _preset_config("et_lf_triangle")
    data = yaml.safe_load(config.to_yaml())
    assert data["medium"]["c_p"] == 5000.0
    assert data["geometry"]["tube_spacing"] == 3.8
    assert data["preset"] == "et_lf_triangle"


def test_config_hash_is_the_sha256_of_the_canonical_json():
    """Config hash is the sha256 of the canonical json."""
    config = _config()
    canonical = json.dumps(config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    assert config.config_hash == hashlib.sha256(canonical.encode()).hexdigest()
    assert len(config.config_hash) == 64
    assert _config().config_hash == config.config_hash
    assert _config(cavern_radius=20.0).config_hash != config.config_hash
    assert _preset_config("et_lf_triangle").config_hash != config.config_hash


def test_yaml_must_be_a_mapping():
    """Yaml must be a mapping."""
    with pytest.raises(TypeError, match="mapping"):
        TwelveTestMassConfig.from_yaml("- 1\n- 2\n")


def test_curve_from_inline_arrays_and_numpy():
    """Curve from inline arrays and numpy."""
    curve = Curve.from_arrays(np.array([1.0, 10.0]), np.array([1e-10, 1e-12]))
    assert curve == Curve(frequencies=(1.0, 10.0), values=(1e-10, 1e-12))
    assert Curve.model_validate({"frequencies": np.array([1.0, 10.0]), "values": np.array([1.0, 2.0])})
    np.testing.assert_allclose(curve.evaluate(np.array([np.sqrt(10.0)])), [1e-11])
    with pytest.raises(ValueError, match="outside that range"):
        curve.evaluate(np.array([20.0]))


@pytest.mark.parametrize(
    "table",
    [
        {"frequencies": [1.0], "values": [1.0]},
        {"frequencies": [1.0, 2.0], "values": [1.0]},
        {"frequencies": [2.0, 1.0], "values": [1.0, 1.0]},
        {"frequencies": [1.0, 2.0], "values": [1.0, -1.0]},
        {"frequencies": [0.0, 2.0], "values": [1.0, 1.0]},
        {"frequencies": [1.0, 2.0], "values": [1.0, float("nan")]},
        {"path": "x.csv", "values": [1.0, 2.0]},
    ],
)
def test_invalid_curves_are_rejected(table):
    """Invalid curves are rejected."""
    with pytest.raises(ValidationError):
        Curve.model_validate(table)


def test_curve_from_csv_file_is_read_once_and_stored(tmp_path):
    """Curve from csv file is read once and stored."""
    (tmp_path / "psd.csv").write_text("# a comment\nf,psd\n1.0,1e-10\n\n10.0,1e-12\n", encoding="utf-8")
    assert read_curve_csv(tmp_path / "psd.csv") == ([1.0, 10.0], [1e-10, 1e-12])
    config_file = tmp_path / "config.yaml"
    data = _explicit(field={"spectrum": {"path": "psd.csv"}, "p": 0.3})
    config_file.write_text(yaml.safe_dump(data), encoding="utf-8")
    config = TwelveTestMassConfig.from_yaml_file(config_file)
    assert config.fields[0].spectrum == Curve(frequencies=(1.0, 10.0), values=(1e-10, 1e-12))
    (tmp_path / "psd.csv").write_text("1.0,5.0\n10.0,5.0\n", encoding="utf-8")
    assert "psd.csv" not in config.to_yaml()
    assert TwelveTestMassConfig.from_yaml(config.to_yaml()) == config


def test_curve_csv_errors(tmp_path):
    """Curve csv errors."""
    with pytest.raises(ValueError, match="does not exist"):
        read_curve_csv("missing.csv", tmp_path)
    (tmp_path / "empty.csv").write_text("# nothing\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no data rows"):
        read_curve_csv(tmp_path / "empty.csv")
    (tmp_path / "bad.csv").write_text("f,psd\n1.0,2.0\n3.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 3"):
        read_curve_csv(tmp_path / "bad.csv")
    (tmp_path / "three.csv").write_text("1.0,2.0,3.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        read_curve_csv(tmp_path / "three.csv")
    with pytest.raises(ValidationError, match="not both"):
        Curve.model_validate({"path": "x.csv", "frequencies": [1.0, 2.0]})


# --- helpers ---------------------------------------------------------------------------------------------------


def test_p_equipartition_value_and_consistency():
    """P equipartition value and consistency."""
    assert p_equipartition(5000.0, 2500.0) == pytest.approx(1.0 / 17.0)
    assert round(p_equipartition(5000.0, 2500.0), 3) == 0.059
    medium = ElasticHalfSpace(p_wave_speed=6000.0, s_wave_speed=3500.0, density=2500.0)
    assert p_equipartition(6000.0, 3500.0) == pytest.approx(1.0 / (1.0 + equipartition_shear_to_p_ratio(medium)))


@pytest.mark.parametrize(("c_p", "c_s"), [(2500.0, 2500.0), (1000.0, 2000.0), (5000.0, 0.0), (float("nan"), 1.0)])
def test_p_equipartition_rejects_non_physical_speeds(c_p, c_s):
    """P equipartition rejects non physical speeds."""
    with pytest.raises(ValueError, match="0 < c_s < c_p"):
        p_equipartition(c_p, c_s)


def test_per_type_psd_map():
    """Per type psd map."""
    spectrum = np.array([1.0, 2.0])
    types = per_type_psd(spectrum, 0.25)
    np.testing.assert_allclose(types["P"], 0.75 * spectrum)
    np.testing.assert_allclose(types["SV"], 1.125 * spectrum)
    np.testing.assert_allclose(types["SH"], types["SV"])
    # one-axis PSD and P fraction of the field recovered from the three type PSDs
    total = types["P"] + types["SV"] + types["SH"]
    np.testing.assert_allclose(total / 3.0, spectrum)
    np.testing.assert_allclose(types["P"] / total, 0.25)
    assert per_type_psd(1.0, np.array([0.0, 1.0]))["P"].tolist() == [0.0, 3.0]


def test_per_type_psd_rejects_invalid_input():
    """Per type psd rejects invalid input."""
    with pytest.raises(ValueError, match="spectrum"):
        per_type_psd(-1.0, 0.3)
    with pytest.raises(ValueError, match=r"p must be in \[0, 1\]"):
        per_type_psd(1.0, 1.2)


# --- the one-call API ------------------------------------------------------------------------------------------


def test_preset_use_warns_once_and_is_marked_provisional():
    """Preset use warns once and is marked provisional."""
    config = _preset_config("et_lf_triangle")
    with pytest.warns(UserWarning, match="provisional, replace before production data") as record:
        result = compute_twelve_tm_covariance(config, FREQUENCIES)
    assert len([w for w in record if issubclass(w.category, UserWarning)]) == 1
    assert result.metadata["provisional"] is True
    assert result.metadata["preset"] == "et_lf_triangle"


def test_explicit_config_does_not_warn():
    """Explicit config does not warn."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = compute_twelve_tm_covariance(_config(), FREQUENCIES)
    assert result.metadata["provisional"] is False
    assert result.metadata["preset"] is None


def test_result_has_the_documented_content_and_provenance():
    """Result has the documented content and provenance."""
    config = _config()
    result = compute_twelve_tm_covariance(config, FREQUENCIES)
    assert isinstance(result, TwelveCornerCovariance)
    assert result.channel_matrix.shape == (3, 3, 3)
    assert result.tm_matrix.shape == (3, 12, 12)
    assert set(result.type_blocks) == {"P", "SV", "SH"}
    pairs = result.pair_contributions(0, 1)
    np.testing.assert_allclose(pairs.sum(axis=(1, 2)), result.channel_matrix[:, 0, 1])
    meta = result.metadata
    assert meta["package_version"] == package.__version__
    assert meta["config_hash"] == config.config_hash
    assert TwelveTestMassConfig.from_yaml(meta["config_yaml"]) == config
    assert meta["engine"] == "quadrature"
    assert meta["nodes"] == meta["n_theta_max"] > 0
    assert meta["normalisation"] == "none"
    assert meta["level_factor"] == (1.0, 1.0, 1.0)
    assert meta["medium"] == {"c_p": 5000.0, "c_s": 2500.0, "density": 2700.0}


def test_result_equals_the_engine_called_directly():
    """Result equals the engine called directly."""
    config = _config()
    result = compute_twelve_tm_covariance(config, FREQUENCIES)
    direct = twelve_corner_covariance(
        FREQUENCIES,
        config.geometry.to_layout(),
        config.medium.to_medium(),
        2.0,
        1.0 / 3.0,
        cavity=CavityModel(radius=10.0),
    )
    np.testing.assert_array_equal(result.corner_blocks, direct.corner_blocks)


@pytest.mark.parametrize("name", sorted(PRESET_TABLE))
def test_end_to_end_on_both_presets(name):
    """End to end on both presets."""
    config = _preset_config(name)
    with pytest.warns(UserWarning, match="provisional"):
        result = compute_twelve_tm_covariance(config, FREQUENCIES)
    channel = result.channel_matrix
    assert np.all(np.isfinite(channel))
    np.testing.assert_allclose(channel, np.conj(np.swapaxes(channel, 1, 2)), atol=1e-30)
    assert np.all(np.einsum("fkk->fk", channel).real > 0.0)
    eigenvalues = np.linalg.eigvalsh(channel)
    assert np.all(eigenvalues > -1e-9 * np.abs(eigenvalues).max(axis=1, keepdims=True))
    assert result.metadata["engine"] == "quadrature"


def test_grid_and_closed_form_engines_run_through_the_api():
    """Grid and closed form engines run through the api."""
    grid = compute_twelve_tm_covariance(_config(numerics=GRID), FREQUENCIES)
    assert grid.metadata["engine"] == "grid"
    assert grid.metadata["nodes"] == grid.metadata["grid"]["size"] > 0
    closed = compute_twelve_tm_covariance(_config(numerics={"engine": "closed_form"}), FREQUENCIES)
    assert closed.metadata["engine"] == "closed_form"
    assert closed.metadata["nodes"] is None
    assert closed.channel_matrix.shape == (3, 3, 3)


def test_quadrature_and_grid_agree_through_the_api():
    """Quadrature and grid agree through the api."""
    quadrature = compute_twelve_tm_covariance(_config(), FREQUENCIES).channel_matrix
    grid = compute_twelve_tm_covariance(_config(numerics={**GRID, "n_polar": 24, "n_azimuth": 24}), FREQUENCIES)
    scale = np.abs(quadrature).max()
    assert np.abs(grid.channel_matrix - quadrature).max() < 0.05 * scale


def test_per_corner_fields_set_the_corner_levels():
    """Per corner fields set the corner levels."""
    spectra = [1.0, 2.0, 4.0]
    fields = [{"spectrum": s, "p": 1.0 / 3.0, "level_factor": 0.5} for s in spectra]
    result = compute_twelve_tm_covariance(_config(field=fields), FREQUENCIES)
    base = compute_twelve_tm_covariance(_config(field={"spectrum": 1.0, "p": 1.0 / 3.0}), FREQUENCIES)
    for corner, spectrum in enumerate(spectra):
        np.testing.assert_allclose(result.corner_blocks[corner], 0.5 * spectrum * base.corner_blocks[corner])
    assert result.metadata["level_factor"] == (0.5, 0.5, 0.5)


def test_tabulated_spectrum_and_p_are_interpolated():
    """Tabulated spectrum and p are interpolated."""
    spectrum = {"frequencies": [1.0, 10.0], "values": [1.0, 100.0]}
    p = {"frequencies": [1.0, 10.0], "values": [0.1, 0.4]}
    result = compute_twelve_tm_covariance(_config(field={"spectrum": spectrum, "p": p}), np.array([1.0, 10.0]))
    np.testing.assert_allclose(result.level[0], [1.0, 100.0])
    np.testing.assert_allclose(result.p[0], [0.1, 0.4])
    with pytest.raises(ValueError, match="spectrum covers"):
        compute_twelve_tm_covariance(_config(field={"spectrum": spectrum, "p": 0.3}), np.array([0.5]))


def test_rayleigh_share_adds_a_rayleigh_block():
    """Rayleigh share adds a rayleigh block."""
    field = {"spectrum": 2.0, "p": 1.0 / 3.0, "rayleigh_share": 0.4}
    result = compute_twelve_tm_covariance(_config(field=field, numerics={"rayleigh_n_azimuth": 16}), FREQUENCIES)
    assert "R" in result.type_blocks
    assert np.all(result.rayleigh_level > 0.0)
    assert result.metadata["rayleigh"] is True


def test_test_mass_normalisation_meets_its_target():
    """Test mass normalisation meets its target."""
    normalisation = {"mode": "test_mass", "target": TARGET_TABLE, "provenance": "illustrative power law"}
    result = compute_twelve_tm_covariance(_config(normalisation=normalisation), FREQUENCIES)
    wanted = Curve.model_validate(TARGET_TABLE).evaluate(FREQUENCIES)
    single = np.einsum("cfjj->cfj", result.corner_blocks).real.sum(axis=-1) / (4.0 * 10_000.0**2)
    np.testing.assert_allclose(single, np.broadcast_to(wanted, single.shape), rtol=1e-12)
    assert result.metadata["normalisation"] == "test_mass"
    assert result.metadata["normalisation_target"] == "illustrative power law"
    assert result.metadata["normalisation_factor"].shape == (3, FREQUENCIES.size)


def test_channel_mean_normalisation_meets_its_target():
    """Channel mean normalisation meets its target."""
    normalisation = {"mode": "channel_mean", "target": TARGET_TABLE, "provenance": "illustrative power law"}
    result = compute_twelve_tm_covariance(_config(normalisation=normalisation), FREQUENCIES)
    mean = np.einsum("fkk->f", result.channel_matrix).real / 3.0
    np.testing.assert_allclose(mean, Curve.model_validate(TARGET_TABLE).evaluate(FREQUENCIES), rtol=1e-12)
    assert result.metadata["normalisation"] == "channel_mean"


def test_per_corner_test_mass_targets():
    """Per corner test mass targets."""
    targets = [{"frequencies": [0.1, 100.0], "values": [s * 1e-40, s * 1e-46]} for s in (1.0, 2.0, 3.0)]
    normalisation = {"mode": "test_mass", "target": targets, "provenance": "illustrative"}
    result = compute_twelve_tm_covariance(_config(normalisation=normalisation), FREQUENCIES)
    single = np.einsum("cfjj->cfj", result.corner_blocks).real.sum(axis=-1) / (4.0 * 10_000.0**2)
    ratio = single / single[0]
    np.testing.assert_allclose(ratio[1], 2.0, rtol=1e-12)
    np.testing.assert_allclose(ratio[2], 3.0, rtol=1e-12)


def test_invalid_inputs_are_rejected():
    """Invalid inputs are rejected."""
    with pytest.raises(TypeError, match="TwelveTestMassConfig"):
        compute_twelve_tm_covariance(_explicit(), FREQUENCIES)
    for bad in ([], [0.0, 1.0], [[1.0, 2.0]], [1.0, np.nan]):
        with pytest.raises(ValueError, match="frequencies"):
            compute_twelve_tm_covariance(_config(), bad)


# --- save / load -----------------------------------------------------------------------------------------------


def _assert_identical(first: TwelveCornerCovariance, second: TwelveCornerCovariance) -> None:
    for name in ("frequencies", "corner_blocks", "coupling", "level", "p", "rayleigh_level"):
        assert np.array_equal(getattr(first, name), getattr(second, name)), name
        assert getattr(first, name).dtype == getattr(second, name).dtype
    assert first.corner_indices == second.corner_indices
    assert list(first.type_blocks) == list(second.type_blocks)
    for key in first.type_blocks:
        assert np.array_equal(first.type_blocks[key], second.type_blocks[key]), key
    assert set(first.metadata) == set(second.metadata)
    for key, value in first.metadata.items():
        if isinstance(value, np.ndarray):
            assert np.array_equal(value, second.metadata[key]), key
        else:
            assert value == second.metadata[key], key
    assert np.array_equal(first.channel_matrix, second.channel_matrix)


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {
            "normalisation": {"mode": "test_mass", "target": TARGET_TABLE, "provenance": "illustrative power law"},
            "field": {"spectrum": 2.0, "p": 0.3, "rayleigh_share": 0.3},
            "numerics": {"n_theta": 8, "rayleigh_n_azimuth": 16},
        },
        {"numerics": GRID},
        {"numerics": {"engine": "closed_form"}},
    ],
)
def test_save_and_load_reproduce_the_result_bit_identically(tmp_path, overrides):
    """Save and load reproduce the result bit identically."""
    result = compute_twelve_tm_covariance(_config(**overrides), FREQUENCIES)
    path = tmp_path / "result.npz"
    save_twelve_result(result, path)
    loaded = load_twelve_result(path)
    _assert_identical(result, loaded)
    assert isinstance(loaded.metadata["normalisation"], str)
    assert not loaded.corner_blocks.flags.writeable


def test_saved_result_carries_a_config_that_reproduces_it(tmp_path):
    """Saved result carries a config that reproduces it."""
    config = _preset_config("simplified_400m")
    with pytest.warns(UserWarning, match="provisional"):
        result = compute_twelve_tm_covariance(config, FREQUENCIES)
    save_twelve_result(result, tmp_path / "result.npz")
    stored = load_twelve_result(tmp_path / "result.npz").metadata
    again = TwelveTestMassConfig.from_yaml(stored["config_yaml"])
    assert again.config_hash == stored["config_hash"] == config.config_hash
    with pytest.warns(UserWarning, match="provisional"):
        repeated = compute_twelve_tm_covariance(again, FREQUENCIES)
    np.testing.assert_array_equal(repeated.corner_blocks, result.corner_blocks)


def test_load_rejects_foreign_and_unsupported_files(tmp_path):
    """Load rejects foreign and unsupported files."""
    np.savez(tmp_path / "other.npz", a=np.zeros(2))
    with pytest.raises(ValueError, match="not a twelve-test-mass result"):
        load_twelve_result(tmp_path / "other.npz")
    np.savez(tmp_path / "future.npz", description=np.array(json.dumps({"format_version": 99})))
    with pytest.raises(ValueError, match="unsupported result format version"):
        load_twelve_result(tmp_path / "future.npz")


def test_numpy_scalars_in_the_metadata_are_stored_as_python_numbers(tmp_path):
    """NumPy scalars in the metadata survive save and load as plain numbers."""
    result = compute_twelve_tm_covariance(_config(), FREQUENCIES)
    extra = TwelveCornerCovariance(
        frequencies=result.frequencies,
        corner_indices=result.corner_indices,
        corner_blocks=result.corner_blocks,
        coupling=result.coupling,
        type_blocks=dict(result.type_blocks),
        level=result.level,
        p=result.p,
        rayleigh_level=result.rayleigh_level,
        metadata={"x": np.float64(1.5), "n": np.int64(3), "flag": np.bool_(True)},
    )
    save_twelve_result(extra, tmp_path / "numpy.npz")
    loaded = load_twelve_result(tmp_path / "numpy.npz").metadata
    assert (loaded["x"], loaded["n"], loaded["flag"]) == (1.5, 3, True)
    assert type(loaded["n"]) is int


def test_save_rejects_metadata_it_cannot_store(tmp_path):
    """Save rejects metadata it cannot store."""
    result = compute_twelve_tm_covariance(_config(), FREQUENCIES)
    bad = TwelveCornerCovariance(
        frequencies=result.frequencies,
        corner_indices=result.corner_indices,
        corner_blocks=result.corner_blocks,
        coupling=result.coupling,
        type_blocks=dict(result.type_blocks),
        level=result.level,
        p=result.p,
        rayleigh_level=result.rayleigh_level,
        metadata={"callable": print},
    )
    with pytest.raises(TypeError, match="cannot store metadata"):
        save_twelve_result(bad, tmp_path / "bad.npz")


def _with_metadata(metadata):
    """Return a result of the default configuration carrying ``metadata``."""
    result = compute_twelve_tm_covariance(_config(), FREQUENCIES)
    return TwelveCornerCovariance(
        frequencies=result.frequencies,
        corner_indices=result.corner_indices,
        corner_blocks=result.corner_blocks,
        coupling=result.coupling,
        type_blocks=dict(result.type_blocks),
        level=result.level,
        p=result.p,
        rayleigh_level=result.rayleigh_level,
        metadata=metadata,
    )


def test_save_rejects_list_metadata(tmp_path):
    """Lists are rejected because they would come back as tuples."""
    with pytest.raises(TypeError, match="list"):
        save_twelve_result(_with_metadata({"x": [1, 2]}), tmp_path / "list.npz")


def test_save_rejects_object_arrays_before_writing(tmp_path):
    """An object array in the metadata is rejected and no file is created."""
    bad = _with_metadata({"x": np.array([object()], dtype=object)})
    with pytest.raises(TypeError, match="object arrays"):
        save_twelve_result(bad, tmp_path / "obj.npz")
    assert not (tmp_path / "obj.npz").exists()


def test_loaded_metadata_arrays_are_read_only(tmp_path):
    """Metadata arrays are read-only after a round trip."""
    save_twelve_result(_with_metadata({"x": np.arange(3.0)}), tmp_path / "arr.npz")
    loaded = load_twelve_result(tmp_path / "arr.npz").metadata["x"]
    assert not loaded.flags.writeable
    np.testing.assert_array_equal(loaded, np.arange(3.0))


@pytest.mark.parametrize("name", ["c_p", "c_s", "density"])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_medium_rejects_non_finite_values(name, value):
    """NaN and infinity are rejected for every medium value."""
    values = {"c_p": 5000.0, "c_s": 2500.0, "density": 2700.0, name: value}
    with pytest.raises(ValidationError):
        MediumConfig(**values)


# --- namespace -------------------------------------------------------------------------------------------------


def test_public_names_are_exported_from_the_package():
    """Public names are exported from the package."""
    for name in (
        "TwelveTestMassConfig",
        "TwelveCornerCovariance",
        "compute_twelve_tm_covariance",
        "list_presets",
        "load_twelve_result",
        "p_equipartition",
        "per_type_psd",
        "save_twelve_result",
    ):
        assert name in package.__all__
        assert getattr(package, name) is getattr(__import__("gwmock_newtonian_noise.twelve", fromlist=[name]), name)
