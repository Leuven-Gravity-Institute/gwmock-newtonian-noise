"""Tests for the per-corner field parameters and the ``test_mass`` / ``channel_mean`` normalisations.

Every numeric value is UNANCHORED: an illustrative crustal medium (5000 / 2500 m/s, 2700 kg/m^3), a flat level,
a chiral-layout-like geometry and power-law targets, chosen to exercise the code, not a representative site. The
invariants run on both engines (1-D quadrature and a small direction grid); the grid is small to keep the CPU
load low. The stored 3-7 Hz values were produced by the quadrature engine with the medium, layout, cavern, ``p``
and corner levels (0, +2, -2 dB) defined below.
"""

from __future__ import annotations

import numpy as np
import pytest

from gwmock_newtonian_noise.detector import TwelveMassLayout
from gwmock_newtonian_noise.families import BodyWaveFamily, CavityModel, RayleighFamily, uniform_sphere_density
from gwmock_newtonian_noise.seismic.field import RayleighWaveFieldConfig
from gwmock_newtonian_noise.seismic.medium import ElasticHalfSpace
from gwmock_newtonian_noise.seismic.spectrum import uniform_directional_density
from gwmock_newtonian_noise.twelve import (
    CornerField,
    TwelveCornerCovariance,
    apply_corner_fields,
    corner_arrays,
    normalise_channel_mean,
    normalise_test_mass,
    twelve_corner_covariance,
)
from gwmock_newtonian_noise.twelve.corners import horizontal_psd_at_depth
from gwmock_newtonian_noise.twelve.normalisation import interpolate_target, single_mass_psd
from gwmock_newtonian_noise.twelve.quadrature import horizontal_psd_per_type

MEDIUM = ElasticHalfSpace(p_wave_speed=5000.0, s_wave_speed=2500.0, density=2700.0)
CAVITY = CavityModel(radius=10.0)
DEPTH = 300.0
LAYOUT = TwelveMassLayout(
    d_itm=64.12, d_etm=536.35, cavity_length=10_000.0, tube_spacing=0.0, inner_arm="positive", depth=DEPTH
)
GRID = {"n_polar": 6, "n_azimuth": 12}
FREQUENCIES = np.array([0.02, 0.3, 1.3, 3.0, 5.0])
CORNER_DB = np.array([0.0, 2.0, -2.0])
PROVENANCE = "illustrative power law"


def _options(engine: str) -> dict[str, int]:
    return dict(GRID) if engine == "grid" else {}


def _build(engine: str = "quadrature", frequencies=FREQUENCIES, level=1.0, p=1.0 / 3.0, **kwargs):
    return twelve_corner_covariance(
        frequencies, LAYOUT, MEDIUM, level, p, cavity=CAVITY, engine=engine, **_options(engine), **kwargs
    )


def _unequal_level(frequencies) -> np.ndarray:
    return (10.0 ** (CORNER_DB / 10.0))[:, None] * np.ones((3, np.size(frequencies)))


def _power_law(amplitude: float, slope: float, low: float = 0.005, high: float = 50.0):
    """Return an ``(f, psd)`` pair ``amplitude f^slope`` on a log grid."""
    grid = np.geomspace(low, high, 7)
    return grid, amplitude * grid**slope


def _coherence(result: TwelveCornerCovariance) -> np.ndarray:
    """Return the ``(F, 3, 3)`` real coherence matrix of the channels."""
    matrix = result.channel_matrix
    scale = np.sqrt(np.einsum("fkk->fk", matrix).real)
    return (matrix / (scale[:, :, None] * scale[:, None, :])).real


def _rayleigh(level: float = 1.0) -> RayleighFamily:
    config = RayleighWaveFieldConfig(
        medium=MEDIUM,
        surface_displacement_psd=lambda f: np.full(np.shape(f), level),
        directional_density=uniform_directional_density,
        n_azimuth=12,
    )
    return RayleighFamily(field=config, n_depth=60)


@pytest.fixture(scope="module", params=["quadrature", "grid"])
def engine(request: pytest.FixtureRequest) -> str:
    """Engine under test: the normalisations only see the result object."""
    return request.param


@pytest.fixture(scope="module")
def unequal(engine: str) -> TwelveCornerCovariance:
    """Result with unequal corner levels (0, +2, -2 dB) and p = 1/3."""
    return _build(engine, level=_unequal_level(FREQUENCIES))


class TestCornerField:
    """The corner container evaluates to ``(3, F)`` arrays and validates its inputs."""

    def test_level_is_factor_times_spectrum(self) -> None:
        """The level of corner c is ``F_c S_c(f)``; p and the share are evaluated per corner."""
        fields = [
            CornerField(spectrum=lambda f: 2.0 * f, p=0.1, level_factor=1.0),
            CornerField(spectrum=3.0, p=lambda f: 0.2 + 0.0 * f, rayleigh_share=0.25, level_factor=4.0),
            CornerField(spectrum=np.array([1.0, 2.0, 3.0]), p=np.array([0.1, 0.2, 0.3]), level_factor=0.5),
        ]
        freqs = np.array([1.0, 2.0, 3.0])
        arrays = corner_arrays(fields, freqs)
        assert arrays.level.shape == (3, 3)
        assert np.allclose(arrays.level[0], 2.0 * freqs)
        assert np.allclose(arrays.level[1], 12.0)
        assert np.allclose(arrays.level[2], 0.5 * np.array([1.0, 2.0, 3.0]))
        assert np.allclose(arrays.p[1], 0.2)
        assert np.allclose(arrays.rayleigh_share[1], 0.25)
        assert not np.any(arrays.rayleigh_share[[0, 2]])

    def test_single_field_means_identical_corners(self) -> None:
        """One explicitly passed field applies to all three corners."""
        arrays = corner_arrays(CornerField(spectrum=2.0, p=0.3, level_factor=0.25), [1.0, 2.0])
        assert np.allclose(arrays.level, 0.5)
        assert np.allclose(arrays.p, 0.3)

    @pytest.mark.parametrize(
        "field",
        [
            CornerField(spectrum=-1.0, p=0.3),
            CornerField(spectrum=1.0, p=1.5),
            CornerField(spectrum=1.0, p=0.3, rayleigh_share=1.0),
            CornerField(spectrum=np.nan, p=0.3),
            CornerField(spectrum=np.ones(5), p=0.3),
        ],
    )
    def test_rejects_invalid_values(self, field: CornerField) -> None:
        """Negative or non-finite spectra, p > 1, a share of one and wrong shapes are rejected."""
        with pytest.raises(ValueError, match="must"):
            corner_arrays(field, [1.0, 2.0])

    def test_rejects_invalid_level_factor_count_and_frequencies(self) -> None:
        """Negative level factors, a wrong number of corners and bad frequency grids are rejected."""
        with pytest.raises(ValueError, match="level_factor"):
            CornerField(spectrum=1.0, p=0.3, level_factor=-1.0)
        with pytest.raises(ValueError, match="sequence of 3"):
            corner_arrays([CornerField(spectrum=1.0, p=0.3)] * 2, [1.0])
        with pytest.raises(ValueError, match="frequencies"):
            corner_arrays(CornerField(spectrum=1.0, p=0.3), [0.0])


class TestApplyCornerFields:
    """Per-corner fields go through ``recombine``: same numbers as building the engine with ``(3, F)`` inputs."""

    def test_matches_engine_with_array_inputs(self, engine: str) -> None:
        """Applying the fields equals a direct engine run with the corresponding ``(3, F)`` level and ``p``."""
        base = _build(engine)
        fields = [
            CornerField(spectrum=1.0, p=0.2, level_factor=1.0),
            CornerField(spectrum=lambda f: 2.0 / (1.0 + f), p=0.4, level_factor=2.0),
            CornerField(spectrum=3.0, p=lambda f: 0.1 + 0.05 * f, level_factor=0.5),
        ]
        applied = apply_corner_fields(base, fields)
        arrays = corner_arrays(fields, FREQUENCIES)
        direct = _build(engine, level=arrays.level, p=arrays.p)
        assert np.allclose(applied.corner_blocks, direct.corner_blocks, rtol=1e-12, atol=0.0)
        assert applied.metadata["level_factor"] == (1.0, 2.0, 0.5)

    def test_level_factor_is_an_overall_factor_per_corner(self, engine: str) -> None:
        """``F`` only multiplies the corner block (kappa = 2 means a quarter of the power)."""
        base = _build(engine)
        mitigated = apply_corner_fields(
            base,
            [CornerField(spectrum=1.0, p=1.0 / 3.0, level_factor=f) for f in (1.0, 0.25, 1.0)],
        )
        assert np.allclose(mitigated.corner_blocks[1], 0.25 * base.corner_blocks[1], rtol=1e-12, atol=0.0)
        assert np.allclose(mitigated.corner_blocks[[0, 2]], base.corner_blocks[[0, 2]], rtol=1e-12, atol=0.0)

    def test_fields_drop_a_stale_normalisation(self) -> None:
        """Fields set the level absolutely, so a previous normalisation is not reported any more."""
        normalised = normalise_test_mass(_build(), _power_law(1e-25, -3.0), provenance=PROVENANCE)
        result = apply_corner_fields(normalised, CornerField(spectrum=1.0, p=0.3))
        assert not any(key.startswith("normalisation") for key in result.metadata)
        assert np.allclose(result.level, 1.0)
        assert "normalisation" in normalised.metadata  # the input is untouched.

    def test_rayleigh_share_needs_its_inputs(self) -> None:
        """A positive share needs a Rayleigh unit block, the family and the depth."""
        field = CornerField(spectrum=1.0, p=0.3, rayleigh_share=0.2)
        with pytest.raises(ValueError, match="built with a Rayleigh field"):
            apply_corner_fields(_build(), field)
        with_rayleigh = _build(rayleigh=_rayleigh())
        with pytest.raises(ValueError, match="Rayleigh family and the mass depth"):
            apply_corner_fields(with_rayleigh, field)

    def test_share_below_the_rayleigh_depth_raises(self) -> None:
        """Where the Rayleigh field has decayed to nothing, a positive share has no meaning."""
        rayleigh = _rayleigh()
        base = _build(frequencies=[2.0], rayleigh=rayleigh)
        with pytest.raises(ValueError, match="no horizontal displacement"):
            apply_corner_fields(
                base, CornerField(spectrum=1.0, p=0.3, rayleigh_share=0.2), rayleigh=rayleigh, depth=2.0e5
            )

    def test_zero_share_adds_no_rayleigh(self) -> None:
        """Share 0 sets the Rayleigh level to zero even if the result carries a Rayleigh block."""
        result = apply_corner_fields(_build(rayleigh=_rayleigh()), CornerField(spectrum=1.0, p=0.3))
        assert not np.any(result.rayleigh_level)

    @pytest.mark.parametrize("share", [0.1, 0.5, 0.8])
    def test_rayleigh_share_round_trip(self, share: float) -> None:
        """The share of the resulting levels, evaluated directly from the families, equals the requested one."""
        frequencies = np.array([0.5, 2.0])
        rayleigh = _rayleigh()
        base = _build(frequencies=frequencies, rayleigh=rayleigh)
        result = apply_corner_fields(
            base, CornerField(spectrum=2.0, p=0.3, rayleigh_share=share), rayleigh=rayleigh, depth=DEPTH
        )
        for index, frequency in enumerate(frequencies):
            position = np.array([[0.0, 0.0, DEPTH]])
            body = BodyWaveFamily(
                medium=MEDIUM,
                p_psd=lambda f: np.full(np.shape(f), 3.0 * 0.3 * 2.0),
                sv_psd=lambda f: np.full(np.shape(f), 1.5 * 0.7 * 2.0),
                sh_psd=lambda f: np.full(np.shape(f), 1.5 * 0.7 * 2.0),
                directional_density=uniform_sphere_density,
                free_surface=True,
                n_polar=96,
                n_azimuth=4,
            )
            u_body = body.displacement(position, frequency)[:, 0, :]
            horizontal_body = np.sum(
                body.mode_power(frequency) * 0.5 * (abs(u_body[:, 0]) ** 2 + abs(u_body[:, 1]) ** 2)
            )
            u_ray = rayleigh.displacement(position, frequency)[:, 0, :]
            horizontal_ray = result.rayleigh_level[0, index] * np.sum(
                rayleigh.field.azimuth_weights() * 0.5 * (abs(u_ray[:, 0]) ** 2 + abs(u_ray[:, 1]) ** 2)
            )
            assert horizontal_ray / (horizontal_body + horizontal_ray) == pytest.approx(share, rel=2e-3)

    def test_body_horizontal_psd_in_the_deep_limit(self) -> None:
        """Far below the surface the equipartitioned field has one-axis PSD twice the incoming one (all axes)."""
        p_eq = 1.0 / (1.0 + 2.0 * (MEDIUM.p_wave_speed / MEDIUM.s_wave_speed) ** 3)
        depth = 10 * MEDIUM.p_wave_speed / 5.0
        body, surface = horizontal_psd_at_depth(_rayleigh(), depth, np.array([5.0]))
        total = 3.0 * p_eq * body[0, 0] + 1.5 * (1.0 - p_eq) * (body[0, 1] + body[0, 2])
        assert total == pytest.approx(2.0, rel=2e-2)
        assert surface[0] == pytest.approx(0.0, abs=1e-12)  # Rayleigh waves have decayed.

    def test_horizontal_psd_reports_non_convergence(self) -> None:
        """An unreachable tolerance raises instead of returning an unconverged value."""
        with pytest.raises(RuntimeError, match="did not converge"):
            horizontal_psd_per_type(5.0, MEDIUM, DEPTH, tolerance=0.0)


class TestTargets:
    """Targets are ``(f, psd)`` arrays with log-log interpolation; out-of-range frequencies raise."""

    def test_power_law_is_exact_between_nodes(self) -> None:
        """A power law is reproduced exactly by log-log interpolation."""
        target = _power_law(3e-25, -2.0)
        frequencies = np.array([0.0123, 0.7, 9.1])
        assert np.allclose(interpolate_target(target, frequencies), 3e-25 * frequencies**-2.0, rtol=1e-12, atol=0.0)

    @pytest.mark.parametrize("frequency", [0.001, 60.0])
    def test_outside_the_range_raises(self, frequency: float) -> None:
        """Frequencies below or above the table raise."""
        with pytest.raises(ValueError, match="outside that range"):
            interpolate_target(_power_law(1.0, -1.0), np.array([frequency]))

    @pytest.mark.parametrize(
        "target",
        [
            ([1.0], [1.0]),
            ([1.0, 2.0], [1.0]),
            ([2.0, 1.0], [1.0, 1.0]),
            ([1.0, 2.0], [1.0, -1.0]),
            ([0.0, 2.0], [1.0, 1.0]),
            ([1.0, np.nan], [1.0, 1.0]),
            ("ab", "cd"),
        ],
    )
    def test_malformed_targets_raise(self, target) -> None:
        """Too few points, unequal lengths, decreasing or non-positive frequencies, non-positive PSDs, text."""
        with pytest.raises(ValueError, match="target"):
            interpolate_target(target, np.array([1.0]))


class TestTestMass:
    """``test_mass``: every corner's single-mass strain-equivalent PSD equals its target."""

    def test_single_mass_psd_equals_target(self, unequal: TwelveCornerCovariance) -> None:
        """One target for all corners: ``S_1`` equals it to 1e-10 relative, with unequal corner levels."""
        target = _power_law(1e-25, -3.0)
        result = normalise_test_mass(unequal, target, provenance=PROVENANCE)
        expected = interpolate_target(target, FREQUENCIES)
        assert np.allclose(single_mass_psd(result), expected[None, :], rtol=1e-10, atol=0.0)

    def test_per_corner_targets(self, unequal: TwelveCornerCovariance) -> None:
        """One target per corner (e.g. a different mitigation each) is honoured corner by corner."""
        targets = [_power_law(amplitude, -3.0) for amplitude in (1e-25, 4e-25, 0.25e-25)]
        result = normalise_test_mass(unequal, targets, provenance=PROVENANCE)
        for corner, target in enumerate(targets):
            expected = interpolate_target(target, FREQUENCIES)
            assert np.allclose(single_mass_psd(result)[corner], expected, rtol=1e-10, atol=0.0)

    def test_coherence_and_three_quarters_reduction_preserved(self, engine: str) -> None:
        """Coherences are unchanged; at low frequency the channel PSD is 3/4 of four independent masses."""
        base = _build(engine, frequencies=[0.02])
        result = normalise_test_mass(base, _power_law(1e-25, -3.0), provenance=PROVENANCE)
        assert np.allclose(_coherence(result), _coherence(base), rtol=0.0, atol=1e-12)
        ratio_before = base.channel_matrix[0, 0, 0].real / (4.0 * single_mass_psd(base)[0, 0])
        ratio_after = result.channel_matrix[0, 0, 0].real / (4.0 * single_mass_psd(result)[0, 0])
        assert ratio_after == pytest.approx(ratio_before, rel=1e-12)
        assert ratio_after == pytest.approx(0.75, abs=2e-3)

    def test_level_factor_drops_out(self, engine: str) -> None:
        """Under ``test_mass`` the level factor of a corner is irrelevant: the target carries it."""
        target = _power_law(1e-25, -3.0)
        plain = normalise_test_mass(_build(engine), target, provenance=PROVENANCE)
        scaled = normalise_test_mass(_build(engine, level=7.0), target, provenance=PROVENANCE)
        assert np.allclose(plain.corner_blocks, scaled.corner_blocks, rtol=1e-10, atol=0.0)

    def test_sum_rule_metadata_and_recombine(self, unequal: TwelveCornerCovariance) -> None:
        """Pair contributions still sum to the channel matrix; the mode and target are recorded."""
        result = normalise_test_mass(unequal, _power_law(1e-25, -3.0), provenance=PROVENANCE)
        for k in range(3):
            for l in range(3):  # noqa: E741 -- interferometer indices.
                total = result.pair_contributions(k, l).sum(axis=(-1, -2))
                assert np.allclose(total, result.channel_matrix[:, k, l], rtol=1e-12, atol=0.0)
        assert result.metadata["normalisation"] == "test_mass"
        assert result.metadata["normalisation_target"] == PROVENANCE
        assert result.metadata["normalisation_factor"].shape == (3, FREQUENCIES.size)
        assert not result.metadata["normalisation_factor"].flags.writeable
        # The input is untouched and the unit blocks are shared, so recombine keeps the factor.
        assert "normalisation" not in unequal.metadata
        again = result.recombine(p=1.0 / 3.0)
        assert np.allclose(again.corner_blocks, result.corner_blocks, rtol=1e-12, atol=0.0)
        # A new p keeps the old factor: the single-mass target is then no longer met (normalise again).
        moved = result.recombine(p=0.9)
        target = interpolate_target(_power_law(1e-25, -3.0), FREQUENCIES)
        assert not np.allclose(single_mass_psd(moved), target[None, :], rtol=1e-3, atol=0.0)
        renormalised = normalise_test_mass(moved, _power_law(1e-25, -3.0), provenance=PROVENANCE)
        assert np.allclose(single_mass_psd(renormalised), target[None, :], rtol=1e-10, atol=0.0)

    def test_errors(self) -> None:
        """Out-of-range targets, a missing provenance, a bad target count and a zero level raise."""
        base = _build(frequencies=[1.0, 2.0])
        with pytest.raises(ValueError, match="outside that range"):
            normalise_test_mass(base, _power_law(1.0, -1.0, low=1.5, high=50.0), provenance=PROVENANCE)
        with pytest.raises(ValueError, match="provenance"):
            normalise_test_mass(base, _power_law(1.0, -1.0), provenance="")
        with pytest.raises(ValueError, match="one \\(f, psd\\) pair or 3"):
            normalise_test_mass(base, [_power_law(1.0, -1.0)] * 4, provenance=PROVENANCE)
        for bad in (None, 5, "abc"):
            with pytest.raises(ValueError, match="one \\(f, psd\\) pair or 3"):
                normalise_test_mass(base, bad, provenance=PROVENANCE)
        with pytest.raises(ValueError, match="zero single-mass level"):
            normalise_test_mass(_build(frequencies=[1.0, 2.0], level=0.0), _power_law(1.0, -1.0), provenance=PROVENANCE)


class TestChannelMean:
    """``channel_mean``: one factor per frequency sets the mean channel PSD and keeps everything else."""

    def test_mean_channel_psd_equals_target(self, unequal: TwelveCornerCovariance) -> None:
        """The mean of the three channel PSDs equals the target to 1e-10."""
        target = _power_law(2e-24, -2.5)
        result = normalise_channel_mean(unequal, target, provenance=PROVENANCE)
        mean_psd = np.einsum("fkk->f", result.channel_matrix).real / 3.0
        assert np.allclose(mean_psd, interpolate_target(target, FREQUENCIES), rtol=1e-10, atol=0.0)

    def test_coherence_unchanged_and_corner_ratios_kept(self, unequal: TwelveCornerCovariance) -> None:
        """Coherence matrix unchanged to 1e-12; every corner block is multiplied by the same factor."""
        result = normalise_channel_mean(unequal, _power_law(2e-24, -2.5), provenance=PROVENANCE)
        assert np.allclose(_coherence(result), _coherence(unequal), rtol=0.0, atol=1e-12)
        factor = result.corner_blocks[0, :, 0, 0] / unequal.corner_blocks[0, :, 0, 0]
        for corner in range(3):
            assert np.allclose(
                result.corner_blocks[corner],
                factor[:, None, None] * unequal.corner_blocks[corner],
                rtol=1e-12,
                atol=0.0,
            )
        assert np.allclose(result.metadata["normalisation_factor"], factor[None, :], rtol=1e-12, atol=0.0)

    def test_identical_corners_every_channel_equals_the_target(self, engine: str) -> None:
        """With identical corners all three channel PSDs equal the target."""
        target = _power_law(2e-24, -2.5)
        result = normalise_channel_mean(_build(engine), target, provenance=PROVENANCE)
        diagonal = np.einsum("fkk->fk", result.channel_matrix).real
        assert np.allclose(diagonal, interpolate_target(target, FREQUENCIES)[:, None], rtol=1e-9, atol=0.0)

    def test_sum_rule_and_metadata(self, unequal: TwelveCornerCovariance) -> None:
        """The sum rule holds and the mode and provenance are recorded."""
        result = normalise_channel_mean(unequal, _power_law(2e-24, -2.5), provenance=PROVENANCE)
        total = result.pair_contributions(0, 1).sum(axis=(-1, -2))
        assert np.allclose(total, result.channel_matrix[:, 0, 1], rtol=1e-12, atol=0.0)
        assert result.metadata["normalisation"] == "channel_mean"
        assert result.metadata["normalisation_target"] == PROVENANCE
        assert not result.metadata["normalisation_factor"].flags.writeable

    def test_errors(self) -> None:
        """Out-of-range targets and a zero channel level raise."""
        with pytest.raises(ValueError, match="outside that range"):
            normalise_channel_mean(_build(), _power_law(1.0, -1.0, low=0.1, high=50.0), provenance=PROVENANCE)
        with pytest.raises(ValueError, match="sum to zero"):
            normalise_channel_mean(_build(level=0.0), _power_law(1.0, -1.0), provenance=PROVENANCE)


#: Correlation of IF pairs (0,1), (0,2), (1,2) at 3, 4, 5, 6, 7 Hz (quadrature engine, tolerance 1e-6).
STORED_ALPHA = {
    (0, 1): [-0.15787, -0.04084, 0.07415, 0.15348, 0.14308],
    (0, 2): [-0.17020, -0.11849, -0.02367, 0.03617, 0.06401],
    (1, 2): [-0.16263, -0.07078, 0.03653, 0.10863, 0.11304],
}


LOW_FREQUENCIES = np.array([0.01, 0.02])


@pytest.fixture(scope="module")
def low_frequency() -> TwelveCornerCovariance:
    """Result at 0.01 and 0.02 Hz with corner levels 0, +2 and -2 dB."""
    return _build(frequencies=LOW_FREQUENCIES, level=_unequal_level(LOW_FREQUENCIES))


class TestUnequalCorners:
    """Corner levels of 0, +2 and -2 dB: low-frequency invariants and a stored 3-7 Hz non-regression."""

    def test_low_frequency_correlation_and_equal_channel_psds(self, low_frequency: TwelveCornerCovariance) -> None:
        """Alpha = -0.5 for all three pairs and equal channel PSDs to 1e-3, despite unequal corner levels."""
        coherence = _coherence(low_frequency)
        for k, l in ((0, 1), (0, 2), (1, 2)):  # noqa: E741 -- interferometer indices.
            assert np.allclose(coherence[:, k, l], -0.5, atol=1e-3)
        diagonal = np.einsum("fkk->fk", low_frequency.channel_matrix).real
        assert np.allclose(diagonal / diagonal[:, :1], 1.0, atol=1e-3)

    def test_low_frequency_invariants_survive_normalisation(self, low_frequency: TwelveCornerCovariance) -> None:
        """Both normalisations keep alpha = -0.5 and equal PSDs (they scale, they do not mix)."""
        for result in (
            normalise_test_mass(low_frequency, _power_law(1e-25, -3.0), provenance=PROVENANCE),
            normalise_channel_mean(low_frequency, _power_law(1e-25, -3.0), provenance=PROVENANCE),
        ):
            coherence = _coherence(result)
            assert np.allclose(coherence[:, 0, 1], -0.5, atol=1e-3)
            diagonal = np.einsum("fkk->fk", result.channel_matrix).real
            assert np.allclose(diagonal / diagonal[:, :1], 1.0, atol=1e-3)

    def test_null_stream_vanishes_corner_by_corner(self, low_frequency: TwelveCornerCovariance) -> None:
        """The null stream ``(h1 + h2 + h3) / sqrt(3)`` receives (almost) nothing from each corner separately."""
        null = low_frequency.coupling.sum(axis=0) / np.sqrt(3.0)
        for corner, indices in enumerate(low_frequency.corner_indices):
            block = low_frequency.corner_blocks[corner].real
            idx = list(indices)
            null_psd = np.einsum("i,fij,j->f", null[idx], block, null[idx])
            channel_psd = np.einsum("i,fij,j->f", low_frequency.coupling[0][idx], block, low_frequency.coupling[0][idx])
            assert np.all(null_psd / channel_psd < 1e-3)

    def test_stored_values_agree_with_the_direction_grid(self) -> None:
        """An independent engine (direction grid, 64 x 48 cells) reproduces the stored values to the grid error."""
        frequencies = np.array([3.0, 5.0, 7.0])
        grid = twelve_corner_covariance(
            frequencies,
            LAYOUT,
            MEDIUM,
            _unequal_level(frequencies),
            1.0 / 3.0,
            cavity=CAVITY,
            engine="grid",
            n_polar=64,
            n_azimuth=48,
        )
        coherence = _coherence(grid)
        for (k, l), stored in STORED_ALPHA.items():  # noqa: E741 -- interferometer indices.
            assert np.allclose(coherence[:, k, l], np.array(stored)[[0, 2, 4]], rtol=0.0, atol=3e-3)

    def test_mid_frequency_correlations_are_not_uniform(self) -> None:
        """At 3-7 Hz the unequal corners give pair-dependent alpha, equal to the stored values."""
        frequencies = np.array([3.0, 4.0, 5.0, 6.0, 7.0])
        result = _build(frequencies=frequencies, level=_unequal_level(frequencies))
        coherence = _coherence(result)
        for (k, l), stored in STORED_ALPHA.items():  # noqa: E741 -- interferometer indices.
            assert np.allclose(coherence[:, k, l], stored, rtol=0.0, atol=2e-5)
        spread = np.ptp([coherence[2, 0, 1], coherence[2, 0, 2], coherence[2, 1, 2]])
        assert spread > 0.05
