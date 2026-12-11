"""Benchmarks of the 12-TM covariance engine against the full-space closed form and published numbers.

Every numeric value is UNANCHORED unless it is a published benchmark value: the medium (5000 / 2500 m/s,
2700 kg/m^3), the Aachen-like layout distances and the flat level are illustrative, chosen to exercise the
code, not a representative site. The grids are small and the frequencies few, to keep the CPU load low.

Deep limit. The free surface reflects every upgoing wave, so at depth the half-space field is the incident
plus the reflected field: twice the incident power, and a P/S composition changed by P-SV conversion. Only for
the equipartitioned composition (``p = 1 / (1 + 2 (c_P / c_S)^3)``, the fraction that diffuse scattering
settles at, which reflection leaves unchanged) is that field the isotropic full-space field. The deep-limit
tests therefore compare the half space at the equipartition fraction with *twice* the closed-form covariance,
at ``DEEP_WAVELENGTHS`` P wavelengths of depth, where the oscillating surface-interference terms have
averaged out to below the test tolerance (3 wavelengths leave a few 1e-3).
"""

from __future__ import annotations

import ast
import inspect

import numpy as np
import pytest

from gwmock_newtonian_noise.detector import TwelveMassLayout
from gwmock_newtonian_noise.detector.newtonian import GRAVITATIONAL_CONSTANT
from gwmock_newtonian_noise.families import CavityModel
from gwmock_newtonian_noise.seismic.medium import ElasticHalfSpace
from gwmock_newtonian_noise.twelve import TwelveCornerCovariance, closed_form, closed_form_covariance
from gwmock_newtonian_noise.twelve import covariance as engine_module
from gwmock_newtonian_noise.twelve.covariance import twelve_corner_covariance

MEDIUM = ElasticHalfSpace(p_wave_speed=5000.0, s_wave_speed=2500.0, density=2700.0)
CAVITY = CavityModel(radius=10.0)
P_EQUIPARTITION = 1.0 / (1.0 + 2.0 * (MEDIUM.p_wave_speed / MEDIUM.s_wave_speed) ** 3)
TOLERANCE = 1e-3
DEEP_WAVELENGTHS = 40
CAVITY_LENGTH = 10_000.0
AACHEN = {"d_itm": 64.12, "d_etm": 536.35, "cavity_length": CAVITY_LENGTH, "tube_spacing": 0.0, "inner_arm": "positive"}
FREQUENCIES = np.array([1.0, 5.0, 10.0, 20.0])
#: Direction grid of the full-space engine: 64 azimuth cells resolve ``k d ~ 30`` at 20 Hz and 600 m.
FULL_SPACE_GRID = {"n_polar": 320, "n_azimuth": 64}


def _aachen(depth: float = 300.0) -> TwelveMassLayout:
    return TwelveMassLayout(depth=depth, **AACHEN)


def _benchmark_layout() -> TwelveMassLayout:
    """Two ITMs 65 m apart in a 60 degree V (``d_itm = 65`` m from the vertex along both arms)."""
    return TwelveMassLayout(
        d_itm=65.0, d_etm=536.35, cavity_length=CAVITY_LENGTH, tube_spacing=0.0, inner_arm="positive", depth=300.0
    )


def _normalised_error(first: TwelveCornerCovariance | np.ndarray, second) -> float:
    """Return ``max_mn |C_mn - C'_mn| / sqrt(C_mm C_nn)`` over corners and frequencies (``C`` the first)."""
    a = first.corner_blocks if isinstance(first, TwelveCornerCovariance) else first
    b = second.corner_blocks if isinstance(second, TwelveCornerCovariance) else second
    diagonal = np.einsum("cfii->cfi", a).real
    scale = np.sqrt(diagonal[..., :, None] * diagonal[..., None, :])
    return float(np.max(np.abs(a - b) / scale))


def _coupling_unit(frequency: float) -> float:
    """Return ``((4 pi / 3) G rho / omega^2)^2``: the single-mass PSD of unit shear amplitude with a cavern."""
    return ((4.0 * np.pi / 3.0) * GRAVITATIONAL_CONSTANT * MEDIUM.density / (2.0 * np.pi * frequency) ** 2) ** 2


@pytest.fixture(scope="module")
def closed() -> TwelveCornerCovariance:
    """Closed-form covariance on the Aachen-like layout, p = 1/3, flat unit level, with cavern."""
    return closed_form_covariance(FREQUENCIES, _aachen(), MEDIUM, 1.0, 1.0 / 3.0, cavity=CAVITY)


@pytest.fixture(scope="module")
def full_space_engine() -> TwelveCornerCovariance:
    """Engine in full-space mode (direction grid, ``free_surface=False``), same inputs as ``closed``."""
    return twelve_corner_covariance(
        FREQUENCIES,
        _aachen(),
        MEDIUM,
        1.0,
        1.0 / 3.0,
        cavity=CAVITY,
        engine="grid",
        free_surface=False,
        **FULL_SPACE_GRID,
    )


class TestClosedFormStructure:
    """The closed form returns the engine's result type with the documented conventions."""

    def test_result_type_and_metadata(self, closed: TwelveCornerCovariance) -> None:
        """The result is the engine's class, tagged as the closed form without a surface."""
        assert isinstance(closed, TwelveCornerCovariance)
        assert closed.metadata["engine"] == "closed_form"
        assert closed.metadata["free_surface"] is False
        assert closed.metadata["cavity_radius"] == CAVITY.radius
        assert closed.corner_blocks.shape == (3, FREQUENCIES.size, 4, 4)
        assert set(closed.type_blocks) == {"P", "SV", "SH"}

    def test_shear_block_is_shared_equally(self, closed: TwelveCornerCovariance) -> None:
        """SV and SH hold half of the one full-space shear block each."""
        assert np.array_equal(closed.type_blocks["SV"], closed.type_blocks["SH"])

    def test_blocks_are_real_symmetric_and_positive_semidefinite(self, closed: TwelveCornerCovariance) -> None:
        """The isotropic kernels are real and symmetric and give a PSD matrix."""
        blocks = closed.corner_blocks
        assert np.max(np.abs(blocks.imag)) == 0.0
        assert np.allclose(blocks, np.swapaxes(blocks, -1, -2), rtol=1e-12, atol=0.0)
        scale = np.max(np.abs(blocks), axis=(-1, -2), keepdims=True)
        assert np.min(np.linalg.eigvalsh(blocks / scale)) > -1e-12

    def test_inter_corner_entries_are_zero(self, closed: TwelveCornerCovariance) -> None:
        """Only the four-mass corner blocks are non-zero in the 12x12 matrix."""
        tm = closed.tm_matrix
        assert tm.shape == (FREQUENCIES.size, 12, 12)
        within = np.zeros((12, 12), dtype=bool)
        for indices in closed.corner_indices:
            within[np.ix_(indices, indices)] = True
        assert not np.any(tm[:, ~within])
        assert np.all(np.abs(tm[:, within]) > 0.0)

    def test_recombine_is_exact(self, closed: TwelveCornerCovariance) -> None:
        """A new p and level from the stored unit blocks equal a fresh closed-form evaluation."""
        fresh = closed_form_covariance(FREQUENCIES, _aachen(), MEDIUM, 2.5, 0.1, cavity=CAVITY)
        assert np.allclose(closed.recombine(p=0.1, level=2.5).corner_blocks, fresh.corner_blocks, rtol=1e-12, atol=0)

    def test_depth_does_not_enter(self, closed: TwelveCornerCovariance) -> None:
        """A full space has no surface, so the layout depth is irrelevant."""
        deep = closed_form_covariance(FREQUENCIES, _aachen(5_000.0), MEDIUM, 1.0, 1.0 / 3.0, cavity=CAVITY)
        assert np.array_equal(deep.corner_blocks, closed.corner_blocks)

    def test_no_cavern_removes_the_shear_coupling(self) -> None:
        """Without a cavern a shear wave sources no full-space gravity: the shear unit block vanishes."""
        bare = closed_form_covariance(FREQUENCIES, _aachen(), MEDIUM, 1.0, 0.5)
        assert not np.any(bare.type_blocks["SV"])
        assert not np.any(bare.type_blocks["SH"])
        with_cavern = closed_form_covariance(FREQUENCIES, _aachen(), MEDIUM, 1.0, 0.5, cavity=CAVITY)
        # P coupling 4 pi G rho versus (8 pi / 3) G rho.
        ratio = bare.type_blocks["P"] / with_cavern.type_blocks["P"]
        assert np.allclose(ratio, 2.25, rtol=1e-12)

    def test_level_and_p_per_corner(self) -> None:
        """A per-corner level scales the corner blocks."""
        level = np.array([1.0, 2.0, 3.0])[:, None] * np.ones((3, FREQUENCIES.size))
        result = closed_form_covariance(FREQUENCIES, _aachen(), MEDIUM, level, 0.2, cavity=CAVITY)
        base = closed_form_covariance(FREQUENCIES, _aachen(), MEDIUM, 1.0, 0.2, cavity=CAVITY)
        assert np.allclose(result.corner_blocks, level[:, :, None, None] * base.corner_blocks, rtol=1e-12, atol=0)

    @pytest.mark.parametrize("frequencies", [[], [0.0], [-1.0], [np.nan], [[1.0, 2.0]]])
    def test_rejects_invalid_frequencies(self, frequencies) -> None:
        """Empty, non-positive, non-finite or multi-dimensional frequency grids are rejected."""
        with pytest.raises(ValueError, match="frequencies"):
            closed_form_covariance(frequencies, _aachen(), MEDIUM, 1.0, 0.3)

    @pytest.mark.parametrize(("level", "p"), [(-1.0, 0.3), (1.0, 1.5), (np.nan, 0.3)])
    def test_rejects_invalid_level_or_p(self, level: float, p: float) -> None:
        """A negative or non-finite level and a P fraction above one are rejected."""
        with pytest.raises(ValueError, match=r"level|p must"):
            closed_form_covariance(FREQUENCIES, _aachen(), MEDIUM, level, p)


class TestEngineFullSpace:
    """The engine's full-space mode (direction grid) against the closed form."""

    def test_matches_closed_form(
        self, closed: TwelveCornerCovariance, full_space_engine: TwelveCornerCovariance
    ) -> None:
        """The full-space direction grid equals the closed form to 1e-3 over 1-20 Hz."""
        assert _normalised_error(closed, full_space_engine) <= TOLERANCE

    def test_unit_blocks_match(self, closed: TwelveCornerCovariance, full_space_engine: TwelveCornerCovariance) -> None:
        """P block, and SV + SH summed (the closed form shares the shear block equally)."""
        assert _normalised_error(closed.type_blocks["P"], full_space_engine.type_blocks["P"]) <= TOLERANCE
        shear_engine = full_space_engine.type_blocks["SV"] + full_space_engine.type_blocks["SH"]
        shear_closed = closed.type_blocks["SV"] + closed.type_blocks["SH"]
        assert _normalised_error(shear_closed, shear_engine) <= TOLERANCE

    def test_metadata_records_the_switch(self, full_space_engine: TwelveCornerCovariance) -> None:
        """The result records that no free surface was used."""
        assert full_space_engine.metadata["free_surface"] is False
        assert full_space_engine.metadata["engine"] == "grid"

    def test_depth_does_not_enter_the_full_space(self) -> None:
        """Moving every mass 2 km deeper leaves the full-space grid result unchanged (small grid)."""
        blocks = [
            twelve_corner_covariance(
                FREQUENCIES[:2],
                _aachen(depth),
                MEDIUM,
                1.0,
                1.0 / 3.0,
                cavity=CAVITY,
                engine="grid",
                free_surface=False,
                n_polar=24,
                n_azimuth=24,
            ).corner_blocks
            for depth in (300.0, 2_300.0)
        ]
        assert np.allclose(blocks[0], blocks[1], rtol=1e-9, atol=0.0)

    def test_default_is_the_half_space(self) -> None:
        """Omitting the switch keeps the half-space behaviour."""
        result = twelve_corner_covariance([5.0], _aachen(), MEDIUM, 1.0, 0.3, cavity=CAVITY)
        assert result.metadata["free_surface"] is True

    def test_free_surface_changes_the_result(self, closed: TwelveCornerCovariance) -> None:
        """At 300 m the surface matters: the half space is far from the full-space closed form."""
        half = twelve_corner_covariance(FREQUENCIES, _aachen(), MEDIUM, 1.0, 1.0 / 3.0, cavity=CAVITY)
        assert _normalised_error(closed, half) > 0.05

    def test_quadrature_needs_a_free_surface(self) -> None:
        """The quadrature is a half-space derivation; the full space needs the direction grid."""
        with pytest.raises(ValueError, match="engine='grid'"):
            twelve_corner_covariance([5.0], _aachen(), MEDIUM, 1.0, 0.3, free_surface=False)

    def test_rayleigh_needs_a_free_surface(self) -> None:
        """A Rayleigh surface wave cannot be combined with an infinite medium."""
        from gwmock_newtonian_noise.families import RayleighFamily
        from gwmock_newtonian_noise.seismic.field import RayleighWaveFieldConfig
        from gwmock_newtonian_noise.seismic.spectrum import uniform_directional_density

        config = RayleighWaveFieldConfig(
            medium=MEDIUM,
            surface_displacement_psd=lambda f: np.ones(np.shape(f)),
            directional_density=uniform_directional_density,
            n_azimuth=12,
        )
        with pytest.raises(ValueError, match="free_surface=True"):
            twelve_corner_covariance(
                [5.0],
                _aachen(),
                MEDIUM,
                1.0,
                0.3,
                engine="grid",
                free_surface=False,
                rayleigh=RayleighFamily(field=config, n_depth=20),
            )


class TestDeepLimit:
    """The half space far from the surface against twice the closed form at the equipartition composition."""

    @pytest.mark.parametrize("frequency", [1.0, 5.0, 20.0])
    def test_matches_closed_form(self, frequency: float) -> None:
        """The half space at depth equals twice the closed form at the equipartition composition."""
        depth = DEEP_WAVELENGTHS * MEDIUM.p_wave_speed / frequency
        engine = twelve_corner_covariance([frequency], _aachen(depth), MEDIUM, 1.0, P_EQUIPARTITION, cavity=CAVITY)
        benchmark = closed_form_covariance([frequency], _aachen(), MEDIUM, 2.0, P_EQUIPARTITION, cavity=CAVITY)
        assert _normalised_error(engine, benchmark) <= TOLERANCE

    def test_converges_with_depth(self) -> None:
        """The deviation shrinks as the masses move away from the surface."""
        errors = []
        for wavelengths in (3, 10, DEEP_WAVELENGTHS):
            depth = wavelengths * MEDIUM.p_wave_speed / 5.0
            engine = twelve_corner_covariance([5.0], _aachen(depth), MEDIUM, 1.0, P_EQUIPARTITION, cavity=CAVITY)
            benchmark = closed_form_covariance([5.0], _aachen(), MEDIUM, 2.0, P_EQUIPARTITION, cavity=CAVITY)
            errors.append(_normalised_error(engine, benchmark))
        assert errors[0] > errors[1] > errors[2]
        assert errors[0] > 10 * errors[2]

    def test_other_compositions_do_not_reach_the_full_space(self) -> None:
        """P-SV conversion changes the composition: at p = 1/3 no depth reaches the isotropic full space."""
        depth = DEEP_WAVELENGTHS * MEDIUM.p_wave_speed / 5.0
        engine = twelve_corner_covariance([5.0], _aachen(depth), MEDIUM, 1.0, 1.0 / 3.0, cavity=CAVITY)
        benchmark = closed_form_covariance([5.0], _aachen(), MEDIUM, 2.0, 1.0 / 3.0, cavity=CAVITY)
        assert _normalised_error(engine, benchmark) > 0.05


class TestPublishedPairBenchmark:
    """The published ITM1-ITM2 benchmark: 65 m apart in a 60 degree V, 5000 / 2500 m/s, p = 1/3, 5 Hz."""

    FREQUENCY = 5.0

    @pytest.fixture
    def pair(self) -> TwelveCornerCovariance:
        """Closed-form covariance of the benchmark layout, p = 1/3, unit level, with cavern."""
        return closed_form_covariance([self.FREQUENCY], _benchmark_layout(), MEDIUM, 1.0, 1.0 / 3.0, cavity=CAVITY)

    def test_geometry_is_the_benchmark_geometry(self) -> None:
        """The ITMs are 65 m apart and their beams enclose 60 degrees."""
        layout = _benchmark_layout()
        positions, beams = layout.positions, layout.beam_vectors
        assert np.linalg.norm(positions[0] - positions[1]) == pytest.approx(65.0, abs=1e-9)
        assert np.degrees(np.arccos(beams[0] @ beams[1])) == pytest.approx(60.0, abs=1e-9)

    def test_acceleration_coherence(self, pair: TwelveCornerCovariance) -> None:
        """The ITM1-ITM2 acceleration coherence is +0.473."""
        block = pair.corner_blocks[0, 0].real
        assert block[0, 1] / np.sqrt(block[0, 0] * block[1, 1]) == pytest.approx(0.473, abs=5e-4)

    def test_strain_element(self, pair: TwelveCornerCovariance) -> None:
        """ITM1-ITM2 element of the strain covariance, in units of the shear single-mass PSD: -0.948 +- 0.003."""
        element = pair.pair_contributions(0, 0)[0, 0, 1].real * CAVITY_LENGTH**2
        assert element / _coupling_unit(self.FREQUENCY) == pytest.approx(-0.948, abs=0.003)

    def test_single_mass_factor(self, pair: TwelveCornerCovariance) -> None:
        """Single-mass PSD in units of the shear one: ``3 p + 1`` (2 at p = 1/3)."""
        factor = pair.corner_blocks[0, 0, 0, 0].real / _coupling_unit(self.FREQUENCY)
        assert factor == pytest.approx(2.0, rel=TOLERANCE)

    @pytest.mark.parametrize("p", [0.0, 0.1, 0.5, 1.0])
    def test_single_mass_factor_scales_as_three_p_plus_one(self, p: float) -> None:
        """Every mass of every corner has the single-mass factor 3 p + 1."""
        layout = _aachen()
        result = closed_form_covariance([self.FREQUENCY], layout, MEDIUM, 1.0, p, cavity=CAVITY)
        for corner in range(3):
            for mass in range(4):
                factor = result.corner_blocks[corner, 0, mass, mass].real / _coupling_unit(self.FREQUENCY)
                assert factor == pytest.approx(3.0 * p + 1.0, rel=TOLERANCE)

    def test_engine_full_space_reproduces_the_single_mass_factor(self) -> None:
        """The same factor from the engine's direction grid (independent of the closed form)."""
        engine = twelve_corner_covariance(
            [self.FREQUENCY],
            _aachen(),
            MEDIUM,
            1.0,
            1.0 / 3.0,
            cavity=CAVITY,
            engine="grid",
            free_surface=False,
            n_polar=48,
            n_azimuth=48,
        )
        factor = engine.corner_blocks[0, 0, 0, 0].real / _coupling_unit(self.FREQUENCY)
        assert factor == pytest.approx(2.0, rel=TOLERANCE)


class TestIndependence:
    """The closed form shares no code path with the engine except the result class."""

    def test_only_the_result_class_is_imported_from_the_engine(self) -> None:
        """Only the result class comes from the engine module; no family or quadrature code."""
        tree = ast.parse(inspect.getsource(closed_form))
        imported = [
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module == engine_module.__name__
            for alias in node.names
        ]
        assert set(imported) == {"TwelveCornerCovariance"}
        modules = {
            node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module is not None
        }
        for forbidden in ("families.body", "families.gravity", "twelve.quadrature"):
            assert not any(module.endswith(forbidden) for module in modules)
