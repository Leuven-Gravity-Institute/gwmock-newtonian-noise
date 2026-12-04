"""Tests for the 1-D incidence-angle quadrature engine of the 12-TM covariance.

Every numeric value is UNANCHORED: an illustrative crustal medium (``c_S = 2500 m/s``), the chiral-layout
distances used by the layout tests and a 10 m cavern, chosen to exercise the code, not a representative site.

Reference ladder used below:

1. the vectorised reflection/gravity kernel is checked against the existing family functions
   (``free_surface_components``, ``half_space_acceleration``, ``CavityModel``) per mode;
2. the closed-form azimuth integral is checked against a brute-force azimuth sum of those same functions
   at the same incidence nodes (exponentially accurate, so agreement is to rounding, for every wave type
   including post-critical SV, up to ``k d = 20``);
3. the whole engine is checked against the direction-grid engine, ``engine="grid"`` (algebraically convergent, so the
   comparison states the grid used) and against itself at twice the nodes.
"""

from __future__ import annotations

import numpy as np
import pytest

from gwmock_newtonian_noise.detector import TwelveMassLayout
from gwmock_newtonian_noise.families import CavityModel, uniform_sphere_density
from gwmock_newtonian_noise.families.body import free_surface_components
from gwmock_newtonian_noise.families.gravity import component_displacement, half_space_acceleration
from gwmock_newtonian_noise.seismic.medium import ElasticHalfSpace
from gwmock_newtonian_noise.twelve import quadrature as quad
from gwmock_newtonian_noise.twelve import twelve_corner_covariance

MEDIUM = ElasticHalfSpace(p_wave_speed=4500.0, s_wave_speed=2500.0, density=2700.0)
RATIO = MEDIUM.p_wave_speed / MEDIUM.s_wave_speed
CAVITY = CavityModel(radius=10.0)
DEPTH = 300.0
TYPES = ("P", "SV", "SH")


def _layout(depth: float = DEPTH, tube_spacing: float = 0.0) -> TwelveMassLayout:
    return TwelveMassLayout(
        d_itm=64.148,
        d_etm=536.353,
        cavity_length=10_000.0,
        tube_spacing=tube_spacing,
        inner_arm="positive",
        depth=depth,
    )


LAYOUT = _layout()
EXTENT = float(max(LAYOUT.pair_distances(c).max() for c in range(3)))


def _frequency(k_d: float) -> float:
    """Return the frequency at which ``k_S d = k_d`` for the largest within-corner distance."""
    return k_d * MEDIUM.s_wave_speed / (2.0 * np.pi * EXTENT)


def _site(cavity: CavityModel | None = CAVITY) -> quad._Site:
    return quad._Site(DEPTH, MEDIUM, cavity)


def _azimuth_sum(wave_type: str, frequency: float, n_nodes: int, cavity: CavityModel | None, n_phi: int = 64):
    """Return ``(C, 4, 4)`` unit block from a brute-force azimuth sum of the family functions."""
    gamma, weights = quad._gamma_nodes(wave_type, RATIO, n_nodes)
    omega = 2.0 * np.pi * frequency
    positions, beams = LAYOUT.positions, LAYOUT.beam_vectors
    corners = LAYOUT.corner_blocks()
    total = np.zeros((len(corners), 4, 4), dtype=complex)
    for g, w in zip(gamma, weights, strict=True):
        for phi in 2.0 * np.pi * (np.arange(n_phi) + 0.5) / n_phi:
            direction = np.array([np.sin(g) * np.cos(phi), np.sin(g) * np.sin(phi), -np.cos(g)])
            components = free_surface_components(MEDIUM, wave_type, direction, frequency)
            acceleration = half_space_acceleration(components, positions, MEDIUM.density)
            if cavity is not None:
                displacement = component_displacement(components, positions)
                acceleration = (
                    acceleration + cavity.acceleration(displacement[None], np.full(12, MEDIUM.density), positions)[0]
                )
            v = -np.einsum("pc,pc->p", acceleration, beams) / omega**2
            for c, idx in enumerate(corners):
                total[c] += w / n_phi * np.outer(v[list(idx)].conj(), v[list(idx)])
    return total


class TestKernelAgainstFamilies:
    """The vectorised reflection and gravity kernel equals the family functions mode by mode."""

    @pytest.mark.parametrize("wave_type", TYPES)
    def test_components_and_reference_vector_match_the_family(self, wave_type: str) -> None:
        """Amplitudes, vertical wavenumbers, polarisations and (A_x, A_y, A_z) match, incl. post-critical SV."""
        frequency = 0.7
        data = quad._angle_data(wave_type, RATIO, 8)
        gamma, _ = quad._gamma_nodes(wave_type, RATIO, 8)
        vector = quad._reference_vector(data, frequency, _site(None))
        scale = 2.0 * np.pi * frequency / MEDIUM.s_wave_speed
        for i in range(gamma.size):  # SV nodes straddle the critical angle: both ranges are exercised.
            direction = np.array([np.sin(gamma[i]), 0.0, -np.cos(gamma[i])])
            components = free_surface_components(MEDIUM, wave_type, direction, frequency)
            for c, component in enumerate(components):
                assert data.amplitude[c, i] == pytest.approx(component.amplitude, abs=1e-12)
                assert scale * data.kappa_z[c, i] == pytest.approx(component.wavevector[2], rel=1e-12)
                np.testing.assert_allclose(data.polarization[c, i], component.polarization, atol=1e-12)
            acceleration = half_space_acceleration(components, np.array([[0.0, 0.0, DEPTH]]), MEDIUM.density)[0]
            np.testing.assert_allclose(vector[:, i], acceleration, rtol=1e-11, atol=1e-18)

    def test_sv_nodes_cover_both_sides_of_the_critical_angle(self) -> None:
        """The SV rule is split at arcsin(c_S / c_P) and its weights integrate sin(gamma) to one."""
        critical = np.arcsin(1.0 / RATIO)
        gamma, weights = quad._gamma_nodes("SV", RATIO, 16)
        assert gamma.size == 32
        assert np.count_nonzero(gamma < critical) == 16
        assert np.count_nonzero(gamma > critical) == 16
        for wave_type in TYPES:
            assert quad._gamma_nodes(wave_type, RATIO, 24)[1].sum() == pytest.approx(1.0, abs=1e-13)
        assert weights.sum() == pytest.approx(1.0, abs=1e-13)

    def test_sh_has_no_gravity_without_a_cavern(self) -> None:
        """SH sources no gravity: its unit block vanishes without a cavern and does not with one."""
        bare, _ = quad.quadrature_unit_blocks(np.array([0.5]), LAYOUT, MEDIUM, None)
        assert np.all(bare["SH"] == 0.0)
        assert np.any(quad.quadrature_unit_blocks(np.array([0.5]), LAYOUT, MEDIUM, CAVITY)[0]["SH"] != 0.0)


class TestAzimuthClosedForm:
    """The Bessel (J0, J1, J2) azimuth integral equals a brute-force azimuth sum of the family functions."""

    @pytest.mark.parametrize("k_d", [0.5, 6.0, 20.0])
    @pytest.mark.parametrize(
        ("wave_type", "with_cavity"), [("P", True), ("P", False), ("SV", True), ("SV", False), ("SH", True)]
    )  # SH without a cavern is identically zero (tested separately).
    def test_block_matches_brute_force_azimuth_sum(self, k_d: float, wave_type: str, with_cavity: bool) -> None:
        """Same nodes, 64 azimuth cells of the family functions: agreement to 1e-10 of the largest diagonal."""
        cavity = CAVITY if with_cavity else None
        n_nodes, frequency = 6, _frequency(k_d)
        site = _site(cavity)
        geometry = quad._pair_geometry(LAYOUT.positions, LAYOUT.beam_vectors, LAYOUT.corner_blocks())
        analytic = quad._unit_block(quad._angle_data(wave_type, RATIO, n_nodes), geometry, frequency, site)
        brute = _azimuth_sum(wave_type, frequency, n_nodes, cavity)
        np.testing.assert_allclose(analytic, brute, rtol=0.0, atol=1e-10 * np.abs(brute).max())

    @pytest.mark.parametrize("tube_spacing", [0.0, 40.0])
    def test_bessel_functions_are_shared_between_equal_distances(self, tube_spacing: float) -> None:
        """Corners are rotated copies: at most 7 distinct distances (0 and 6 pairs), and the index restores them."""
        layout = _layout(tube_spacing=tube_spacing)
        geometry = quad._pair_geometry(layout.positions, layout.beam_vectors, layout.corner_blocks())
        assert geometry.distances.size <= 7
        for c, idx in enumerate(layout.corner_blocks()):
            xy = layout.positions[list(idx), :2]
            actual = np.linalg.norm(xy[None, :, :] - xy[:, None, :], axis=-1)
            np.testing.assert_allclose(geometry.distances[geometry.distance_index[c]], actual, atol=1e-8)

    def test_vertical_beam_component_enters_through_j1(self) -> None:
        """A tilted beam (non-zero vertical part) needs the J1 terms: the coefficient tensor has them."""
        positions = LAYOUT.positions
        beams = LAYOUT.beam_vectors.copy()
        beams[:, 2] = 0.3
        beams /= np.linalg.norm(beams, axis=1, keepdims=True)
        tilted = quad._pair_geometry(positions, beams, LAYOUT.corner_blocks())
        flat = quad._pair_geometry(positions, LAYOUT.beam_vectors, LAYOUT.corner_blocks())
        odd = np.abs(tilted.coefficients[:, [1, 3]]).max()  # harmonics p = -1, +1
        assert odd > 1e-3
        assert np.abs(flat.coefficients[:, [1, 3]]).max() < 1e-12
        # ... and the integral with the J1 terms equals the brute-force sum for a tilted layout.
        frequency, n_nodes = _frequency(4.0), 6
        data = quad._angle_data("P", RATIO, n_nodes)
        analytic = quad._unit_block(data, tilted, frequency, _site())
        gamma, weights = quad._gamma_nodes("P", RATIO, n_nodes)
        omega = 2.0 * np.pi * frequency
        brute = np.zeros_like(analytic)
        for g, w in zip(gamma, weights, strict=True):
            for phi in 2.0 * np.pi * (np.arange(64) + 0.5) / 64:
                direction = np.array([np.sin(g) * np.cos(phi), np.sin(g) * np.sin(phi), -np.cos(g)])
                components = free_surface_components(MEDIUM, "P", direction, frequency)
                acceleration = half_space_acceleration(components, positions, MEDIUM.density)
                acceleration = (
                    acceleration
                    + CAVITY.acceleration(
                        component_displacement(components, positions)[None], np.full(12, MEDIUM.density), positions
                    )[0]
                )
                v = -np.einsum("pc,pc->p", acceleration, beams) / omega**2
                for c, idx in enumerate(LAYOUT.corner_blocks()):
                    brute[c] += w / 64 * np.outer(v[list(idx)].conj(), v[list(idx)])
        np.testing.assert_allclose(analytic, brute, rtol=0.0, atol=1e-10 * np.abs(brute).max())


@pytest.fixture(scope="module")
def grid_comparison() -> dict:
    """Quadrature and two grids (coarse 24 and fine 96 polar cells) at k d = 1, 8, 20.

    The azimuth cells grow with k d (12, 24, 48): the Bessel series of the azimuth integral needs about k d + 10.
    """
    out = {}
    for k_d, n_azimuth in ((1.0, 12), (8.0, 24), (20.0, 48)):
        f = [_frequency(k_d)]
        quadrature = twelve_corner_covariance(f, LAYOUT, MEDIUM, 1.0, 0.3, cavity=CAVITY)
        grids = [
            twelve_corner_covariance(
                f, LAYOUT, MEDIUM, 1.0, 0.3, cavity=CAVITY, engine="grid", n_polar=n_polar, n_azimuth=n_azimuth
            )
            for n_polar in (24, 96)
        ]
        out[k_d] = (quadrature, grids)
    return out


@pytest.mark.slow
class TestAgainstTheDirectionGrid:
    """The quadrature agrees with the direction-grid engine, which converges to it as the grid is refined."""

    @staticmethod
    def _error(grid, quadrature, key: str) -> float:
        """Return ``max_mn |C_mn - C'_mn| / sqrt(C_mm C_nn)`` over corners for one unit block."""
        diagonal = np.sqrt(np.real(np.einsum("cfjj->cfj", quadrature.type_blocks[key])))
        scale = diagonal[..., :, None] * diagonal[..., None, :]
        return float(np.max(np.abs(grid.type_blocks[key] - quadrature.type_blocks[key]) / scale))

    @pytest.mark.parametrize("k_d", [1.0, 8.0, 20.0])
    @pytest.mark.parametrize("key", ["P", "SH"])
    def test_smooth_types_agree_with_the_refined_grid(self, grid_comparison, k_d: float, key: str) -> None:
        """P and SH (analytic in the incidence angle): the 96-cell polar grid is within 1e-3, as the criterion asks."""
        quadrature, (_, fine) = grid_comparison[k_d]
        assert self._error(fine, quadrature, key) <= 1e-3

    @pytest.mark.parametrize("k_d", [1.0, 8.0, 20.0])
    def test_sv_grid_converges_toward_the_quadrature(self, grid_comparison, k_d: float) -> None:
        """SV has a square-root branch point at the critical angle, so a midpoint grid converges only slowly.

        The criterion of 1e-3 is not reachable with an affordable plain grid for SV; instead the grid error must
        shrink with refinement and be small in absolute terms (the exact check is the azimuth test above).
        """
        quadrature, (coarse, fine) = grid_comparison[k_d]
        assert self._error(fine, quadrature, "SV") < self._error(coarse, quadrature, "SV")
        assert self._error(fine, quadrature, "SV") < 0.1

    @pytest.mark.parametrize("k_d", [1.0, 8.0, 20.0])
    def test_cavern_dominated_sv_is_close(self, grid_comparison, k_d: float) -> None:
        """The full p = 0.3 corner block agrees with the fine grid to a few percent (SV-limited)."""
        quadrature, (_, fine) = grid_comparison[k_d]
        scale = np.abs(quadrature.corner_blocks).max()
        assert np.abs(fine.corner_blocks - quadrature.corner_blocks).max() / scale < 0.05


class TestConvergenceControl:
    """Automatic node count, reporting, caching and self-convergence."""

    def test_self_convergence_at_k_d_30(self) -> None:
        """Default versus twice the nodes at k d = 30 (c_S = 2500 m/s): below 1e-4 (here ~1e-12)."""
        frequency = [_frequency(30.0)]
        default = twelve_corner_covariance(frequency, LAYOUT, MEDIUM, 1.0, 0.3, cavity=CAVITY)
        doubled = twelve_corner_covariance(
            frequency, LAYOUT, MEDIUM, 1.0, 0.3, cavity=CAVITY, n_theta=2 * default.metadata["n_theta_max"]
        )
        for key in TYPES:
            assert quad._relative_change(default.type_blocks[key][:, 0], doubled.type_blocks[key][:, 0]) <= 1e-4
        assert default.metadata["n_theta_max"] >= 24

    def test_node_count_grows_with_the_phase_and_is_reported(self) -> None:
        """K = max(k d, 2 k z) drives the count: non-decreasing in frequency, per type and per frequency."""
        frequencies = np.array([0.02, 0.5, 4.0, 15.0, 40.0])
        result = twelve_corner_covariance(frequencies, LAYOUT, MEDIUM, 1.0, 0.3, cavity=CAVITY)
        counts = np.array(result.metadata["n_theta"])
        assert np.all(np.diff(counts) >= 0)
        assert counts[0] <= 16  # the finer of the two evaluated rungs is reported.
        assert counts[-1] > counts[0]
        assert result.metadata["n_theta_max"] == counts.max()
        for key, per_type in result.metadata["n_theta_by_type"].items():
            assert key in TYPES
            assert all(a <= b for a, b in zip(per_type, result.metadata["n_theta"], strict=True))

    def test_deep_masses_drive_the_node_count(self) -> None:
        """A large depth raises the count through 2 k z even at small k d."""
        shallow = twelve_corner_covariance([2.0], _layout(depth=50.0), MEDIUM, 1.0, 0.3, cavity=CAVITY)
        deep = twelve_corner_covariance([2.0], _layout(depth=3000.0), MEDIUM, 1.0, 0.3, cavity=CAVITY)
        assert deep.metadata["n_theta_max"] > shallow.metadata["n_theta_max"]

    def test_tolerance_is_reported_and_tighter_never_loosens(self) -> None:
        """The tolerance is recorded; a tighter one never uses fewer nodes."""
        frequencies = np.array([3.0, 12.0])
        loose = twelve_corner_covariance(frequencies, LAYOUT, MEDIUM, 1.0, 0.3, cavity=CAVITY, tolerance=1e-3)
        tight = twelve_corner_covariance(frequencies, LAYOUT, MEDIUM, 1.0, 0.3, cavity=CAVITY, tolerance=1e-10)
        assert loose.metadata["tolerance"] == 1e-3
        assert tight.metadata["tolerance"] == 1e-10
        assert all(t >= lo for t, lo in zip(tight.metadata["n_theta"], loose.metadata["n_theta"], strict=True))

    def test_fixed_node_count(self) -> None:
        """A fixed n_theta is used as given, with no tolerance recorded."""
        result = twelve_corner_covariance([0.4, 4.0], LAYOUT, MEDIUM, 1.0, 0.3, cavity=CAVITY, n_theta=20)
        assert result.metadata["n_theta"] == (20, 20)
        assert result.metadata["tolerance"] is None

    def test_angle_data_is_cached_across_frequency_grids_and_p(self) -> None:
        """A new frequency grid reuses the cached angle data; a new p/level needs no evaluation at all."""
        quad._angle_data.cache_clear()
        first = twelve_corner_covariance(np.geomspace(0.05, 10.0, 12), LAYOUT, MEDIUM, 1.0, 0.3, cavity=CAVITY)
        after_first = quad._angle_data.cache_info()
        twelve_corner_covariance(np.geomspace(0.07, 9.0, 15), LAYOUT, MEDIUM, 1.0, 0.7, cavity=CAVITY)
        after_second = quad._angle_data.cache_info()
        assert after_second.hits > after_first.hits
        assert after_second.misses == after_first.misses  # same node ladder: nothing recomputed.
        first.recombine(p=0.9, level=2.0)
        assert quad._angle_data.cache_info() == after_second  # recombine never touches the quadrature.

    def test_cached_arrays_are_read_only(self) -> None:
        """The cached angle data cannot be modified by a caller."""
        data = quad._angle_data("SV", RATIO, 8)
        for array in (data.weights, data.kappa_h, data.kappa_z, data.amplitude, data.polarization):
            with pytest.raises(ValueError, match="read-only"):
                array[...] = 0.0

    def test_non_convergence_raises(self) -> None:
        """If max_nodes is below what the tolerance needs, the control raises instead of returning a bad result."""
        with pytest.raises(RuntimeError, match="needs more than max_nodes=8"):
            quad.quadrature_unit_blocks(np.array([_frequency(30.0)]), LAYOUT, MEDIUM, CAVITY, max_nodes=8)

    def test_oversized_first_rung_is_rejected_without_evaluation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An initial node count above max_nodes raises before any rule is evaluated; one that fits still refines."""
        calls: list[int] = []
        original = quad._unit_block

        def counting(data, geometry, frequency, site):
            calls.append(data.weights.size)
            return original(data, geometry, frequency, site)

        monkeypatch.setattr(quad, "_unit_block", counting)
        with pytest.raises(RuntimeError, match="needs more than max_nodes=16"):
            quad.quadrature_unit_blocks(np.array([_frequency(30.0)]), LAYOUT, MEDIUM, CAVITY, max_nodes=16)
        assert calls == []
        quad.quadrature_unit_blocks(np.array([0.05]), LAYOUT, MEDIUM, CAVITY, max_nodes=16)
        assert calls  # a first rung that fits is evaluated and refined as before.

    def test_no_finer_rung_within_max_nodes_raises(self) -> None:
        """A first rung that fits but cannot be checked against a finer one within max_nodes also raises."""
        with pytest.raises(RuntimeError, match=r"needs more than max_nodes=32.*reached 32"):
            quad.quadrature_unit_blocks(np.array([_frequency(30.0)]), LAYOUT, MEDIUM, CAVITY, max_nodes=32)

    def test_relative_change_helper(self) -> None:
        """The normalised change is elementwise relative to the diagonal; a change where the diagonal is 0 is inf."""
        block = np.zeros((1, 2, 2), dtype=complex)
        block[0] = [[1.0, 0.5], [0.5, 4.0]]
        other = block.copy()
        other[0, 0, 1] += 0.02
        assert quad._relative_change(other, block) == pytest.approx(0.02 / 2.0)
        assert quad._relative_change(block, block) == 0.0
        zero = np.zeros_like(block)
        assert quad._relative_change(zero, zero) == 0.0
        broken = zero.copy()
        broken[0, 0, 1] = 1.0
        assert quad._relative_change(zero, broken) == float("inf")


class TestValidation:
    """Engine-specific inputs are rejected with clear errors."""

    def test_unequal_depths_are_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Masses at different depths cannot use the analytic azimuth step."""
        layout = _layout()
        shifted = layout.positions.copy()
        shifted[3, 2] += 5.0
        monkeypatch.setattr(type(layout), "positions", property(lambda self: shifted))
        with pytest.raises(ValueError, match="one depth"):
            twelve_corner_covariance([0.4], layout, MEDIUM, 1.0, 0.3, cavity=CAVITY)
        # The grid engine has no such restriction.
        twelve_corner_covariance([0.4], layout, MEDIUM, 1.0, 0.3, cavity=CAVITY, engine="grid", n_polar=4, n_azimuth=4)

    def test_anisotropic_density_needs_the_grid(self) -> None:
        """A non-isotropic directional density is refused by the quadrature (documented), accepted by the grid."""

        def tilted(directions: np.ndarray) -> np.ndarray:
            return 1.0 + 0.5 * directions[:, 0]

        with pytest.raises(ValueError, match="isotropic"):
            twelve_corner_covariance([0.4], LAYOUT, MEDIUM, 1.0, 0.3, directional_density=tilted)
        explicit = twelve_corner_covariance([0.4], LAYOUT, MEDIUM, 1.0, 0.3, directional_density=uniform_sphere_density)
        assert explicit.metadata["engine"] == "quadrature"
        grid = twelve_corner_covariance(
            [0.4], LAYOUT, MEDIUM, 1.0, 0.3, engine="grid", n_polar=4, n_azimuth=4, directional_density=tilted
        )
        assert grid.metadata["engine"] == "grid"

    def test_engine_options_are_not_mixed(self) -> None:
        """Grid options with the quadrature, quadrature options with the grid, and unknown engines are refused."""
        with pytest.raises(ValueError, match="belong to engine='grid'"):
            twelve_corner_covariance([0.4], LAYOUT, MEDIUM, 1.0, 0.3, n_polar=6)
        with pytest.raises(ValueError, match="belong to engine='grid'"):
            twelve_corner_covariance([0.4], LAYOUT, MEDIUM, 1.0, 0.3, n_azimuth=12)
        with pytest.raises(ValueError, match="belong to engine='quadrature'"):
            twelve_corner_covariance([0.4], LAYOUT, MEDIUM, 1.0, 0.3, engine="grid", tolerance=1e-3)
        with pytest.raises(ValueError, match="belong to engine='quadrature'"):
            twelve_corner_covariance([0.4], LAYOUT, MEDIUM, 1.0, 0.3, engine="grid", n_theta=16)
        with pytest.raises(ValueError, match="engine must be one of"):
            twelve_corner_covariance([0.4], LAYOUT, MEDIUM, 1.0, 0.3, engine="monte-carlo")  # type: ignore[arg-type]

    @pytest.mark.parametrize("tolerance", [0.0, -1e-3, np.nan, np.inf])
    def test_bad_tolerance(self, tolerance: float) -> None:
        """A non-positive or non-finite tolerance is rejected."""
        with pytest.raises(ValueError, match="tolerance must be positive"):
            twelve_corner_covariance([0.4], LAYOUT, MEDIUM, 1.0, 0.3, tolerance=tolerance)

    def test_bad_node_count(self) -> None:
        """A non-positive fixed node count is rejected."""
        with pytest.raises(ValueError, match="n_theta must be a positive integer"):
            twelve_corner_covariance([0.4], LAYOUT, MEDIUM, 1.0, 0.3, n_theta=0)

    def test_grid_defaults_are_unchanged(self) -> None:
        """engine='grid' without options is the default direction grid (8 x 12)."""
        result = twelve_corner_covariance([0.4], LAYOUT, MEDIUM, 1.0, 0.3, engine="grid")
        assert result.metadata["grid"] == {"n_polar": 8, "n_azimuth": 12, "size": 96, "n_modes": 288}


class TestPhysicsOfTheQuadratureEngine:
    """Engine-level invariants that complement the parametrised suite in test_covariance.py."""

    def test_rayleigh_block_is_identical_on_both_engines(self) -> None:
        """The Rayleigh unit block needs no quadrature: both engines use the same code and give identical blocks."""
        from gwmock_newtonian_noise.families import RayleighFamily
        from gwmock_newtonian_noise.seismic.field import RayleighWaveFieldConfig
        from gwmock_newtonian_noise.seismic.spectrum import uniform_directional_density

        config = RayleighWaveFieldConfig(
            medium=MEDIUM,
            surface_displacement_psd=lambda f: np.full(np.shape(f), 1.0),
            directional_density=uniform_directional_density,
            n_azimuth=12,
        )
        ray = RayleighFamily(field=config, n_depth=40)
        a = twelve_corner_covariance([0.4, 2.0], LAYOUT, MEDIUM, 1.0, 0.3, cavity=CAVITY, rayleigh=ray)
        b = twelve_corner_covariance(
            [0.4, 2.0], LAYOUT, MEDIUM, 1.0, 0.3, cavity=CAVITY, rayleigh=ray, engine="grid", n_polar=4, n_azimuth=4
        )
        np.testing.assert_array_equal(a.type_blocks["R"], b.type_blocks["R"])
        np.testing.assert_array_equal(a.rayleigh_level, b.rayleigh_level)

    def test_tube_spacing_changes_the_pair_geometry_only(self) -> None:
        """A chiral tube spacing moves masses horizontally: blocks stay Hermitian PSD and real, and differ."""
        spaced = twelve_corner_covariance([1.0, 6.0], _layout(tube_spacing=40.0), MEDIUM, 1.0, 0.3, cavity=CAVITY)
        plain = twelve_corner_covariance([1.0, 6.0], LAYOUT, MEDIUM, 1.0, 0.3, cavity=CAVITY)
        assert not np.allclose(spaced.corner_blocks, plain.corner_blocks, rtol=1e-4, atol=0.0)
        np.testing.assert_allclose(spaced.corner_blocks, np.swapaxes(spaced.corner_blocks.conj(), -1, -2), atol=1e-24)
        assert np.abs(spaced.corner_blocks.imag).max() <= 1e-10 * np.abs(spaced.corner_blocks).max()
        eig = np.linalg.eigvalsh(spaced.corner_blocks)
        assert np.all(eig.min(axis=-1) >= -1e-10 * eig.max(axis=-1))
