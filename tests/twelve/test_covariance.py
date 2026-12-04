"""Tests for the per-corner 12-TM covariance engine on both engines (direction grid and 1-D quadrature).

Every numeric value is UNANCHORED: an illustrative crustal medium, a flat level and the chiral-layout
distances used by the layout tests, chosen to exercise the code, not a representative site. The
invariants run on the 1-D quadrature (default) and on the direction grid (``engine="grid"``); the grid
is small (``n_polar=6``, ``n_azimuth=12``) to keep the CPU load low, and 12 azimuth cells keep the 120°
corner symmetry and the ``k -> -k`` pairing exact. Tests that are specific to one engine say so.
"""

from __future__ import annotations

import numpy as np
import pytest

from gwmock_newtonian_noise.detector import TwelveMassLayout
from gwmock_newtonian_noise.families import BodyWaveFamily, CavityModel, RayleighFamily, uniform_sphere_density
from gwmock_newtonian_noise.seismic.field import RayleighWaveFieldConfig
from gwmock_newtonian_noise.seismic.medium import ElasticHalfSpace
from gwmock_newtonian_noise.seismic.spectrum import uniform_directional_density
from gwmock_newtonian_noise.twelve import N_CORNERS, TwelveCornerCovariance, twelve_corner_covariance

MEDIUM = ElasticHalfSpace(p_wave_speed=5800.0, s_wave_speed=3200.0, density=2700.0)
CAVITY = CavityModel(radius=10.0)
GRID = {"n_polar": 6, "n_azimuth": 12}
FREQUENCIES = np.array([0.05, 0.4, 1.3, 3.0])
D_ITM, D_ETM, LENGTH, DEPTH = 64.148, 536.353, 10_000.0, 300.0


def _layout(tube_spacing: float = 0.0, depth: float = DEPTH) -> TwelveMassLayout:
    return TwelveMassLayout(
        d_itm=D_ITM,
        d_etm=D_ETM,
        cavity_length=LENGTH,
        tube_spacing=tube_spacing,
        inner_arm="positive",
        depth=depth,
    )


def _rayleigh(level: float = 1.0, medium: ElasticHalfSpace = MEDIUM) -> RayleighFamily:
    config = RayleighWaveFieldConfig(
        medium=medium,
        surface_displacement_psd=lambda f: np.full(np.shape(f), level),
        directional_density=uniform_directional_density,
        n_azimuth=12,
    )
    return RayleighFamily(field=config, n_depth=60)


def _options(engine: str) -> dict[str, int]:
    """Return the grid options for ``engine="grid"`` (the quadrature takes none)."""
    return dict(GRID) if engine == "grid" else {}


def _build(  # noqa: PLR0913 -- keyword-only knobs mirroring the engine arguments.
    engine: str = "quadrature",
    frequencies=FREQUENCIES,
    *,
    medium=MEDIUM,
    p=0.3,
    level=1.0,
    cavity=CAVITY,
    **kwargs,
) -> TwelveCornerCovariance:
    return twelve_corner_covariance(
        frequencies, _layout(), medium, level, p, cavity=cavity, engine=engine, **_options(engine), **kwargs
    )


@pytest.fixture(scope="module", params=["quadrature", "grid"])
def engine(request: pytest.FixtureRequest) -> str:
    """Engine under test: every invariant holds on both."""
    return request.param


@pytest.fixture(scope="module")
def result(engine: str) -> TwelveCornerCovariance:
    """Baseline result with cavern, p = 0.3, flat level."""
    return _build(engine)


@pytest.fixture(scope="module")
def result_rayleigh(engine: str) -> TwelveCornerCovariance:
    """Result including an independent Rayleigh field."""
    return _build(engine, rayleigh=_rayleigh())


def _alpha(channel: np.ndarray) -> np.ndarray:
    """Correlation coefficient ``C_kl / sqrt(C_kk C_ll)`` per frequency, ``(F, 3, 3)``."""
    diag = np.sqrt(np.real(np.einsum("fkk->fk", channel)))
    return channel / (diag[:, :, None] * diag[:, None, :])


class TestShapesAndSumRule:
    """Result structure, outputs and the contribution sum rule."""

    def test_shapes_and_metadata(self, engine: str, result: TwelveCornerCovariance) -> None:
        """Shapes of every output and the recorded engine, grid size or node counts, and run time."""
        n = FREQUENCIES.size
        assert result.corner_blocks.shape == (N_CORNERS, n, 4, 4)
        assert result.tm_matrix.shape == (n, 12, 12)
        assert result.coupling.shape == (3, 12)
        assert result.channel_matrix.shape == (n, 3, 3)
        assert result.pair_contributions(0, 1).shape == (n, 12, 12)
        assert set(result.type_blocks) == {"P", "SV", "SH"}
        assert all(block.shape == (N_CORNERS, n, 4, 4) for block in result.type_blocks.values())
        assert result.metadata["engine"] == engine
        if engine == "grid":
            assert result.metadata["grid"] == {"n_polar": 6, "n_azimuth": 12, "size": 72, "n_modes": 216}
            assert result.metadata["n_theta"] is None
            assert result.metadata["tolerance"] is None
        else:
            assert result.metadata["grid"] is None
            assert len(result.metadata["n_theta"]) == n
            assert result.metadata["n_theta_max"] == max(result.metadata["n_theta"])
            assert set(result.metadata["n_theta_by_type"]) == {"P", "SV", "SH"}
            assert result.metadata["tolerance"] == 1e-6
        assert result.metadata["runtime_seconds"] > 0.0
        assert result.metadata["cavity_radius"] == 10.0
        assert result.metadata["rayleigh"] is False

    @pytest.mark.parametrize("rayleigh", [False, True])
    def test_pair_contributions_sum_to_channel_matrix(
        self, rayleigh: bool, result: TwelveCornerCovariance, result_rayleigh: TwelveCornerCovariance
    ) -> None:
        """Sum over (j, j') of the pair contributions equals C_kl to 1e-12 (relative)."""
        res = result_rayleigh if rayleigh else result
        channel = res.channel_matrix
        for k in range(3):
            for ell in range(3):
                total = res.pair_contributions(k, ell).sum(axis=(1, 2))
                np.testing.assert_allclose(total, channel[:, k, ell], rtol=1e-12, atol=1e-12 * np.abs(channel).max())

    def test_pair_contributions_only_inside_corners(self, result: TwelveCornerCovariance) -> None:
        """Pair contributions vanish outside the corner blocks."""
        mask = np.ones((12, 12), dtype=bool)
        for indices in result.corner_indices:
            mask[np.ix_(indices, indices)] = False
        assert np.all(result.pair_contributions(0, 0)[:, mask] == 0.0)

    def test_pair_contributions_index_validation(self, result: TwelveCornerCovariance) -> None:
        """Out-of-range interferometer indices are rejected."""
        with pytest.raises(ValueError, match="k must be"):
            result.pair_contributions(3, 0)
        with pytest.raises(ValueError, match="l must be"):
            result.pair_contributions(0, -1)

    def test_inter_corner_blocks_exactly_zero(self, result: TwelveCornerCovariance) -> None:
        """No pair of masses of different corners is coupled: the off-block entries are exactly zero."""
        tm = result.tm_matrix
        owner = np.empty(12, dtype=int)
        for corner, indices in enumerate(result.corner_indices):
            owner[list(indices)] = corner
        off = owner[:, None] != owner[None, :]
        assert np.all(tm[:, off] == 0.0)
        assert np.count_nonzero(tm[:, ~off]) > 0


class TestMatrixProperties:
    """Hermiticity, positive semidefiniteness and reality."""

    @pytest.mark.parametrize("rayleigh", [False, True])
    def test_hermitian_and_psd(
        self, rayleigh: bool, result: TwelveCornerCovariance, result_rayleigh: TwelveCornerCovariance
    ) -> None:
        """Blocks, 12x12 and channel matrices are Hermitian with min eigenvalue >= -1e-10 max."""
        res = result_rayleigh if rayleigh else result
        for matrix in (res.corner_blocks[0], res.corner_blocks[2], res.tm_matrix, res.channel_matrix):
            np.testing.assert_allclose(matrix, np.swapaxes(matrix.conj(), -1, -2), atol=1e-12 * np.abs(matrix).max())
            eig = np.linalg.eigvalsh(matrix)
            assert np.all(eig.min(axis=-1) >= -1e-10 * eig.max(axis=-1))

    @pytest.mark.parametrize("rayleigh", [False, True])
    def test_isotropic_equal_depth_is_real(
        self, rayleigh: bool, result: TwelveCornerCovariance, result_rayleigh: TwelveCornerCovariance
    ) -> None:
        """Isotropic field, equal depth: |Im C| <= 1e-10 |C| for blocks and channels."""
        res = result_rayleigh if rayleigh else result
        for matrix in (res.corner_blocks, res.channel_matrix):
            assert np.abs(matrix.imag).max() <= 1e-10 * np.abs(matrix).max()

    def test_diagonal_matches_direct_family_evaluation(self) -> None:
        """Grid engine: U_jj of one mass equals sum_m P_m |v_m|^2 computed straight from the body family."""
        result = _build("grid")
        layout = _layout()
        body = BodyWaveFamily(
            medium=MEDIUM,
            p_psd=lambda f: np.full(np.shape(f), 3 * 0.3),
            sv_psd=lambda f: np.full(np.shape(f), 1.5 * 0.7),
            sh_psd=lambda f: np.full(np.shape(f), 1.5 * 0.7),
            directional_density=uniform_sphere_density,
            free_surface=True,
            **GRID,
        )
        frequency = float(FREQUENCIES[1])
        index = result.corner_indices[1][2]
        position = layout.positions[index : index + 1]
        acceleration = body.acceleration(position, frequency)
        acceleration = acceleration + CAVITY.acceleration(
            body.displacement(position, frequency), np.array([MEDIUM.density]), position
        )
        v = -np.einsum("mc,c->m", acceleration[:, 0, :], layout.beam_vectors[index]) / (2 * np.pi * frequency) ** 2
        expected = np.sum(body.mode_power(frequency) * np.abs(v) ** 2)
        assert result.corner_blocks[1, 1, 2, 2].real == pytest.approx(expected, rel=1e-10)


class TestSymmetry:
    """Corner symmetry and the equal-corner statements."""

    def test_identical_corners_equal_channels_and_cross_spectra(self, result: TwelveCornerCovariance) -> None:
        """With 12 azimuth cells (rotation by 120 deg = 4 cells) corners agree to 1e-10 relative."""
        channel = result.channel_matrix
        psd = np.real(np.einsum("fkk->fk", channel))
        np.testing.assert_allclose(psd, psd[:, :1] * np.ones(3), rtol=1e-10)
        cross = np.stack([channel[:, 0, 1], channel[:, 1, 2], channel[:, 2, 0]])
        np.testing.assert_allclose(cross, cross[0] * np.ones((3, 1)), rtol=1e-10)

    def test_corner_blocks_have_equal_diagonals(self, result: TwelveCornerCovariance) -> None:
        """The four masses of a corner have the same U_jj (horizontal isotropy, equal depth)."""
        diag = np.real(np.einsum("cfjj->cfj", result.corner_blocks))
        np.testing.assert_allclose(diag, diag[..., :1] * np.ones(4), rtol=1e-10)

    def test_off_symmetric_grid_stated_tolerance(self) -> None:
        """Grid engine: with 8 azimuth cells (not a multiple of 3) corners agree only to the grid tolerance, 5 %."""
        res = twelve_corner_covariance(
            [0.4], _layout(), MEDIUM, 1.0, 0.3, cavity=CAVITY, engine="grid", n_polar=6, n_azimuth=8
        )
        psd = np.real(np.einsum("fkk->fk", res.channel_matrix))[0]
        assert np.ptp(psd) / psd.mean() < 0.05
        assert np.ptp(psd) > 0.0


class TestLowFrequencyLimits:
    """k d << 1 limits at 0.05 Hz."""

    def test_if_if_alpha_tends_to_minus_half(self, result: TwelveCornerCovariance) -> None:
        """alpha_kl -> -0.5 for k != l (tolerance 0.01)."""
        alpha = np.real(_alpha(result.channel_matrix)[0])
        off = alpha[~np.eye(3, dtype=bool)]
        np.testing.assert_allclose(off, -0.5, atol=0.01)

    def test_channel_psd_is_three_quarters_of_four_single_tm(self, result: TwelveCornerCovariance) -> None:
        """C_kk / (4 S_1) -> 3/4 with S_1 the corner-mean single-TM strain PSD (tolerance 0.01)."""
        single = np.real(np.einsum("cfjj->cf", result.corner_blocks)) / 4.0 / LENGTH**2
        channel = np.real(np.einsum("fkk->fk", result.channel_matrix))
        ratio = channel[0] / (4.0 * single[:, 0].mean())
        np.testing.assert_allclose(ratio, 0.75, atol=0.01)

    def test_correlation_decays_with_frequency(self, result: TwelveCornerCovariance) -> None:
        """The IF-IF correlation magnitude is smaller at 3 Hz than at 0.05 Hz."""
        alpha = np.abs(_alpha(result.channel_matrix)[:, 0, 1])
        assert alpha[-1] < alpha[0]


class TestFrequencyStretch:
    """alpha(f; s c_P, s c_S) = alpha(f / s; c_P, c_S)."""

    def test_stretch_with_cavern(self, engine: str) -> None:
        """Exact stretch at s = 1.2 on the same direction grid / nodes (body waves with cavern, no Rayleigh)."""
        s = 1.2
        faster = ElasticHalfSpace(s * MEDIUM.p_wave_speed, s * MEDIUM.s_wave_speed, MEDIUM.density)
        stretched = _build(engine, FREQUENCIES, medium=faster)
        reference = _build(engine, FREQUENCIES / s)
        np.testing.assert_allclose(_alpha(stretched.channel_matrix), _alpha(reference.channel_matrix), atol=1e-10)
        tm_stretched, tm_reference = stretched.tm_matrix, reference.tm_matrix
        diag_s = np.sqrt(np.real(np.einsum("fjj->fj", tm_stretched)))
        diag_r = np.sqrt(np.real(np.einsum("fjj->fj", tm_reference)))
        coh_s = tm_stretched / (diag_s[:, :, None] * diag_s[:, None, :] + 1e-300)
        coh_r = tm_reference / (diag_r[:, :, None] * diag_r[:, None, :] + 1e-300)
        np.testing.assert_allclose(coh_s, coh_r, atol=1e-10)

    def test_psd_changes_by_one_common_factor(self, engine: str) -> None:
        """The PSD ratio is the same for all channels and equals s^-4 (delta x = -a / omega^2)."""
        s = 1.2
        faster = ElasticHalfSpace(s * MEDIUM.p_wave_speed, s * MEDIUM.s_wave_speed, MEDIUM.density)
        a = np.real(np.einsum("fkk->fk", _build(engine, FREQUENCIES, medium=faster).channel_matrix))
        b = np.real(np.einsum("fkk->fk", _build(engine, FREQUENCIES / s).channel_matrix))
        ratio = a / b
        np.testing.assert_allclose(ratio, ratio[:, :1] * np.ones(3), rtol=1e-10)
        np.testing.assert_allclose(ratio, s**-4, rtol=1e-10)


class TestUnitBlocksAndRecombination:
    """Per-wave-type unit blocks give C(p) by linear recombination."""

    def test_recombination_reproduces_direct_build(self, engine: str, result: TwelveCornerCovariance) -> None:
        """recombine(p, level) equals a fresh evaluation at the new values."""
        level = 2.5e-12 * (1.0 + FREQUENCIES)
        fresh = _build(engine, p=0.8, level=level)
        again = result.recombine(p=0.8, level=level)
        np.testing.assert_allclose(again.corner_blocks, fresh.corner_blocks, rtol=1e-12)
        np.testing.assert_allclose(again.channel_matrix, fresh.channel_matrix, rtol=1e-12)
        assert again.type_blocks["P"] is result.type_blocks["P"]

    def test_p_scan_is_linear_in_the_unit_blocks(self, result: TwelveCornerCovariance) -> None:
        """U(p) = S [3 p U^P + 1.5 (1 - p) (U^SV + U^SH)] built from the exposed blocks."""
        blocks = result.type_blocks
        for p in (0.0, 0.25, 1.0):
            expected = 1.0 * (3 * p * blocks["P"] + 1.5 * (1 - p) * (blocks["SV"] + blocks["SH"]))
            np.testing.assert_allclose(result.recombine(p=p).corner_blocks, expected, rtol=1e-12)

    def test_unit_blocks_independent_of_level_and_p(self, engine: str) -> None:
        """The unit blocks do not depend on S, p."""
        a, b = _build(engine, p=0.1, level=1.0), _build(engine, p=0.9, level=7.0)
        for key in a.type_blocks:
            np.testing.assert_array_equal(a.type_blocks[key], b.type_blocks[key])

    def test_extreme_p_isolates_wave_types(self, result: TwelveCornerCovariance) -> None:
        """P = 1 is pure P; p = 0 is pure S."""
        blocks = result.type_blocks
        np.testing.assert_allclose(result.recombine(p=1.0).corner_blocks, 3 * blocks["P"], rtol=1e-12)
        np.testing.assert_allclose(
            result.recombine(p=0.0).corner_blocks, 1.5 * (blocks["SV"] + blocks["SH"]), rtol=1e-12
        )

    def test_blocks_are_psd_per_type(self, result: TwelveCornerCovariance) -> None:
        """Each unit block is Hermitian PSD (a Gram matrix)."""
        for block in result.type_blocks.values():
            eig = np.linalg.eigvalsh(block)
            assert np.all(eig.min(axis=-1) >= -1e-12 * eig.max(axis=-1))

    def test_per_corner_parameters(self, result: TwelveCornerCovariance) -> None:
        """A (3, F) level scales each corner block independently (the corner loop is explicit)."""
        factors = np.array([1.0, 2.0, 4.0])[:, None] * np.ones((1, FREQUENCIES.size))
        scaled = result.recombine(level=factors)
        for corner, factor in enumerate((1.0, 2.0, 4.0)):
            np.testing.assert_allclose(scaled.corner_blocks[corner], factor * result.corner_blocks[corner], rtol=1e-12)
        # Every IF draws on one mass group of each corner, so the PSDs stay equal; the cross-spectra do not.
        channel = scaled.channel_matrix
        assert not np.allclose(channel[:, 0, 1], channel[:, 1, 2], rtol=1e-2, atol=0.0)

    def test_callable_and_array_inputs_agree(self, engine: str) -> None:
        """A callable level/p equals the same values as arrays."""
        by_callable = _build(engine, level=lambda f: 1.0 / f**2, p=lambda f: np.full(f.shape, 0.25))
        by_array = _build(engine, level=1.0 / FREQUENCIES**2, p=np.full(FREQUENCIES.shape, 0.25))
        np.testing.assert_allclose(by_callable.corner_blocks, by_array.corner_blocks, rtol=1e-14)


class TestRayleighAndCavern:
    """The optional Rayleigh field and the cavern switch."""

    def test_rayleigh_adds_an_independent_psd_block(
        self, result: TwelveCornerCovariance, result_rayleigh: TwelveCornerCovariance
    ) -> None:
        """Body blocks are unchanged; the Rayleigh block adds S_R U^R and is PSD."""
        assert set(result_rayleigh.type_blocks) == {"P", "SV", "SH", "R"}
        assert result_rayleigh.metadata["rayleigh"] is True
        np.testing.assert_allclose(result_rayleigh.type_blocks["P"], result.type_blocks["P"])
        extra = result_rayleigh.corner_blocks - result.corner_blocks
        np.testing.assert_allclose(extra, result_rayleigh.type_blocks["R"], rtol=1e-10)
        assert np.all(np.linalg.eigvalsh(extra).min(axis=-1) >= -1e-10 * np.linalg.eigvalsh(extra).max(axis=-1))
        assert np.all(np.real(np.einsum("cfjj->cfj", extra)) > 0.0)

    def test_zero_rayleigh_level_recovers_body_waves(
        self, result: TwelveCornerCovariance, result_rayleigh: TwelveCornerCovariance
    ) -> None:
        """Setting the Rayleigh level to zero removes it again; it can also be raised."""
        off = result_rayleigh.recombine(rayleigh_level=0.0)
        np.testing.assert_allclose(off.corner_blocks, result.corner_blocks, rtol=1e-12)
        double = result_rayleigh.recombine(rayleigh_level=2.0)
        np.testing.assert_allclose(
            double.corner_blocks - result.corner_blocks, 2.0 * result_rayleigh.type_blocks["R"], rtol=1e-10
        )

    def test_rayleigh_level_needs_a_rayleigh_field(self, result: TwelveCornerCovariance) -> None:
        """A positive Rayleigh level without a Rayleigh field is rejected."""
        with pytest.raises(ValueError, match="Rayleigh field"):
            result.recombine(rayleigh_level=1.0)

    def test_rayleigh_medium_must_match(self, engine: str) -> None:
        """A Rayleigh field in another medium is rejected."""
        other = ElasticHalfSpace(6000.0, 3200.0, 2700.0)
        with pytest.raises(ValueError, match="same medium"):
            _build(engine, rayleigh=_rayleigh(medium=other))

    def test_negative_rayleigh_psd_rejected(self, engine: str) -> None:
        """A negative surface PSD is rejected."""
        with pytest.raises(ValueError, match="Rayleigh surface PSD"):
            _build(engine, rayleigh=_rayleigh(level=-1.0))

    def test_cavern_changes_the_result_and_stays_psd(self, engine: str, result: TwelveCornerCovariance) -> None:
        """Without the cavern the levels differ; the matrix stays PSD."""
        bare = _build(engine, cavity=None)
        assert bare.metadata["cavity_radius"] is None
        assert not np.allclose(bare.corner_blocks, result.corner_blocks, rtol=1e-3, atol=0.0)
        eig = np.linalg.eigvalsh(bare.tm_matrix)
        assert np.all(eig.min(axis=-1) >= -1e-10 * eig.max(axis=-1))

    def test_rayleigh_block_matches_direct_family_evaluation(self, result_rayleigh: TwelveCornerCovariance) -> None:
        """U_jj of the Rayleigh unit block equals sum_m w_m |v_m|^2 straight from RayleighFamily + cavern."""
        layout = _layout()
        ray = _rayleigh()
        frequency = float(FREQUENCIES[2])
        index = result_rayleigh.corner_indices[2][1]
        position = layout.positions[index : index + 1]
        acceleration = ray.acceleration(position, frequency) + CAVITY.acceleration(
            ray.displacement(position, frequency), np.array([MEDIUM.density]), position
        )
        v = -np.einsum("mc,c->m", acceleration[:, 0, :], layout.beam_vectors[index]) / (2 * np.pi * frequency) ** 2
        expected = np.sum(ray.field.azimuth_weights() * np.abs(v) ** 2)
        assert result_rayleigh.type_blocks["R"][2, 2, 1, 1].real == pytest.approx(expected, rel=1e-10)
        assert expected > 0.0


class TestImmutability:
    """Shared result data is read-only."""

    def test_arrays_and_mappings_are_read_only(self, result: TwelveCornerCovariance) -> None:
        """Unit blocks, blocks and metadata cannot be modified in place."""
        for array in (result.type_blocks["P"], result.corner_blocks, result.level, result.p, result.frequencies):
            with pytest.raises(ValueError, match="read-only"):
                array[...] = 0.0
        with pytest.raises(TypeError):
            result.type_blocks["P"] = result.type_blocks["SV"]  # type: ignore[index]
        with pytest.raises(TypeError):
            result.metadata["x"] = 1  # type: ignore[index]

    def test_recombined_results_stay_independent(self, result: TwelveCornerCovariance) -> None:
        """Recombine shares the unit blocks but never changes the original."""
        before = result.corner_blocks.copy()
        result.recombine(p=0.9, level=3.0)
        np.testing.assert_array_equal(result.corner_blocks, before)

    def test_callers_frequency_array_is_not_frozen(self, engine: str) -> None:
        """The engine copies the frequencies, so the caller's array stays writable."""
        freqs = np.array([0.1, 0.2])
        twelve_corner_covariance(freqs, _layout(), MEDIUM, 1.0, 0.3, engine=engine, **_options(engine))
        assert freqs.flags["W"]


class TestValidation:
    """Input validation."""

    @pytest.mark.parametrize("n_azimuth", [9, 7])
    def test_odd_azimuth_rejected(self, n_azimuth: int) -> None:
        """Grid engine: an odd azimuth count breaks the k -> -k pairing and is rejected."""
        with pytest.raises(ValueError, match="n_azimuth must be even"):
            twelve_corner_covariance([0.4], _layout(), MEDIUM, 1.0, 0.3, engine="grid", n_polar=6, n_azimuth=n_azimuth)

    @pytest.mark.parametrize("bad", [[], [0.0, 1.0], [-1.0], [np.nan], [[1.0, 2.0]]])
    def test_bad_frequencies(self, engine: str, bad: object) -> None:
        """Empty, non-positive, non-finite or 2-D frequencies are rejected."""
        with pytest.raises(ValueError, match="frequencies"):
            twelve_corner_covariance(bad, _layout(), MEDIUM, 1.0, 0.3, engine=engine, **_options(engine))  # type: ignore[arg-type]

    def test_bad_level_and_p(self, engine: str) -> None:
        """Negative level, p outside [0, 1] and wrongly shaped inputs are rejected."""
        with pytest.raises(ValueError, match="level"):
            _build(engine, level=-1.0)
        with pytest.raises(ValueError, match="p must"):
            _build(engine, p=1.5)
        with pytest.raises(ValueError, match="level must be a scalar"):
            _build(engine, level=np.ones(FREQUENCIES.size + 1))
        with pytest.raises(ValueError, match="at most"):
            _build(engine, p=np.nan)

    def test_cavern_must_fit_below_the_surface(self, engine: str) -> None:
        """A cavern larger than the depth is rejected by the cavity model."""
        with pytest.raises(ValueError, match="deeper than the cavity radius"):
            _build(engine, cavity=CavityModel(radius=DEPTH + 1.0))
