"""Tests of the seamless synthesis: the filter, the ``synthesis="seamless"`` backend option and its statistics.

The site is an illustrative, UNANCHORED one chosen to exercise the code. Statistical tests use Hann-windowed,
non-overlapping periodograms (the Hann window keeps the leakage of the steep spectrum below the statistical error),
averaged over ``K`` windows:

* PSD: the relative standard deviation of the mean of ``K`` independent periodograms is ``1 / sqrt(K)``.
* Complex coherence ``gamma = C_ab / sqrt(C_aa C_bb)``: each of its real and imaginary parts has a standard
  deviation of ``(1 - |gamma|^2) / sqrt(2 K)`` for large ``K`` (Bendat & Piersol, random error of the coherence
  estimate), so a difference of two independent estimates has the quadrature sum.

All draws are seeded, so every test is deterministic.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from gwmock_newtonian_noise.twelve import TwelveTestMassConfig
from gwmock_newtonian_noise.twelve.backend import TwelveTestMassJointSimulator
from gwmock_newtonian_noise.twelve.synthesis import (
    LOW_FREQUENCY_TAPER_WIDTH,
    MIN_BLOCK_DURATION,
    SeamlessSynthesizer,
    channel_matrix_filter,
    hermitian_square_root,
    low_frequency_ramp,
)

pytestmark = pytest.mark.unit

FS = 16.0
BLOCK_SAMPLES = 1024  # 64 s at FS
WINDOW = 64  # 4 s periodogram windows: a resolution of 0.25 Hz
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
    "field": {"spectrum": 1e-12, "p": 1.0 / 3.0},
}
#: Frequencies (hertz) on the periodogram grid, above ``low_frequency_cutoff + 1 Hz``, at which statistics are compared.
TEST_FREQUENCIES = (2.5, 4.0, 6.0, 7.5)
PAIRS = ((0, 1), (0, 2), (1, 2))


def _config() -> TwelveTestMassConfig:
    return TwelveTestMassConfig.model_validate(copy.deepcopy(SITE))


def _seamless(seed: int | None = 11, **kwargs) -> TwelveTestMassJointSimulator:
    kwargs.setdefault("sampling_frequency", FS)
    return TwelveTestMassJointSimulator(_config(), seed=seed, synthesis="seamless", **kwargs)


@pytest.fixture(scope="module")
def seamless() -> TwelveTestMassJointSimulator:
    """One seamless backend (64 s blocks, 1 Hz cutoff) shared by read-only tests."""
    return _seamless()


@pytest.fixture(scope="module")
def segmented() -> TwelveTestMassJointSimulator:
    """The segmented backend with the same grid (64 s segments): the exact model and the control."""
    return TwelveTestMassJointSimulator(_config(), sampling_frequency=FS, segment_duration=64.0, seed=11)


@pytest.fixture(scope="module")
def long_series(seamless) -> np.ndarray:
    """600 blocks (about 10.7 hours) of the three channels, ``(3, 614400)``."""
    n = 600 * BLOCK_SAMPLES
    realization = seamless.generate_joint(n / FS, FS, list(seamless.detectors), [], seed=5)
    return np.stack([realization.strain[name] for name in seamless.detectors])


def _periodograms(series: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Return the Hann-windowed rfft of the windows beginning at ``starts``, ``(3, K, F)`` (scaled to a PSD)."""
    window = np.hanning(WINDOW + 1)[:-1]  # periodic Hann
    index = starts[:, None] + np.arange(WINDOW)[None, :]
    spectra = np.fft.rfft(series[:, index] * window, axis=-1)
    return spectra * np.sqrt(2.0 / (FS * np.sum(window**2)))


def _cross(spectra: np.ndarray) -> np.ndarray:
    """Return the mean one-sided cross-spectral matrix ``(F, 3, 3)`` over the windows."""
    return np.einsum("akf,bkf->fab", spectra, np.conj(spectra)) / spectra.shape[1]


def _coherence(matrix: np.ndarray, a: int, b: int) -> np.ndarray:
    return matrix[:, a, b] / np.sqrt(matrix[:, a, a].real * matrix[:, b, b].real)


def _bin(frequency: float) -> int:
    return round(frequency * WINDOW / FS)


class TestFilter:
    """The Hermitian square root, the low-cutoff ramp and the matrix filter."""

    def test_the_hermitian_root_squares_back_and_clips_negative_eigenvalues(self) -> None:
        """``root @ root`` is the matrix for a PSD input; a negative eigenvalue becomes zero."""
        rng = np.random.default_rng(1)
        a = rng.standard_normal((5, 3, 3)) + 1j * rng.standard_normal((5, 3, 3))
        psd = a @ np.conj(np.swapaxes(a, -1, -2))
        root = hermitian_square_root(psd)
        np.testing.assert_allclose(root @ root, psd, rtol=1e-10)
        indefinite = np.diag([1.0, 4.0, -9.0]).astype(complex)
        np.testing.assert_allclose(hermitian_square_root(indefinite) ** 2, np.diag([1.0, 4.0, 0.0]), atol=1e-12)

    def test_the_ramp_is_zero_below_the_cutoff_and_one_a_width_above(self) -> None:
        """Zero up to ``low_frequency_cutoff``, ``sin^2`` over one hertz, one above; monotonic."""
        frequencies = np.array([0.0, 0.9, 1.0, 1.5, 2.0, 3.0])
        ramp = low_frequency_ramp(frequencies, 1.0)
        assert LOW_FREQUENCY_TAPER_WIDTH == 1.0
        np.testing.assert_allclose(ramp, [0.0, 0.0, 0.0, 0.5, 1.0, 1.0], atol=1e-12)
        assert np.all(np.diff(ramp) >= 0.0)

    def test_the_filter_is_real_and_reproduces_the_matrix_above_the_ramp(self) -> None:
        """``(2 / fs) H H^H`` equals ``C`` at the grid frequencies, DC is zero, the Nyquist bin uses Re(C)."""
        rng = np.random.default_rng(2)
        n_bins = BLOCK_SAMPLES // 2 + 1
        a = rng.standard_normal((n_bins, 3, 3)) + 1j * rng.standard_normal((n_bins, 3, 3))
        matrix = a @ np.conj(np.swapaxes(a, -1, -2))
        taps = channel_matrix_filter(
            matrix, block_samples=BLOCK_SAMPLES, sampling_frequency=FS, low_frequency_cutoff=0.0
        )
        assert taps.shape == (3, 3, BLOCK_SAMPLES)
        assert taps.dtype == np.float64
        grid = np.fft.rfft(taps, axis=-1)
        recovered = 2.0 / FS * np.einsum("abf,cbf->fac", grid, np.conj(grid))
        frequencies = np.fft.rfftfreq(BLOCK_SAMPLES, 1 / FS)
        above = frequencies >= 1.0
        above[-1] = False
        np.testing.assert_allclose(recovered[above], matrix[above], rtol=1e-9)
        assert np.max(np.abs(recovered[0])) < 1e-12 * np.max(np.abs(matrix))
        np.testing.assert_allclose(recovered[-1], matrix[-1].real, rtol=1e-9)

    def test_an_odd_block_has_no_nyquist_bin_and_still_reproduces_the_matrix(self) -> None:
        """A block of 1025 samples (``fs = 1025 / 64`` Hz) has ``513`` bins and no real-only top bin."""
        samples, rate = 1025, 1025 / 64.0
        rng = np.random.default_rng(3)
        a = rng.standard_normal((samples // 2 + 1, 2, 2)) + 1j * rng.standard_normal((samples // 2 + 1, 2, 2))
        matrix = a @ np.conj(np.swapaxes(a, -1, -2))
        synth = SeamlessSynthesizer(matrix, block_samples=samples, sampling_frequency=rate, low_frequency_cutoff=0.0)
        above = np.fft.rfftfreq(samples, 1 / rate) >= 1.0
        np.testing.assert_allclose(synth.target_matrix()[above], matrix[above], rtol=1e-9)
        assert synth.block(1, 0).shape == (2, samples)

    def test_the_synthesizer_reports_its_resolution_and_target(self) -> None:
        """Resolution ``fs / B``; the target is ``C`` times the ramp squared with zero DC."""
        n_bins = BLOCK_SAMPLES // 2 + 1
        matrix = np.broadcast_to(np.eye(3, dtype=complex), (n_bins, 3, 3)).copy()
        synth = SeamlessSynthesizer(
            matrix, block_samples=BLOCK_SAMPLES, sampling_frequency=FS, low_frequency_cutoff=2.0
        )
        assert synth.block_samples == BLOCK_SAMPLES
        assert synth.frequency_resolution == FS / BLOCK_SAMPLES
        assert synth.low_frequency_cutoff == 2.0
        target = synth.target_matrix()
        frequencies = np.fft.rfftfreq(BLOCK_SAMPLES, 1 / FS)
        expected = low_frequency_ramp(frequencies, 2.0) ** 2
        expected[0] = 0.0
        np.testing.assert_allclose(target[:, 0, 0].real[:-1], expected[:-1], atol=1e-12)
        assert target is not synth.target_matrix()

    def test_a_short_block_or_a_wrong_matrix_is_refused(self) -> None:
        """Blocks under 64 s and matrices that do not match the block grid raise."""
        short = 63 * 16
        with pytest.raises(ValueError, match="at least 64"):
            SeamlessSynthesizer(
                np.ones((short // 2 + 1, 1, 1), dtype=complex),
                block_samples=short,
                sampling_frequency=FS,
                low_frequency_cutoff=1.0,
            )
        with pytest.raises(ValueError, match="matrix must have shape"):
            SeamlessSynthesizer(
                np.ones((10, 3, 3), dtype=complex),
                block_samples=BLOCK_SAMPLES,
                sampling_frequency=FS,
                low_frequency_cutoff=1.0,
            )
        assert MIN_BLOCK_DURATION == 64.0

    def test_the_process_is_addressed_by_absolute_sample_index(self) -> None:
        """A window drawn alone equals the same window of a long draw, across a block boundary."""
        n_bins = BLOCK_SAMPLES // 2 + 1
        frequencies = np.fft.rfftfreq(BLOCK_SAMPLES, 1 / FS)
        matrix = np.zeros((n_bins, 2, 2), dtype=complex)
        matrix[:, 0, 0] = 1.0 / (1.0 + frequencies)
        matrix[:, 1, 1] = 2.0
        matrix[:, 0, 1] = matrix[:, 1, 0] = 0.3
        build = lambda: SeamlessSynthesizer(  # noqa: E731
            matrix, block_samples=BLOCK_SAMPLES, sampling_frequency=FS, low_frequency_cutoff=0.5
        )
        long = build().draw(7, 0, 5 * BLOCK_SAMPLES)
        alone = build().draw(7, 3 * BLOCK_SAMPLES - 40, 100)
        np.testing.assert_array_equal(alone, long[:, 3 * BLOCK_SAMPLES - 40 : 3 * BLOCK_SAMPLES + 60])
        assert not np.array_equal(build().draw(8, 0, 100), long[:, :100])

    def test_the_output_variance_does_not_depend_on_the_position_in_a_block(self) -> None:
        """The variance of every sample is the tap energy, at the start, middle and end of a block alike.

        4000 independent blocks of a flat spectrum (almost white output): the mean of ``x^2`` over a stretch of
        100 offsets has a relative standard deviation of ``sqrt(2 / (4000 * 100))``; each stretch must agree
        with the exact value ``sum h^2`` within 5 of them.
        """
        n_bins = BLOCK_SAMPLES // 2 + 1
        matrix = np.ones((n_bins, 1, 1), dtype=complex)
        synth = SeamlessSynthesizer(
            matrix, block_samples=BLOCK_SAMPLES, sampling_frequency=FS, low_frequency_cutoff=0.0
        )
        taps = channel_matrix_filter(
            matrix, block_samples=BLOCK_SAMPLES, sampling_frequency=FS, low_frequency_cutoff=0.0
        )
        exact = float(np.sum(taps[0, 0] ** 2))
        variance = np.mean(np.stack([synth.block(1, index)[0] ** 2 for index in range(4000)]), axis=0)
        sigma = np.sqrt(2.0 / (4000.0 * 100.0))
        for start in (0, 460, 924):
            assert abs(np.mean(variance[start : start + 100]) / exact - 1.0) < 5.0 * sigma, start


class TestBackendOptions:
    """``synthesis`` and the parameters that belong to it."""

    def test_the_default_is_segmented_and_requires_a_segment_duration(self) -> None:
        """Without ``synthesis`` nothing changes: ``segment_duration`` is required."""
        with pytest.raises(ValueError, match="segment_duration is required"):
            TwelveTestMassJointSimulator(_config(), sampling_frequency=FS)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"synthesis": "overlap"}, "synthesis must be one of"),
            ({"segment_duration": 64.0, "block_duration": 64.0}, "apply to synthesis='seamless' only"),
            ({"segment_duration": 64.0, "low_frequency_cutoff": 1.0}, "apply to synthesis='seamless' only"),
        ],
    )
    def test_segmented_refuses_the_seamless_parameters(self, kwargs, message) -> None:
        """A seamless-only parameter, or an unknown synthesis, raises before any model evaluation."""
        with pytest.raises(ValueError, match=message):
            TwelveTestMassJointSimulator(_config(), sampling_frequency=FS, **kwargs)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"segment_duration": 64.0}, "use block_duration"),
            ({"block_duration": 32.0}, "at least 64"),
            ({"low_frequency_cutoff": -1.0}, "non-negative"),
            ({"low_frequency_cutoff": float("nan")}, "non-negative"),
            ({"low_frequency_cutoff": 8.0}, "below the Nyquist"),
        ],
    )
    def test_seamless_refuses_invalid_parameters(self, kwargs, message) -> None:
        """A segment length, a short block and an impossible cutoff raise."""
        with pytest.raises(ValueError, match=message):
            _seamless(**kwargs)

    def test_a_seamless_simulator_has_no_independent_segments(self, seamless) -> None:
        """The segment draw of the default process is refused instead of failing on a missing attribute."""
        with pytest.raises(RuntimeError, match="no independent segments"):
            seamless._synthesize_segment(np.random.SeedSequence(0))

    def test_defaults_are_a_64_second_block_and_a_one_hertz_cutoff(self, seamless) -> None:
        """The metadata records the synthesis, the block, the cutoff and the resolution."""
        meta = seamless.metadata["newtonian_body12"]
        assert meta["synthesis"] == "seamless"
        assert meta["block_duration"] == 64.0
        assert meta["low_frequency_cutoff"] == 1.0
        assert seamless.segment_samples == BLOCK_SAMPLES

    def test_a_coarse_grid_is_recorded_and_follows_the_exact_model(self, seamless) -> None:
        """``n_grid_points`` works with the seamless synthesis and is recorded in the provenance."""
        coarse = _seamless(n_grid_points=160)
        realization = coarse.generate_joint(8.0, FS, list(coarse.detectors), [], seed=1)
        assert realization.provenance["n_grid_points"] == 160
        above = np.fft.rfftfreq(BLOCK_SAMPLES, 1 / FS) >= 2.0
        exact, approximate = seamless.covariance().matrix[above], coarse.covariance().matrix[above]
        scale = np.max(np.abs(exact), axis=(1, 2), keepdims=True)
        assert np.max(np.abs(approximate - exact) / scale) < 5e-2

    def test_provenance_records_the_synthesis_and_stays_json_native(self, seamless) -> None:
        """Provenance names the synthesis, the cutoff, the resolution and the white-block seed streams."""
        provenance = seamless.generate_joint(10.0, FS, list(seamless.detectors), [], seed=4).provenance
        assert provenance["synthesis"] == "seamless"
        assert provenance["low_frequency_cutoff"] == 1.0
        assert provenance["frequency_resolution"] == FS / BLOCK_SAMPLES
        assert "per white block" in provenance["rng_stream"]
        assert provenance["segment_duration"] == 64.0
        json.dumps(provenance)

    def test_segmented_provenance_is_unchanged_in_kind(self, segmented) -> None:
        """The segmented process records ``synthesis='segmented'``, no cutoff and its own stream rule."""
        provenance = segmented.generate_joint(8.0, FS, list(segmented.detectors), [], seed=4).provenance
        assert provenance["synthesis"] == "segmented"
        assert provenance["low_frequency_cutoff"] is None
        assert "per segment" in provenance["rng_stream"]

    def test_the_docstring_tells_the_user_where_to_put_the_cutoff(self) -> None:
        """The cutoff must lie at least 1 Hz below the band of interest, and the docstring says so."""
        assert "at least 1 Hz below" in TwelveTestMassJointSimulator.__init__.__doc__


class TestResolutionAndCutoff:
    """Frequency resolution and the low-frequency behaviour."""

    def test_the_resolution_is_at_most_one_sixty_fourth_hertz_from_the_metadata(self, seamless) -> None:
        """``fs / block`` from the metadata, the provenance and the covariance grid are all <= 1/64 Hz."""
        meta = seamless.metadata["newtonian_body12"]
        assert meta["frequency_resolution"] <= 1.0 / 64.0
        assert meta["frequency_resolution"] == pytest.approx(1.0 / meta["block_duration"])
        grid = seamless.covariance().frequencies
        assert np.max(np.diff(grid)) <= 1.0 / 64.0 + 1e-12
        longer = _seamless(block_duration=128.0)
        assert longer.metadata["newtonian_body12"]["frequency_resolution"] == pytest.approx(1.0 / 128.0)

    def test_the_covariance_is_zero_below_the_cutoff_and_the_exact_model_above_the_ramp(
        self, seamless, segmented
    ) -> None:
        """Zero below ``low_frequency_cutoff``; the unmodified model from ``low_frequency_cutoff + 1 Hz`` up; the ramp in between."""
        grid = seamless.covariance().frequencies
        mine, exact = seamless.covariance().matrix, segmented.covariance().matrix
        scale = np.max(np.abs(exact))
        assert np.max(np.abs(mine[grid <= 1.0])) < 1e-12 * scale
        above = (grid >= 2.0) & (grid < FS / 2)
        np.testing.assert_allclose(mine[above], exact[above], rtol=1e-8, atol=1e-12 * scale)
        ramp = (grid > 1.0) & (grid < 2.0)
        factor = low_frequency_ramp(grid[ramp], 1.0) ** 2
        np.testing.assert_allclose(mine[ramp], exact[ramp] * factor[:, None, None], rtol=1e-8, atol=1e-12 * scale)

    def test_the_series_has_no_power_below_the_cutoff(self, long_series) -> None:
        """The periodogram at 0.5 Hz is far below the model at 2.5 Hz (it is round-off and window leakage)."""
        starts = np.arange(0, long_series.shape[1] - WINDOW, WINDOW)
        matrix = _cross(_periodograms(long_series, starts))
        assert matrix[_bin(0.5), 0, 0].real < 1e-4 * matrix[_bin(2.5), 0, 0].real


class TestNoJoins:
    """No step in variance or coherence at block boundaries."""

    @staticmethod
    def _starts(n_blocks: int) -> tuple[np.ndarray, np.ndarray]:
        """Windows that straddle a block boundary (their middle) and windows wholly inside one block."""
        straddling = BLOCK_SAMPLES * np.arange(1, n_blocks) - WINDOW // 2
        inside = (BLOCK_SAMPLES * np.arange(n_blocks)[:, None] + WINDOW * np.arange(BLOCK_SAMPLES // WINDOW)).ravel()
        return straddling, inside

    def test_psd_and_coherence_of_straddling_windows_match_the_others(self, long_series) -> None:
        """Straddling and non-straddling windows agree within 3 sigma, PSD and complex coherence.

        With ``K_s`` straddling and ``K_n`` other windows the PSD ratio has a relative standard deviation of
        ``sqrt(1 / K_s + 1 / K_n)``; the coherence components use the quadrature sum of the two estimates'.
        """
        straddling, inside = self._starts(long_series.shape[1] // BLOCK_SAMPLES)
        edge = _cross(_periodograms(long_series, straddling))
        bulk = _cross(_periodograms(long_series, inside))
        k_s, k_n = straddling.size, inside.size
        for frequency in TEST_FREQUENCIES:
            k = _bin(frequency)
            for channel in range(3):
                ratio = edge[k, channel, channel].real / bulk[k, channel, channel].real
                assert abs(ratio - 1.0) < 3.0 * np.sqrt(1.0 / k_s + 1.0 / k_n), (frequency, channel)
            gamma_s, gamma_n = _coherence(edge, 0, 1)[k], _coherence(bulk, 0, 1)[k]
            level = 1.0 - abs(gamma_n) ** 2
            sigma = level * np.sqrt(1.0 / (2.0 * k_s) + 1.0 / (2.0 * k_n))
            assert abs((gamma_s - gamma_n).real) < 3.0 * sigma, frequency
            assert abs((gamma_s - gamma_n).imag) < 3.0 * sigma, frequency

    def test_the_control_independent_segments_do_show_the_join(self, segmented) -> None:
        """The same comparison on independent 64 s segments finds the join: excess power at high frequency.

        This shows the comparison above can fail: a straddling window of the segmented process contains a jump
        whose leakage exceeds the steep spectrum at 7.5 Hz.
        """
        n_blocks = 200
        series = segmented.generate_joint(n_blocks * 64.0, FS, list(segmented.detectors), [], seed=5)
        stacked = np.stack([series.strain[name] for name in segmented.detectors])
        straddling, inside = self._starts(n_blocks)
        edge = _cross(_periodograms(stacked, straddling))
        bulk = _cross(_periodograms(stacked, inside))
        assert edge[_bin(7.5), 0, 0].real / bulk[_bin(7.5), 0, 0].real > 1.2


class TestStatistics:
    """Welch estimates against the covariance."""

    def test_psd_and_complex_coherence_match_the_model_within_five_sigma(self, long_series, seamless) -> None:
        """PSDs and complex coherences of all pairs agree with ``C(f)`` within 5 sigma of the estimator.

        ``K`` is the number of non-overlapping Hann windows (periodic Hann), ``sigma_PSD = PSD / sqrt(K)`` and
        ``sigma_gamma = (1 - |gamma|^2) / sqrt(2 K)`` for each of the real and imaginary parts.
        """
        starts = np.arange(13, long_series.shape[1] - WINDOW, WINDOW)  # not aligned to a block either
        estimate = _cross(_periodograms(long_series, starts))
        k_windows = starts.size
        model = seamless.covariance().matrix
        grid = seamless.covariance().frequencies
        for frequency in TEST_FREQUENCIES:
            k = _bin(frequency)
            m = np.argmin(np.abs(grid - frequency))
            for channel in range(3):
                expected = model[m, channel, channel].real
                assert abs(estimate[k, channel, channel].real / expected - 1.0) < 5.0 / np.sqrt(k_windows)
            for a, b in PAIRS:
                gamma = model[m, a, b] / np.sqrt(model[m, a, a].real * model[m, b, b].real)
                sigma = (1.0 - abs(gamma) ** 2) / np.sqrt(2.0 * k_windows)
                difference = _coherence(estimate, a, b)[k] - gamma
                assert abs(difference.real) < 5.0 * sigma, (frequency, a, b)
                assert abs(difference.imag) < 5.0 * sigma, (frequency, a, b)


class TestSeededProcess:
    """Determinism and chunk invariance of the declared process."""

    def test_same_seed_is_bit_identical_and_other_seeds_differ(self, seamless) -> None:
        """Two instances with one seed agree bit for bit; another seed does not."""
        names = list(seamless.detectors)
        first = seamless.generate_joint(200.0, FS, names, [], seed=9)
        again = _seamless(seed=9).generate_joint(200.0, FS, names, [], seed=9)
        other = seamless.generate_joint(200.0, FS, names, [], seed=10)
        for name in names:
            np.testing.assert_array_equal(first.strain[name], again.strain[name])
            assert not np.array_equal(first.strain[name], other.strain[name])

    def test_an_unseeded_run_can_be_replayed_from_its_recorded_entropy(self) -> None:
        """``seed_entropy`` in the provenance replays an unseeded realisation."""
        simulator = _seamless(seed=None)
        names = list(simulator.detectors)
        first = simulator.generate_joint(100.0, FS, names, [])
        replay = _seamless(seed=int(first.provenance["seed_entropy"])).generate_joint(100.0, FS, names, [])
        np.testing.assert_array_equal(first.strain["ET2"], replay.strain["ET2"])

    @pytest.mark.parametrize("chunk_samples", [BLOCK_SAMPLES, 379, 3174], ids=["1 block", "0.37 block", "3.1 blocks"])
    def test_stream_chunking_does_not_change_a_single_sample(self, seamless, chunk_samples) -> None:
        """``generate_joint_stream`` with chunks of 1, 0.37 and 3.1 blocks equals the batch, bit for bit."""
        names = list(seamless.detectors)
        total = 4 * BLOCK_SAMPLES + 123
        batch = _seamless().generate_joint(total / FS, FS, names, [], seed=21)
        stream = _seamless().generate_joint_stream(chunk_samples / FS, FS, names, [], seed=21)
        chunks = [next(stream) for _ in range(-(-total // chunk_samples))]
        for name in names:
            joined = np.concatenate([chunk.strain[name] for chunk in chunks])
            np.testing.assert_array_equal(joined[:total], batch.strain[name])

    def test_a_restart_with_a_seed_begins_again_at_sample_zero(self, seamless) -> None:
        """An integer seed restarts the process; ``None`` continues it."""
        names = list(seamless.detectors)
        first = seamless.generate_joint(70.0, FS, names, [], seed=3)
        second = seamless.generate_joint(70.0, FS, names, [])
        restart = seamless.generate_joint(70.0, FS, names, [], seed=3)
        np.testing.assert_array_equal(first.strain["ET1"], restart.strain["ET1"])
        assert not np.array_equal(first.strain["ET1"], second.strain["ET1"])
        whole = _seamless().generate_joint(140.0, FS, names, [], seed=3)
        np.testing.assert_array_equal(np.concatenate([first.strain["ET3"], second.strain["ET3"]]), whole.strain["ET3"])


@pytest.mark.slow
@pytest.mark.integration
class TestDayLong:
    """One day of data at 32 Hz; excluded from the default run (``-m 'not integration'``)."""

    def test_a_day_of_data_matches_the_model_with_windows_off_the_block_grid(self) -> None:
        """Welch estimates over 24 h at 32 Hz, windows of 800 samples (blocks have 2048), within 5 sigma.

        ``K = 3456`` non-overlapping periodic-Hann windows of 25 s: ``sigma_PSD = PSD / sqrt(K)`` (1.7 %) and
        ``sigma_gamma = (1 - |gamma|^2) / sqrt(2 K)`` for each part of the complex coherence. Run with
        ``OMP_NUM_THREADS=2``.
        """
        fs, window_samples = 32.0, 800
        simulator = TwelveTestMassJointSimulator(
            _config(), sampling_frequency=fs, synthesis="seamless", block_duration=64.0, seed=2026
        )
        names = list(simulator.detectors)
        n_samples = 86_400 * 32
        realization = simulator.generate_joint(n_samples / fs, fs, names, [], seed=2026)
        series = np.stack([realization.strain[name] for name in names])

        hann = np.hanning(window_samples + 1)[:-1]
        offset = 777
        n_windows = (n_samples - offset) // window_samples
        index = offset + np.arange(n_windows)[:, None] * window_samples + np.arange(window_samples)[None, :]
        spectra = np.fft.rfft(series[:, index] * hann, axis=-1) * np.sqrt(2.0 / (fs * np.sum(hann**2)))
        estimate = np.einsum("akf,bkf->fab", spectra, np.conj(spectra)) / n_windows
        window_grid = np.fft.rfftfreq(window_samples, 1 / fs)
        model, model_grid = simulator.covariance().matrix, simulator.covariance().frequencies

        assert n_windows == 3455
        for frequency in (2.5, 4.0, 6.0, 9.0, 12.0, 15.0):
            k = int(np.argmin(np.abs(window_grid - frequency)))
            m = int(np.argmin(np.abs(model_grid - window_grid[k])))
            for channel in range(3):
                ratio = estimate[k, channel, channel].real / model[m, channel, channel].real
                assert abs(ratio - 1.0) < 5.0 / np.sqrt(n_windows), (frequency, channel)
            gamma = model[m, 0, 1] / np.sqrt(model[m, 0, 0].real * model[m, 1, 1].real)
            measured = estimate[k, 0, 1] / np.sqrt(estimate[k, 0, 0].real * estimate[k, 1, 1].real)
            sigma = (1.0 - abs(gamma) ** 2) / np.sqrt(2.0 * n_windows)
            assert abs((measured - gamma).real) < 5.0 * sigma, frequency
            assert abs((measured - gamma).imag) < 5.0 * sigma, frequency
