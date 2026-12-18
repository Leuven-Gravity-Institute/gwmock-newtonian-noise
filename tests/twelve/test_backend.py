"""Tests of the ``newtonian_body12`` backend at high sampling rates: high cutoff, band-limited grid, fail fast, cost."""

from __future__ import annotations

import copy
import logging
import re
import warnings

import numpy as np
import pytest
from scipy.signal import welch

from gwmock_newtonian_noise.provenance import JOINT_PROVENANCE_SCHEMA_VERSION, TWELVE_PROVENANCE_SCHEMA_VERSION
from gwmock_newtonian_noise.twelve import TwelveTestMassConfig, compute_twelve_tm_covariance
from gwmock_newtonian_noise.twelve import backend as backend_module
from gwmock_newtonian_noise.twelve.backend import BACKEND_NAME, TwelveTestMassJointSimulator
from gwmock_newtonian_noise.twelve.synthesis import SeamlessSynthesizer, high_frequency_ramp, low_frequency_ramp
from gwmock_newtonian_noise.utils import log as log_module

pytestmark = pytest.mark.unit

FS = 16.0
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
#: A medium slow enough that the quadrature engine cannot converge at a few hundred hertz (illustrative values).
SLOW_MEDIUM = {"c_p": 600.0, "c_s": 300.0, "density": 2700.0}


def _config(**overrides) -> TwelveTestMassConfig:
    return TwelveTestMassConfig.model_validate({**copy.deepcopy(SITE), **overrides})


def _segmented(**kwargs) -> TwelveTestMassJointSimulator:
    kwargs.setdefault("sampling_frequency", FS)
    kwargs.setdefault("segment_duration", 4.0)
    return TwelveTestMassJointSimulator(_config(), seed=5, **kwargs)


def _seamless(**kwargs) -> TwelveTestMassJointSimulator:
    kwargs.setdefault("sampling_frequency", FS)
    return TwelveTestMassJointSimulator(_config(), seed=5, synthesis="seamless", **kwargs)


@pytest.fixture
def engine_calls(monkeypatch) -> list[np.ndarray]:
    """Record the frequency grid of every model evaluation made by the backend."""
    calls: list[np.ndarray] = []

    def spy(config, frequencies):
        calls.append(np.array(frequencies, dtype=float))
        return compute_twelve_tm_covariance(config, frequencies)

    monkeypatch.setattr(backend_module, "compute_twelve_tm_covariance", spy)
    return calls


class TestHighFrequencyRamp:
    """The fade is the mirror image of the low-frequency ramp."""

    def test_values(self) -> None:
        """One up to 1 Hz below the cutoff, ``sin^2`` in between, zero at and above the cutoff."""
        frequencies = np.array([0.0, 8.0, 9.0, 9.25, 9.5, 10.0, 12.0])
        ramp = high_frequency_ramp(frequencies, 10.0)
        expected = np.array([1.0, 1.0, 1.0, np.sin(0.375 * np.pi) ** 2, 0.5, 0.0, 0.0])
        np.testing.assert_allclose(ramp, expected, atol=1e-15)

    def test_mirror_of_the_low_ramp(self) -> None:
        """``high(c - x) == low(c' + x)`` for the same offset ``x`` from the cutoff."""
        offsets = np.linspace(-0.5, 1.5, 41)
        np.testing.assert_allclose(high_frequency_ramp(10.0 - offsets, 10.0), low_frequency_ramp(2.0 + offsets, 2.0))


class TestHighFrequencyCutoff:
    """``covariance()`` with a high cutoff: zero above, PSD times ramp squared in the fade, unchanged below."""

    @pytest.mark.parametrize("make", [_segmented, _seamless], ids=["segmented", "seamless"])
    def test_covariance_is_faded_and_zero_above(self, make) -> None:
        """The matrix with a cutoff is the one without, times the fade squared (all entries).

        Above the cutoff the seamless matrix is the filter's own cross-spectrum, zero up to its round-off.
        """
        cutoff = 6.0
        plain, faded = make().covariance(), make(high_frequency_cutoff=cutoff).covariance()
        frequencies = faded.frequencies
        np.testing.assert_array_equal(frequencies, plain.frequencies)
        scale = np.max(np.abs(plain.matrix))
        assert np.max(np.abs(faded.matrix[frequencies >= cutoff])) <= 1e-25 * scale
        fade = (frequencies > cutoff - 1.0) & (frequencies < cutoff)
        weight = high_frequency_ramp(frequencies, cutoff)[:, None, None] ** 2
        np.testing.assert_allclose(faded.matrix[fade], (plain.matrix * weight)[fade], rtol=1e-9, atol=1e-12 * scale)
        assert np.all(weight[fade] < 1.0)
        below = frequencies <= cutoff - 1.0
        np.testing.assert_allclose(faded.matrix[below], plain.matrix[below], rtol=1e-9, atol=1e-12 * scale)

    def test_segmented_below_the_fade_is_bit_identical(self) -> None:
        """Segmented: no filter round trip, so the bins below the fade are the exact model values."""
        plain, faded = _segmented().covariance(), _segmented(high_frequency_cutoff=6.0).covariance()
        below = plain.frequencies < 5.0
        np.testing.assert_array_equal(faded.matrix[below], plain.matrix[below])

    def test_realizations_follow_the_faded_covariance(self) -> None:
        """A long seamless draw has no power above the cutoff and the model's power below the fade."""
        cutoff = 5.0
        simulator = _seamless(high_frequency_cutoff=cutoff)
        series = simulator.generate_joint(640.0, FS, list(simulator.detectors), [], seed=3).strain["ET1"]
        frequencies, psd = welch(series, fs=FS, nperseg=int(16 * FS))
        target = np.interp(frequencies, simulator.covariance().frequencies, simulator.covariance().matrix[:, 0, 0].real)
        band = (frequencies > 2.5) & (frequencies < cutoff - 1.5)
        ratio = psd[band] / target[band]
        assert abs(np.mean(ratio) - 1.0) < 0.1
        assert np.all(np.abs(ratio - 1.0) < 0.5)
        assert np.max(psd[frequencies > cutoff + 0.5]) < 1e-6 * np.median(psd[band])

    def test_segmented_factor_squares_to_the_faded_matrix(self) -> None:
        """The draws of the segmented process use a factor of the faded matrix, not of the original one."""
        simulator = _segmented(high_frequency_cutoff=6.0)
        factor = simulator._factor
        np.testing.assert_allclose(
            factor @ np.conj(np.swapaxes(factor, -1, -2)),
            simulator.covariance().matrix,
            atol=1e-12 * np.max(np.abs(simulator.covariance().matrix)),
        )

    @pytest.mark.parametrize(
        ("make", "value"),
        [
            (_seamless, float("nan")),
            (_seamless, float("inf")),
            (_seamless, 3.0),  # not more than 2 Hz above the 1 Hz low cutoff
            (_seamless, 8.5),  # above the Nyquist frequency
            (_segmented, 2.0),  # not more than 2 Hz above zero
            (_segmented, -1.0),
        ],
    )
    def test_invalid_values_raise(self, make, value) -> None:
        """Non-finite, too low, above Nyquist or non-numeric values are refused before any evaluation."""
        with pytest.raises(ValueError, match="high_frequency_cutoff"):
            make(high_frequency_cutoff=value)

    @pytest.mark.parametrize("value", [True, "100"])
    def test_non_numeric_values_raise_type_error(self, value) -> None:
        """A boolean or a string is not a frequency."""
        with pytest.raises(TypeError, match="high_frequency_cutoff must be a number"):
            _seamless(high_frequency_cutoff=value)

    def test_nyquist_is_allowed(self) -> None:
        """A cutoff at the Nyquist frequency is valid: only the top hertz is faded."""
        covariance = _segmented(high_frequency_cutoff=FS / 2.0).covariance()
        assert np.all(covariance.matrix[-1] == 0.0)
        assert np.all(np.real(np.diagonal(covariance.matrix[1:-4], axis1=1, axis2=2)) > 0.0)

    def test_recorded_in_provenance_and_metadata(self) -> None:
        """The cutoff is in provenance and metadata; ``None`` without one."""
        for value, recorded in ((None, None), (6, 6.0)):
            simulator = _segmented(high_frequency_cutoff=value)
            realization = simulator.generate_joint(4.0, FS, list(simulator.detectors), [], seed=1)
            assert realization.provenance["high_frequency_cutoff"] == recorded
            assert simulator.metadata[BACKEND_NAME]["high_frequency_cutoff"] == recorded

    def test_schema_version_marks_the_cutoff_field(self) -> None:
        """The twelve-test-mass record carries its own schema version, bumped with the cutoff field."""
        simulator = _segmented()
        provenance = simulator.generate_joint(4.0, FS, list(simulator.detectors), [], seed=1).provenance
        assert provenance["schema_version"] == TWELVE_PROVENANCE_SCHEMA_VERSION == 2
        assert JOINT_PROVENANCE_SCHEMA_VERSION == 1  # the newtonian_rayleigh record is unchanged


class TestBandLimitedEvaluation:
    """The model is evaluated only where the output spectrum is non-zero."""

    @pytest.mark.parametrize(
        ("make", "low", "high", "n_grid_points"),
        [
            (_segmented, 0.0, 6.0, None),
            (_seamless, 1.0, 6.0, None),
            (_seamless, 2.5, None, None),
            (_seamless, 1.0, 6.0, 16),
        ],
        ids=["segmented", "seamless", "seamless-low-only", "seamless-coarse"],
    )
    def test_no_call_outside_the_band(self, engine_calls, make, low, high, n_grid_points) -> None:
        """Every evaluated frequency lies strictly between the cutoffs; none is evaluated twice."""
        kwargs = {"high_frequency_cutoff": high, "n_grid_points": n_grid_points}
        if make is _seamless:
            kwargs["low_frequency_cutoff"] = low
        make(**kwargs)
        evaluated = np.concatenate(engine_calls)
        assert np.all(evaluated > low)
        assert np.all(evaluated < (FS / 2.0 + 1e-9 if high is None else high))
        assert np.unique(evaluated).size == evaluated.size

    def test_top_frequency_first_and_grid_spans_the_band(self, engine_calls) -> None:
        """The first call is the highest band frequency alone; the coarse grid runs from first to last band bin."""
        simulator = _seamless(high_frequency_cutoff=6.0, n_grid_points=16)
        frequencies = simulator.covariance().frequencies
        band = frequencies[(frequencies > 1.0) & (frequencies < 6.0)]
        assert len(engine_calls) == 2
        np.testing.assert_array_equal(engine_calls[0], band[-1:])
        grid = np.concatenate([engine_calls[1], engine_calls[0]])
        np.testing.assert_allclose(grid, np.geomspace(band[0], band[-1], 16), rtol=1e-12)

    def test_exact_grid_is_every_band_bin(self, engine_calls) -> None:
        """Without ``n_grid_points`` the evaluated frequencies are exactly the band bins."""
        simulator = _segmented(high_frequency_cutoff=6.0)
        frequencies = simulator.covariance().frequencies
        band = frequencies[(frequencies > 0.0) & (frequencies < 6.0)]
        np.testing.assert_array_equal(np.sort(np.concatenate(engine_calls)), band)

    def test_coarse_matches_exact_within_tolerance(self) -> None:
        """64 log-spaced points between 1 and 12 Hz reproduce PSD and coherence to 1e-4 (measured: 2e-5)."""
        kwargs = {"sampling_frequency": 32.0, "high_frequency_cutoff": 12.0}
        exact = _seamless(**kwargs).covariance()
        coarse = _seamless(n_grid_points=64, **kwargs).covariance()
        frequencies = exact.frequencies
        band = (frequencies > 2.0) & (frequencies < 11.0)

        def split(matrix):
            diagonal = np.real(np.diagonal(matrix[band], axis1=1, axis2=2))
            return diagonal, matrix[band] / np.sqrt(diagonal[:, :, None] * diagonal[:, None, :])

        psd_exact, coherence_exact = split(exact.matrix)
        psd_coarse, coherence_coarse = split(coarse.matrix)
        assert np.max(np.abs(psd_coarse / psd_exact - 1.0)) < 1e-4
        assert np.max(np.abs(coherence_coarse - coherence_exact)) < 1e-4
        assert np.max(np.abs(coarse.matrix[frequencies >= 12.0])) <= 1e-25 * np.max(np.abs(exact.matrix))

    def test_single_bin_band_is_one_engine_call(self, engine_calls) -> None:
        """A band holding one bin is evaluated once, at that bin, and is the only non-zero row."""
        simulator = _segmented(segment_duration=0.5, high_frequency_cutoff=3.0)
        covariance = simulator.covariance()
        assert len(engine_calls) == 1
        np.testing.assert_array_equal(engine_calls[0], [2.0])
        nonzero = np.flatnonzero(np.any(covariance.matrix != 0.0, axis=(1, 2)))
        np.testing.assert_array_equal(covariance.frequencies[nonzero], [2.0])

    @pytest.mark.parametrize("high", [3.0, 4.0])
    def test_empty_band_raises_naming_the_cutoff(self, engine_calls, high) -> None:
        """A cutoff that leaves no bin of a coarse segment grid in the band is refused before any engine call."""
        with pytest.raises(ValueError, match=r"no frequency bin .*resolution 4 Hz.*high_frequency_cutoff"):
            _segmented(sampling_frequency=64.0, segment_duration=0.25, high_frequency_cutoff=high)
        assert engine_calls == []

    def test_coarse_grid_size_is_recorded(self) -> None:
        """``n_grid_points`` is recorded when it was used: the band has more bins than points."""
        assert _seamless(high_frequency_cutoff=6.0, n_grid_points=16).metadata[BACKEND_NAME]["n_grid_points"] == 16
        assert _segmented(high_frequency_cutoff=6.0, n_grid_points=100).metadata[BACKEND_NAME]["n_grid_points"] is None


class TestDefaultsUnchanged:
    """Without a high cutoff the covariance and the samples are those of an evaluation on every positive bin."""

    def test_segmented_matrix_is_the_full_grid_evaluation(self) -> None:
        """Segmented: the matrix is the model on every positive bin, zero at DC."""
        simulator = _segmented()
        frequencies = simulator.covariance().frequencies
        reference = compute_twelve_tm_covariance(_config(), frequencies[1:]).channel_matrix
        np.testing.assert_array_equal(simulator.covariance().matrix[1:], reference)
        assert np.all(simulator.covariance().matrix[0] == 0.0)

    def test_seamless_matrix_and_samples_are_bit_identical(self) -> None:
        """Seamless: skipping the bins below the low cutoff changes neither the filter nor the samples."""
        simulator = _seamless(low_frequency_cutoff=2.0)
        frequencies = simulator.covariance().frequencies
        full = np.zeros((frequencies.size, 3, 3), dtype=complex)
        full[1:] = compute_twelve_tm_covariance(_config(), frequencies[1:]).channel_matrix
        reference = SeamlessSynthesizer(
            full, block_samples=frequencies.size * 2 - 2, sampling_frequency=FS, low_frequency_cutoff=2.0
        )
        np.testing.assert_array_equal(simulator.covariance().matrix, reference.target_matrix())
        drawn = simulator.generate_joint(64.0, FS, list(simulator.detectors), [], seed=9)
        expected = reference.draw(int(simulator._entropy), 0, int(64 * FS))
        np.testing.assert_array_equal(np.stack([drawn.strain[name] for name in simulator.detectors]), expected)


class TestFailFast:
    """A frequency the engine cannot reach raises at once, with the frequency and the fix."""

    def test_raises_value_error_after_one_call(self, engine_calls) -> None:
        """The top frequency fails first: one engine call, ValueError naming it, the Nyquist frequency and the fix."""
        config = _config(medium=SLOW_MEDIUM)
        with pytest.raises(ValueError, match=r"at 256 Hz \(Nyquist frequency 256 Hz\)") as caught:
            TwelveTestMassJointSimulator(config, sampling_frequency=512.0, segment_duration=0.25)
        assert len(engine_calls) <= 2
        message = str(caught.value)
        assert "high_frequency_cutoff" in message
        assert "nn_high_frequency_cutoff" in message
        assert "max_nodes" not in message
        assert message.endswith(".")
        assert isinstance(caught.value.__cause__, RuntimeError)
        assert "max_nodes" in str(caught.value.__cause__)

    def test_a_cutoff_below_the_failure_works(self) -> None:
        """The same configuration with a cutoff below the failing frequencies builds."""
        config = _config(medium=SLOW_MEDIUM)
        simulator = TwelveTestMassJointSimulator(
            config, sampling_frequency=512.0, segment_duration=0.25, high_frequency_cutoff=60.0
        )
        assert np.all(simulator.covariance().matrix[simulator.covariance().frequencies >= 60.0] == 0.0)

    def test_failure_in_the_lower_band_is_also_a_value_error(self, monkeypatch) -> None:
        """If the engine fails on the lower frequencies only, the error names their range."""
        calls = []

        def failing_below(config, frequencies):
            calls.append(len(frequencies))
            if len(calls) > 1:
                raise RuntimeError("did not converge.")
            return compute_twelve_tm_covariance(config, frequencies)

        monkeypatch.setattr(backend_module, "compute_twelve_tm_covariance", failing_below)
        with pytest.raises(ValueError, match=r"between 0\.25 and 5\.5 Hz"):
            _segmented(high_frequency_cutoff=6.0)


class TestCostWarning:
    """An exact evaluation of many frequencies warns once with the count."""

    def test_warns_once_with_the_count(self, monkeypatch) -> None:
        """Above the threshold: one UserWarning naming the number of evaluations."""
        monkeypatch.setattr(backend_module, "ENGINE_EVALUATION_WARNING_THRESHOLD", 10)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _segmented(high_frequency_cutoff=6.0)
        cost = [w for w in caught if "will be evaluated at" in str(w.message)]
        assert len(cost) == 1
        assert "23 frequencies" in str(cost[0].message)
        assert cost[0].category is UserWarning
        assert cost[0].filename == __file__

    def test_no_warning_with_a_coarse_grid_or_below_the_threshold(self, monkeypatch) -> None:
        """A coarse grid, or a count at the threshold, does not warn."""
        monkeypatch.setattr(backend_module, "ENGINE_EVALUATION_WARNING_THRESHOLD", 10)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _segmented(high_frequency_cutoff=6.0, n_grid_points=8)
            _segmented(high_frequency_cutoff=2.75)  # ten bins, 0.25 to 2.5 Hz: at the threshold


BACKEND_LOGGER = "gwmock_newtonian_noise.twelve.backend"


@pytest.fixture
def slow_clock(monkeypatch) -> None:
    """Make every reading of the progress clock one second later than the previous one."""
    ticks = iter(range(1_000_000))
    monkeypatch.setattr(log_module, "_clock", lambda: float(next(ticks)))


def _messages(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.name == BACKEND_LOGGER]


class TestCovarianceLog:
    """The covariance step logs its size, progress and time, and the pieces change nothing."""

    def test_short_step_logs_start_and_end(self, caplog) -> None:
        """A step of a few hundredths of a second: the start line with count, range and engine, then the end."""
        caplog.set_level(logging.INFO, logger=BACKEND_LOGGER)
        _segmented()
        messages = _messages(caplog)
        assert len(messages) == 2
        assert messages[0] == "newtonian_body12: covariance at 32 frequencies (0.25-8.00 Hz, engine quadrature)"
        assert re.fullmatch(r"newtonian_body12: covariance done in \d+\.\d s", messages[1])

    def test_coarse_grid_start_line(self, caplog) -> None:
        """With ``n_grid_points`` the start line names the grid size and the number of bins it is interpolated to."""
        caplog.set_level(logging.INFO, logger=BACKEND_LOGGER)
        _seamless(high_frequency_cutoff=6.0, n_grid_points=16)
        assert _messages(caplog)[0] == (
            "newtonian_body12: covariance at 16 frequencies (1.02-5.98 Hz, engine quadrature, log-spaced grid "
            "interpolated to 319 bins)"
        )

    @pytest.mark.usefixtures("slow_clock")
    def test_long_step_logs_progress_at_most_every_ten_percent(self, caplog, engine_calls) -> None:
        """A long step: ten pieces after the top frequency, at most nine progress lines with percent and time."""
        caplog.set_level(logging.INFO, logger=BACKEND_LOGGER)
        _segmented(segment_duration=64.0)
        messages = _messages(caplog)
        assert messages[0].startswith("newtonian_body12: covariance at 512 frequencies (0.02-8.00 Hz")
        progress = messages[1:-1]
        assert 1 <= len(progress) <= 9
        assert all(
            re.fullmatch(r"newtonian_body12: covariance \d+ % \(\d+/512 frequencies, \d+\.\d s\)", m) for m in progress
        )
        percents = [int(m.split(" %")[0].rsplit(" ", 1)[1]) for m in progress]
        assert percents == sorted(set(percents))
        assert re.fullmatch(r"newtonian_body12: covariance done in \d+\.\d s", messages[-1])
        assert len(engine_calls) == 1 + 10
        np.testing.assert_array_equal(engine_calls[0], [8.0])

    def test_pieces_are_bit_identical_to_one_call(self, monkeypatch) -> None:
        """Covariance fingerprint and a seeded block are the same as with the lower band in one call."""

        def build():
            return TwelveTestMassJointSimulator(
                _config(), sampling_frequency=FS, synthesis="seamless", block_duration=64.0, seed=3
            )

        pieces = build()
        monkeypatch.setattr(backend_module, "chunk_bounds", lambda total: [(0, total)])
        whole = build()
        assert pieces.covariance().matrix.tobytes() == whole.covariance().matrix.tobytes()
        assert pieces._fingerprint == whole._fingerprint
        first = pieces.generate_joint(128.0, FS, list(pieces.detectors), [], seed=7)
        second = whole.generate_joint(128.0, FS, list(whole.detectors), [], seed=7)
        for name in pieces.detectors:
            assert first.strain[name].tobytes() == second.strain[name].tobytes()

    def test_matrix_equals_a_direct_model_call(self) -> None:
        """The joined pieces equal one direct evaluation of the model on the band."""
        simulator = _segmented(segment_duration=64.0)
        frequencies = simulator.covariance().frequencies
        direct = compute_twelve_tm_covariance(_config(), frequencies[1:]).channel_matrix
        assert simulator.covariance().matrix[1:].tobytes() == direct.tobytes()

    def test_preset_warning_is_issued_once(self, engine_calls) -> None:
        """Every piece warns about the preset; the constructor re-issues it once."""
        config = TwelveTestMassConfig.model_validate({"preset": "simplified_400m", "field": {"spectrum": 1e-12}})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            TwelveTestMassJointSimulator(config, sampling_frequency=FS, segment_duration=64.0)
        assert len(engine_calls) > 2
        provisional = [w for w in caught if "provisional" in str(w.message)]
        assert len(provisional) == 1
        assert provisional[0].filename == __file__

    def test_warning_of_the_lower_pieces_only_is_kept_once(self, monkeypatch) -> None:
        """A warning raised by several lower pieces but not by the top frequency is re-issued once."""

        def warn_below(config, frequencies):
            if frequencies.size > 1:
                warnings.warn("lower band warning.", UserWarning, stacklevel=2)
            return compute_twelve_tm_covariance(config, frequencies)

        monkeypatch.setattr(backend_module, "compute_twelve_tm_covariance", warn_below)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _segmented(segment_duration=64.0)
        assert [str(w.message) for w in caught] == ["lower band warning."]
