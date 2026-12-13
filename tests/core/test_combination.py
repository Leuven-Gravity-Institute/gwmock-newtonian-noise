"""Tests of the LF/HF combination: weights, the analytic channel matrix and the zero-phase block filter."""

from __future__ import annotations

import numpy as np
import pytest

from gwmock_newtonian_noise.combination import (
    ZeroPhaseCombiner,
    combined_covariance,
    combined_stream,
    interpolate_psd,
    lf_total_psd,
    lfhf_weights,
)

pytestmark = pytest.mark.unit


def _hermitian(diagonal: float, off: complex) -> np.ndarray:
    """A 3 x 3 Hermitian matrix with a constant diagonal and ``off`` above it (conjugate below)."""
    matrix = np.full((3, 3), off, dtype=complex)
    matrix = np.triu(matrix, 1)
    return matrix + matrix.conj().T + diagonal * np.eye(3)


class TestWeights:
    """``w_LF = S_HF / (S_HF + S_LF)`` and ``w_HF = S_LF / (S_HF + S_LF)``, checked against numbers worked by hand."""

    def test_hand_values_at_three_frequencies(self) -> None:
        """S_LF = (1, 4, 9) and S_HF = (3, 4, 1) give w_LF = (3/4, 1/2, 1/10), w_HF = (1/4, 1/2, 9/10)."""
        w_lf, w_hf = lfhf_weights([1.0, 4.0, 9.0], [3.0, 4.0, 1.0])
        np.testing.assert_allclose(w_lf, [0.75, 0.5, 0.1], rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(w_hf, [0.25, 0.5, 0.9], rtol=1e-12, atol=0.0)

    def test_weights_sum_to_one_and_favour_the_quieter_stream(self) -> None:
        """Whatever the spectra, the weights add up to one and the lower-noise stream has the larger one."""
        rng = np.random.default_rng(1)
        low, high = rng.uniform(1e-3, 1e3, (2, 50, 3))
        w_lf, w_hf = lfhf_weights(low, high)
        np.testing.assert_allclose(w_lf + w_hf, 1.0, rtol=1e-14, atol=0.0)
        assert np.all((w_lf > w_hf) == (low < high))

    def test_a_silent_stream_gets_all_the_weight_of_the_other(self) -> None:
        """With S_HF = 0 the HF stream has weight zero; with S_LF = 0 it has weight one."""
        w_lf, w_hf = lfhf_weights([2.0, 0.0], [0.0, 2.0])
        np.testing.assert_array_equal(w_lf, [0.0, 1.0])
        np.testing.assert_array_equal(w_hf, [1.0, 0.0])

    @pytest.mark.parametrize(
        ("low", "high"), [([1.0, -1.0], [1.0, 1.0]), ([np.nan, 1.0], [1.0, 1.0]), ([0.0, 1.0], [0.0, 1.0])]
    )
    def test_invalid_spectra_raise(self, low, high) -> None:
        """Negative, non-finite or jointly zero spectra have no weights."""
        with pytest.raises(ValueError, match=r"PSD|positive"):
            lfhf_weights(low, high)


class TestTotalLowFrequencyPsd:
    """``S_LF,k = S_LF_instr,k + C_NN,kk + a_ac^2 S_cav,k``."""

    def test_hand_values(self) -> None:
        """Two frequencies, two channels: the three terms add as written, the acoustic one with ``a_ac`` squared."""
        c_nn = np.array([np.diag([1.0, 2.0]), np.diag([0.5, 1.5])]).astype(complex)
        c_nn[:, 0, 1] = 0.3 + 0.1j
        c_nn[:, 1, 0] = 0.3 - 0.1j
        instrument = [[10.0, 20.0], [30.0, 40.0]]
        cavern = [[1.0, 2.0], [3.0, 4.0]]
        total = lf_total_psd(c_nn, instrument, cavern, 3.0)
        np.testing.assert_allclose(total, [[10 + 1 + 9, 20 + 2 + 18], [30 + 0.5 + 27, 40 + 1.5 + 36]], rtol=1e-12)

    def test_shared_one_dimensional_curves_apply_to_every_channel(self) -> None:
        """An ``(F,)`` curve is the same for all channels."""
        c_nn = np.zeros((2, 3, 3), dtype=complex)
        total = lf_total_psd(c_nn, [1.0, 2.0], [5.0, 6.0], 2.0)
        np.testing.assert_allclose(total, np.array([[21.0] * 3, [26.0] * 3]), rtol=1e-12)

    def test_no_cavern_term_ignores_a_ac(self) -> None:
        """Without ``S_cav`` the acoustic amplitude has nothing to scale."""
        c_nn = np.zeros((2, 3, 3), dtype=complex)
        np.testing.assert_array_equal(lf_total_psd(c_nn, [1.0, 2.0], None, 9.0), lf_total_psd(c_nn, [1.0, 2.0]))

    @pytest.mark.parametrize("a_ac", [-1.0, np.nan, np.inf])
    def test_invalid_amplitude_raises(self, a_ac) -> None:
        """``a_ac`` is a finite number ``>= 0``."""
        with pytest.raises(ValueError, match="a_ac"):
            lf_total_psd(np.zeros((2, 3, 3), dtype=complex), [1.0, 2.0], [1.0, 1.0], a_ac)


class TestCombinedCovariance:
    """The analytic channel matrix: diagonal ``w_HF^2 S_HF + w_LF^2 S_LF``, off-diagonal ``w_LF,k w_LF,l C_NN,kl``."""

    @pytest.fixture
    def inputs(self):
        """Three frequencies with the spectra worked by hand below (same for the three channels)."""
        c_nn = np.array([_hermitian(1.0, 0.4 + 0.2j), _hermitian(2.0, -0.6 + 0.1j), _hermitian(1.5, 0.3 - 0.5j)])
        return {
            "C_NN": c_nn,
            "S_LF_instr": [1.0, 2.0, 0.5],
            "S_HF": [2.0, 7.0, 40.0],
            "S_cav": [5.0, 1.0, 2.0],
            "a_ac": 0.0,
        }

    def test_hand_values_without_acoustic_term(self, inputs) -> None:
        """a_ac = 0: S_LF = (2, 4, 2), S_HF = (2, 7, 40) give w_LF = (1/2, 7/11, 20/21) and the diagonal below."""
        result = combined_covariance(**inputs)
        w_lf = np.array([0.5, 7.0 / 11.0, 40.0 / 42.0])
        w_hf = 1.0 - w_lf
        # f1: 0.25 * 2 + 0.25 * 2 = 1;  f2: (4/11)^2 * 7 + (7/11)^2 * 4;  f3: (2/42)^2 * 40 + (40/42)^2 * 2.
        expected_diagonal = [1.0, (16.0 * 7.0 + 49.0 * 4.0) / 121.0, (4.0 * 40.0 + 1600.0 * 2.0) / 1764.0]
        np.testing.assert_allclose(w_hf, [0.5, 4.0 / 11.0, 2.0 / 42.0], rtol=1e-12)
        for index in range(3):
            np.testing.assert_allclose(np.diagonal(result[index]).real, expected_diagonal[index], rtol=1e-12)
            np.testing.assert_allclose(np.diagonal(result[index]).imag, 0.0, atol=1e-15)
        # Off-diagonal: w_LF^2 times the Newtonian-noise entry, e.g. 0.25 (0.4 + 0.2j) at the first frequency.
        np.testing.assert_allclose(result[0, 0, 1], 0.25 * (0.4 + 0.2j), rtol=1e-12)
        np.testing.assert_allclose(result[1, 1, 0], (49.0 / 121.0) * (-0.6 - 0.1j), rtol=1e-12)
        np.testing.assert_allclose(result[2, 2, 0], (1600.0 / 1764.0) * (0.3 + 0.5j), rtol=1e-12)

    def test_hand_values_with_acoustic_term(self, inputs) -> None:
        """a_ac = 3 adds 9 S_cav = (45, 9, 18) to S_LF: S_LF = (47, 13, 20), so w_LF = (2/49, 7/20, 40/60)."""
        result = combined_covariance(**{**inputs, "a_ac": 3.0})
        w_lf = np.array([2.0 / 49.0, 7.0 / 20.0, 2.0 / 3.0])
        w_hf = np.array([47.0 / 49.0, 13.0 / 20.0, 1.0 / 3.0])
        expected = w_hf**2 * np.array([2.0, 7.0, 40.0]) + w_lf**2 * np.array([47.0, 13.0, 20.0])
        # Worked by hand: (47/49)^2 2 + (2/49)^2 47 = 4418/2401 + 188/2401; the others likewise.
        np.testing.assert_allclose(expected[0], (4418.0 + 188.0) / 2401.0, rtol=1e-12)
        np.testing.assert_allclose(expected[1], 0.4225 * 7.0 + 0.1225 * 13.0, rtol=1e-12)
        np.testing.assert_allclose(expected[2], (40.0 / 9.0) + (4.0 / 9.0) * 20.0, rtol=1e-12)
        for index in range(3):
            np.testing.assert_allclose(np.diagonal(result[index]).real, expected[index], rtol=1e-12)
        np.testing.assert_allclose(result[1, 0, 2], 0.1225 * (-0.6 + 0.1j), rtol=1e-12)

    def test_a_ac_zero_equals_no_cavern_term(self, inputs) -> None:
        """A cavern curve with a_ac = 0 changes nothing, to the last bit."""
        without = combined_covariance(inputs["C_NN"], inputs["S_LF_instr"], inputs["S_HF"])
        np.testing.assert_array_equal(combined_covariance(**inputs), without)

    def test_hermitian_and_positive_semidefinite(self, inputs) -> None:
        """The matrix is Hermitian and has no negative eigenvalue (the weights are real and non-negative)."""
        result = combined_covariance(**{**inputs, "a_ac": 2.0})
        np.testing.assert_allclose(result, np.conj(np.swapaxes(result, 1, 2)), rtol=0.0, atol=1e-15)
        assert np.min(np.linalg.eigvalsh(result)) >= -1e-12 * np.max(np.abs(result))

    def test_unequal_channels_use_their_own_spectra(self) -> None:
        """Per-channel curves enter channel by channel: two channels, one frequency, worked by hand."""
        c_nn = np.array([[[1.0, 0.5], [0.5, 3.0]]], dtype=complex)
        result = combined_covariance(c_nn, [[1.0, 1.0]], [[3.0, 9.0]])
        # S_LF = (2, 4), S_HF = (3, 9): w_LF = (3/5, 9/13), w_HF = (2/5, 4/13).
        np.testing.assert_allclose(result[0, 0, 0], (4.0 / 25.0) * 3.0 + (9.0 / 25.0) * 2.0, rtol=1e-12)
        np.testing.assert_allclose(result[0, 1, 1], (16.0 / 169.0) * 9.0 + (81.0 / 169.0) * 4.0, rtol=1e-12)
        np.testing.assert_allclose(result[0, 0, 1], (3.0 / 5.0) * (9.0 / 13.0) * 0.5, rtol=1e-12)

    def test_coherence_identity(self, inputs) -> None:
        """``coh_kl = w_LF,k w_LF,l C_NN,kl / sqrt(S_comb,k S_comb,l)``, with the weights from the spectra alone."""
        arguments = {**inputs, "a_ac": 1.5}
        result = combined_covariance(**arguments)
        s_lf = lf_total_psd(arguments["C_NN"], arguments["S_LF_instr"], arguments["S_cav"], 1.5)
        w_lf, w_hf = lfhf_weights(s_lf, np.repeat(np.array(arguments["S_HF"])[:, None], 3, axis=1))
        s_comb = w_hf**2 * np.array(arguments["S_HF"])[:, None] + w_lf**2 * s_lf
        for k, m in ((0, 1), (0, 2), (1, 2)):
            coherence = result[:, k, m] / np.sqrt(result[:, k, k].real * result[:, m, m].real)
            identity = w_lf[:, k] * w_lf[:, m] * arguments["C_NN"][:, k, m] / np.sqrt(s_comb[:, k] * s_comb[:, m])
            np.testing.assert_allclose(coherence, identity, rtol=1e-12)
        assert np.all(np.abs(coherence) <= 1.0)

    def test_combination_never_exceeds_the_better_stream(self, inputs) -> None:
        """The combined PSD is below the smaller of S_LF and S_HF (the point of the inverse-noise weights)."""
        result = combined_covariance(**{**inputs, "a_ac": 1.0})
        s_lf = lf_total_psd(inputs["C_NN"], inputs["S_LF_instr"], inputs["S_cav"], 1.0)[:, 0]
        bound = np.minimum(s_lf, inputs["S_HF"])
        assert np.all(np.diagonal(result, axis1=1, axis2=2).real[:, 0] < bound)

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"C_NN": np.zeros((3, 3))}, "shape"),
            ({"C_NN": np.full((3, 3, 3), np.nan)}, "finite"),
            ({"S_HF": [1.0, 2.0]}, "S_HF"),
            ({"S_LF_instr": [1.0, -2.0, 1.0]}, "non-negative"),
            ({"S_cav": [[1.0] * 3] * 4}, "S_cav"),
        ],
    )
    def test_invalid_inputs_raise(self, inputs, change, message) -> None:
        """A wrong shape or an invalid value is refused with the name of the argument."""
        with pytest.raises(ValueError, match=message):
            combined_covariance(**{**inputs, **change})

    def test_non_hermitian_matrix_raises(self, inputs) -> None:
        """A transposed (not conjugated) off-diagonal entry is caught."""
        broken = inputs["C_NN"].copy()
        broken[0, 0, 1] = 0.4 + 0.2j
        broken[0, 1, 0] = 0.4 + 0.2j
        with pytest.raises(ValueError, match="Hermitian"):
            combined_covariance(**{**inputs, "C_NN": broken})


class TestInterpolation:
    """Curves are interpolated log-log and must cover the requested range."""

    def test_a_power_law_is_reproduced_exactly(self) -> None:
        """Log-log interpolation of ``S = f^-2`` between two knots is exact."""
        result = interpolate_psd([1.5, 2.0, 7.3], [1.0, 10.0], [1.0, 1e-2])
        np.testing.assert_allclose(result, np.array([1.5, 2.0, 7.3]) ** -2.0, rtol=1e-12)

    def test_the_table_knots_are_returned(self) -> None:
        """At a knot the value is the table value; the end points are inside the range."""
        np.testing.assert_allclose(
            interpolate_psd([2.0, 8.0], [2.0, 4.0, 8.0], [5.0, 1.0, 3.0]), [5.0, 3.0], rtol=1e-12
        )

    @pytest.mark.parametrize("frequencies", [[0.5], [11.0], [1.0, 20.0]])
    def test_out_of_range_frequencies_raise(self, frequencies) -> None:
        """No extrapolation: a frequency outside the table is an error naming the range."""
        with pytest.raises(ValueError, match="covers 1-10 Hz"):
            interpolate_psd(frequencies, [1.0, 10.0], [1.0, 2.0], "curve")

    @pytest.mark.parametrize(
        ("table_f", "table_v", "message"),
        [
            ([1.0, 1.0], [1.0, 2.0], "increasing"),
            ([2.0, 1.0], [1.0, 2.0], "increasing"),
            ([0.0, 1.0], [1.0, 2.0], "positive"),
            ([1.0, 2.0], [1.0, 0.0], "strictly positive"),
            ([1.0, 2.0], [1.0, np.nan], "finite"),
            ([1.0], [1.0], "two"),
            ([1.0, 2.0], [1.0, 2.0, 3.0], "two"),
        ],
    )
    def test_invalid_tables_raise(self, table_f, table_v, message) -> None:
        """Unsorted, non-positive, non-finite or too short tables are refused."""
        with pytest.raises(ValueError, match=message):
            interpolate_psd([1.0], table_f, table_v)


def _reference_filter(weight: np.ndarray, signal: np.ndarray, block: int) -> np.ndarray:
    """Zero-phase FIR of ``block`` taps by direct convolution; ``signal`` is ``(n,)`` and zero before sample 0.

    The taps are the inverse transform of ``weight`` on the ``rfftfreq(block)`` grid, lags ``-(block // 2)`` to
    ``(block - 1) // 2``.
    """
    taps = np.fft.irfft(weight, n=block)  # taps[m] is the weight of lag m; negative lags wrap around
    lags = np.arange(-(block // 2), (block + 1) // 2)
    output = np.zeros(signal.size)
    for lag in lags:
        shifted = np.zeros(signal.size)
        if lag >= 0:
            shifted[lag:] = signal[: signal.size - lag]
        else:
            shifted[: signal.size + lag] = signal[-lag:]
        output += taps[lag % block] * shifted
    return output


class TestZeroPhaseCombiner:
    """The block filter reproduces direct convolution and is independent of the chunking."""

    @staticmethod
    def _weights(block: int, channels: int = 2) -> tuple[np.ndarray, np.ndarray]:
        grid = np.fft.rfftfreq(block)
        low = 0.5 + 0.4 * np.cos(2 * np.pi * grid)[:, None] * np.linspace(1.0, 0.5, channels)[None, :]
        return low, 1.0 - low

    @pytest.mark.parametrize("block", [16, 17])
    def test_matches_direct_convolution(self, block) -> None:
        """Even and odd blocks: the stream equals the sum of two directly convolved zero-phase filters."""
        rng = np.random.default_rng(3)
        w_lf, w_hf = self._weights(block)
        n = 5 * block + 3
        lf, hf = rng.standard_normal((2, 2, n))
        combiner = ZeroPhaseCombiner(w_lf, w_hf, block)
        source = iter(
            [(lf[:, :20], hf[:, :20]), (lf[:, 20:], hf[:, 20:])] + [(np.zeros((2, 64)), np.zeros((2, 64)))] * 3
        )
        got = np.concatenate([next(stream) for stream in [combined_stream(combiner, source, n)]], axis=1)
        for channel in range(2):
            expected = _reference_filter(w_lf[:, channel], lf[channel], block) + _reference_filter(
                w_hf[:, channel], hf[channel], block
            )
            # The reference sees zeros after the data, and so does the stream (the padding above).
            np.testing.assert_allclose(got[channel], expected, rtol=0.0, atol=1e-12)

    def test_chunking_does_not_change_a_single_bit(self) -> None:
        """Any input and output chunking gives the same output samples."""
        block = 24
        rng = np.random.default_rng(4)
        w_lf, w_hf = self._weights(block, 3)
        lf, hf = rng.standard_normal((2, 3, 400))
        combiner = ZeroPhaseCombiner(w_lf, w_hf, block)

        def run(in_chunk: int, out_chunk: int) -> np.ndarray:
            source = ((lf[:, i : i + in_chunk], hf[:, i : i + in_chunk]) for i in range(0, 400, in_chunk))
            stream = combined_stream(combiner, source, out_chunk)
            return np.concatenate([next(stream) for _ in range(300 // out_chunk)], axis=1)

        reference = run(400, 300)
        for in_chunk, out_chunk in ((7, 100), (50, 60), (24, 30), (400, 12)):
            np.testing.assert_array_equal(
                run(in_chunk, out_chunk)[:, :300], reference[:, : (300 // out_chunk) * out_chunk]
            )

    def test_identity_and_pure_hf_weights(self) -> None:
        """Weights (1, 0) pass the LF input, (0, 1) the HF input, (1/2, 1/2) their mean, to round-off."""
        block = 20
        rng = np.random.default_rng(5)
        lf, hf = rng.standard_normal((2, 2, 100))
        ones, zeros = np.ones((block // 2 + 1, 2)), np.zeros((block // 2 + 1, 2))
        for w_lf, w_hf, expected in ((ones, zeros, lf), (zeros, ones, hf), (ones / 2, ones / 2, (lf + hf) / 2)):
            stream = combined_stream(ZeroPhaseCombiner(w_lf, w_hf, block), iter([(lf, hf), (lf, hf)]), 100)
            np.testing.assert_allclose(next(stream), expected, rtol=0.0, atol=1e-13)

    def test_a_smooth_weight_has_no_delay(self) -> None:
        """A low-pass weight leaves an in-band sinusoid in phase: the filter is zero-phase, not causal."""
        block = 128
        low_pass = (1.0 / (1.0 + (np.fft.rfftfreq(block) / 0.25) ** 8))[:, None]
        n = 4 * block
        signal = np.sin(2 * np.pi * 0.05 * np.arange(n))[None, :]
        stream = combined_stream(
            ZeroPhaseCombiner(low_pass, 0.0 * low_pass, block), iter([(signal, 0.0 * signal)] * 3), n
        )
        output = next(stream)
        np.testing.assert_allclose(output[:, block:-block], signal[:, block:-block], rtol=0.0, atol=1e-3)

    def test_stream_ends_when_the_input_does(self) -> None:
        """A finite input that cannot supply the lookahead ends the output stream instead of raising."""
        block = 16
        w_lf, w_hf = self._weights(block, 1)
        data = np.ones((1, 8))
        stream = combined_stream(ZeroPhaseCombiner(w_lf, w_hf, block), iter([(data, data)]), 16)
        assert list(stream) == []

    def test_properties_and_lookaround(self) -> None:
        """The reach is half a block each way; odd blocks look one sample further back."""
        for block, back, ahead in ((16, 8, 8), (17, 9, 8)):
            combiner = ZeroPhaseCombiner(*self._weights(block), block)
            assert (combiner.block_samples, combiner.n_channels) == (block, 2)
            assert (combiner.lookback, combiner.lookahead) == (back, ahead)
            assert back + ahead == block

    @pytest.mark.parametrize(
        "change",
        [
            {"block": 1},
            {"w_lf": np.ones((5, 2))},
            {"w_hf": np.ones((9, 3))},
            {"w_lf": np.full((9, 2), np.nan)},
        ],
    )
    def test_invalid_construction_raises(self, change) -> None:
        """A block shorter than two samples, mismatched shapes or non-finite weights are refused."""
        arguments = {"w_lf": np.ones((9, 2)), "w_hf": np.zeros((9, 2)), "block": 16, **change}
        with pytest.raises(ValueError, match=r"block|weights"):
            ZeroPhaseCombiner(arguments["w_lf"], arguments["w_hf"], arguments["block"])

    def test_block_rejects_a_wrong_segment(self) -> None:
        """A segment that is not ``(n, 2 B)`` is refused."""
        combiner = ZeroPhaseCombiner(*self._weights(16), 16)
        with pytest.raises(ValueError, match="segments"):
            combiner.block(np.zeros((2, 31)), np.zeros((2, 32)))
