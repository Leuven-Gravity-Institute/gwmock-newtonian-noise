"""Inverse-noise combination of a low-frequency and a high-frequency detector stream (pure numpy).

Each interferometer ``k`` has two noise streams that are independent of each other (their cross-spectrum is zero):

* the **low-frequency** (LF) stream, with the one-sided strain PSD

  ``S_LF,k = S_LF_instr,k + C_NN,kk + a_ac^2 S_cav,k``

  made of the instrument noise without the modelled Newtonian noise, the diagonal of the Newtonian-noise channel
  matrix ``C_NN`` (the Newtonian noise correlated between interferometers) and an uncorrelated cavern-acoustic
  term whose *amplitude* is scaled by ``a_ac``, and
* the **high-frequency** (HF) stream, with the PSD ``S_HF,k``.

The two are combined with inverse-noise weights computed per frequency from this run's own spectra,

``w_LF,k = S_HF,k / (S_HF,k + S_LF,k)``,  ``w_HF,k = S_LF,k / (S_HF,k + S_LF,k)``,  ``w_LF + w_HF = 1``,

``d_k = w_HF,k * n_HF,k + w_LF,k * (n_LF_instr,k + n_NN,k + n_ac,k)``, where ``*`` is a zero-phase filter. The
combined channel matrix is then

``C_comb,kk = w_HF,k^2 S_HF,k + w_LF,k^2 S_LF,k``,  ``C_comb,kl = w_LF,k w_LF,l C_NN,kl``  (``k != l``),

because only the Newtonian noise is correlated between interferometers. The weights are real and non-negative, so
the combined matrix is Hermitian positive semidefinite whenever ``C_NN`` is, and the coherence between two
channels is ``coh_kl = w_LF,k w_LF,l C_NN,kl / sqrt(C_comb,kk C_comb,ll)``.

All spectra are one-sided strain PSDs in 1/Hz (cross-spectra in the convention of
:mod:`gwmock_newtonian_noise.covariance`). This module imports nothing but numpy, so the analytic functions can
be used without any simulator.

The time-domain filter :class:`ZeroPhaseCombiner` and :func:`combined_stream` turn the weights into samples. The
output is computed in fixed blocks addressed by absolute sample index, so it does not depend on how the input is
cut into chunks: the same input samples give bit-identical output samples whatever the chunking, and a batch
call equals the concatenation of the chunks of a stream.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from numpy.typing import ArrayLike, NDArray

#: Relative tolerance (to the largest diagonal entry) within which a channel matrix must be Hermitian.
HERMITIAN_RTOL = 1e-8


def _frequency_channels(value: ArrayLike, shape: tuple[int, int], label: str) -> NDArray[np.float64]:
    """Return ``value`` as a finite, non-negative ``(F, n)`` array; an ``(F,)`` array is shared by all channels."""
    array = np.asarray(value, dtype=float)
    if array.ndim == 1 and array.shape == shape[:1]:
        array = np.repeat(array[:, None], shape[1], axis=1)
    if array.shape != shape:
        raise ValueError(f"{label} must have shape {shape} or {shape[:1]}, got {array.shape}.")
    if not np.all(np.isfinite(array)) or np.any(array < 0.0):
        raise ValueError(f"{label} must be finite and non-negative.")
    return array


def lfhf_weights(
    S_LF: ArrayLike,  # noqa: N803 -- the symbol of the spectrum.
    S_HF: ArrayLike,  # noqa: N803
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the inverse-noise weights ``(w_LF, w_HF)`` of the two streams.

    ``w_LF = S_HF / (S_HF + S_LF)`` and ``w_HF = S_LF / (S_HF + S_LF)``: the stream with the lower noise gets the
    larger weight, and ``w_LF + w_HF = 1`` at every frequency. The weights are computed from the spectra of one
    run, so they change with the run's inputs.

    Args:
        S_LF: Total PSD of the LF stream (instrument, Newtonian noise and acoustic term), any shape.
        S_HF: PSD of the HF stream, broadcastable to the shape of ``S_LF``.

    Returns:
        The two weight arrays, in the broadcast shape.

    Raises:
        ValueError: If a PSD is negative or not finite, or both are zero at some frequency.
    """
    low, high = np.broadcast_arrays(np.asarray(S_LF, dtype=float), np.asarray(S_HF, dtype=float))
    if not (np.all(np.isfinite(low)) and np.all(np.isfinite(high))) or np.any(low < 0.0) or np.any(high < 0.0):
        raise ValueError("the PSDs must be finite and non-negative.")
    total = low + high
    if np.any(total <= 0.0):
        raise ValueError("S_LF + S_HF must be positive at every frequency.")
    return high / total, low / total


def lf_total_psd(
    C_NN: ArrayLike,  # noqa: N803
    S_LF_instr: ArrayLike,  # noqa: N803
    S_cav: ArrayLike | None = None,  # noqa: N803
    a_ac: float = 0.0,
) -> NDArray[np.float64]:
    """Return the total LF PSD ``S_LF,k = S_LF_instr,k + C_NN,kk + a_ac^2 S_cav,k``, shape ``(F, n)``.

    Args:
        C_NN: Newtonian-noise channel matrix ``(F, n, n)`` (Hermitian), after any level factor.
        S_LF_instr: Instrument PSD without the modelled Newtonian noise, ``(F, n)`` or ``(F,)``.
        S_cav: Cavern-acoustic PSD, ``(F, n)`` or ``(F,)``, or ``None`` for no cavern term.
        a_ac: Amplitude of the cavern-acoustic term; any finite value ``>= 0`` (it enters squared). Ignored
            without ``S_cav``.

    Returns:
        The total LF PSD.

    Raises:
        ValueError: On a wrong shape, a non-Hermitian ``C_NN``, a negative PSD or a negative ``a_ac``.
    """
    matrix = _channel_matrix(C_NN)
    shape = matrix.shape[:2]
    total = _frequency_channels(S_LF_instr, shape, "S_LF_instr") + np.real(np.diagonal(matrix, axis1=1, axis2=2))
    if S_cav is None:
        return total
    if not (np.isfinite(a_ac) and a_ac >= 0.0):
        raise ValueError(f"a_ac must be finite and non-negative, got {a_ac}.")
    return total + a_ac**2 * _frequency_channels(S_cav, shape, "S_cav")


def _channel_matrix(C_NN: ArrayLike) -> NDArray[np.complex128]:  # noqa: N803
    """Return ``C_NN`` as a validated ``(F, n, n)`` Hermitian complex array."""
    matrix = np.asarray(C_NN, dtype=np.complex128)
    if matrix.ndim != 3 or matrix.shape[1] != matrix.shape[2]:  # noqa: PLR2004 -- (F, n, n)
        raise ValueError(f"C_NN must have shape (F, n, n), got {matrix.shape}.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("C_NN must be finite.")
    scale = float(np.max(np.abs(np.diagonal(matrix, axis1=1, axis2=2)), initial=0.0))
    if not np.allclose(matrix, np.conj(np.swapaxes(matrix, 1, 2)), rtol=0.0, atol=HERMITIAN_RTOL * scale):
        raise ValueError("C_NN must be Hermitian at every frequency.")
    return matrix


def combined_covariance(
    C_NN: ArrayLike,  # noqa: N803
    S_LF_instr: ArrayLike,  # noqa: N803
    S_HF: ArrayLike,  # noqa: N803
    S_cav: ArrayLike | None = None,  # noqa: N803
    a_ac: float = 0.0,
) -> NDArray[np.complex128]:
    """Return the channel matrix ``C_comb(f)`` of the combined stream, analytically (no time series).

    The diagonal is ``w_HF,k^2 S_HF,k + w_LF,k^2 S_LF,k`` and the off-diagonal ``w_LF,k w_LF,l C_NN,kl``: the LF
    and HF streams are uncorrelated, and the instrument and acoustic noises are uncorrelated between channels, so
    only the Newtonian noise correlates them.

    Args:
        C_NN: Newtonian-noise channel matrix ``(F, n, n)`` in 1/Hz, Hermitian, after any level factor.
        S_LF_instr: LF instrument PSD without the modelled Newtonian noise, ``(F, n)`` or ``(F,)``.
        S_HF: HF PSD, ``(F, n)`` or ``(F,)``.
        S_cav: Cavern-acoustic PSD, ``(F, n)`` or ``(F,)``, or ``None``.
        a_ac: Amplitude of the cavern-acoustic term (``>= 0``).

    Returns:
        ``C_comb`` with shape ``(F, n, n)``, Hermitian and positive semidefinite.

    Raises:
        ValueError: On a wrong shape or an invalid value (see :func:`lf_total_psd`, :func:`lfhf_weights`).
    """
    matrix = _channel_matrix(C_NN)
    s_lf = lf_total_psd(matrix, S_LF_instr, S_cav, a_ac)
    s_hf = _frequency_channels(S_HF, matrix.shape[:2], "S_HF")
    w_lf, w_hf = lfhf_weights(s_lf, s_hf)
    combined = w_lf[:, :, None] * matrix * w_lf[:, None, :]
    index = np.arange(matrix.shape[1])
    combined[:, index, index] = w_hf**2 * s_hf + w_lf**2 * s_lf
    return combined


class ZeroPhaseCombiner:
    """Apply the two weights as zero-phase filters and add the streams, in blocks fixed by absolute sample index.

    The weights are given on the ``numpy.fft.rfftfreq(B)`` grid of a block of ``B`` samples. Each weight becomes
    a real, symmetric (zero-phase) FIR filter of ``B`` taps, lags ``-B // 2`` to ``(B - 1) // 2``, so the response
    equals the weight at the grid frequencies (and its band-limited interpolation between them). Output block
    ``b`` is samples ``b B .. (b + 1) B - 1``; it is computed from the input samples
    ``b B - lookback .. (b + 1) B + lookahead - 1`` only, as one circular convolution of length ``2 B``, so its
    value is fixed by those input samples. Input before sample zero is taken as zero: the first ``lookback``
    output samples see a shortened filter, so discard roughly the first half block when estimating spectra.

    Args:
        w_lf: LF weights ``(B // 2 + 1, n)``, real, in ``[0, 1]``.
        w_hf: HF weights, same shape.
        block_samples: The block length ``B`` in samples (at least 2).

    Raises:
        ValueError: If the shapes do not match the block or a weight is not finite.
    """

    def __init__(self, w_lf: ArrayLike, w_hf: ArrayLike, block_samples: int) -> None:
        """Design the filters; see the class docstring."""
        if block_samples < 2:  # noqa: PLR2004 -- a block needs a DC and one more bin.
            raise ValueError(f"block_samples must be at least 2, got {block_samples}.")
        low, high = np.asarray(w_lf, dtype=float), np.asarray(w_hf, dtype=float)
        if low.ndim != 2 or low.shape[0] != block_samples // 2 + 1 or high.shape != low.shape:  # noqa: PLR2004
            raise ValueError(
                f"the weights must have shape ({block_samples // 2 + 1}, n) for a block of {block_samples} samples, "
                f"got {low.shape} and {high.shape}."
            )
        if not (np.all(np.isfinite(low)) and np.all(np.isfinite(high))):
            raise ValueError("the weights must be finite.")
        self._block = int(block_samples)
        self._n_channels = low.shape[1]
        self._lookback = (self._block + 1) // 2
        self._lookahead = self._block // 2
        self._transfer_lf = self._transfer(low)
        self._transfer_hf = self._transfer(high)

    def _transfer(self, weight: NDArray[np.float64]) -> NDArray[np.complex128]:
        """Return the transfer function ``(B + 1, n)`` on the length-``2 B`` grid of the zero-phase filter."""
        taps = np.fft.irfft(weight, n=self._block, axis=0)  # circular layout: lag 0 first, negative lags last
        padded = np.zeros((2 * self._block, self._n_channels))
        padded[: self._lookback] = taps[: self._lookback]
        padded[2 * self._block - self._lookahead :] = taps[self._lookback :]
        return np.fft.rfft(padded, axis=0)

    @property
    def block_samples(self) -> int:
        """Return the block length in samples."""
        return self._block

    @property
    def n_channels(self) -> int:
        """Return the number of channels."""
        return self._n_channels

    @property
    def lookback(self) -> int:
        """Return how many samples before a block its output depends on."""
        return self._lookback

    @property
    def lookahead(self) -> int:
        """Return how many samples after a block its output depends on."""
        return self._lookahead

    def block(self, lf: NDArray[np.float64], hf: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return one output block from the two input segments.

        Args:
            lf: LF input ``(n, 2 B)``: absolute samples ``b B - lookback`` to ``b B - lookback + 2 B - 1``.
            hf: HF input, same shape and samples.

        Returns:
            The output samples ``b B .. (b + 1) B - 1``, shape ``(n, B)``.

        Raises:
            ValueError: If an input does not have shape ``(n, 2 B)``.
        """
        shape = (self._n_channels, 2 * self._block)
        if lf.shape != shape or hf.shape != shape:
            raise ValueError(f"the segments must have shape {shape}, got {lf.shape} and {hf.shape}.")
        spectrum = self._transfer_lf.T * np.fft.rfft(lf, axis=-1) + self._transfer_hf.T * np.fft.rfft(hf, axis=-1)
        full = np.fft.irfft(spectrum, n=2 * self._block, axis=-1)
        return full[:, self._lookback : self._lookback + self._block]


def combined_stream(
    combiner: ZeroPhaseCombiner, pairs: Iterator[tuple[NDArray[np.float64], NDArray[np.float64]]], chunk_samples: int
) -> Iterator[NDArray[np.float64]]:
    """Yield the combined output in chunks of ``chunk_samples``, from a stream of ``(lf, hf)`` input chunks.

    The input chunks have shape ``(n, k)`` and any length ``k``; they are the consecutive samples of the two
    streams from sample zero. The output starts at sample zero and is delayed by nothing (the filter is
    zero-phase): the output chunk ``i`` is built after the input has been read up to the lookahead beyond it.
    The output equals ``combiner`` applied to the whole input, whatever the chunking of input and output.

    Args:
        combiner: The filter pair.
        pairs: Iterator of ``(lf, hf)`` arrays.
        chunk_samples: Samples per output chunk.

    Yields:
        Arrays ``(n, chunk_samples)``; ends if ``pairs`` is exhausted before the lookahead is available.
    """
    size, back = combiner.block_samples, combiner.lookback
    channels = combiner.n_channels
    start = -back  # absolute index of the first buffered input sample
    lf_buffer = np.zeros((channels, back))
    hf_buffer = np.zeros((channels, back))
    ready = np.empty((channels, 0))
    block = 0
    while True:
        while ready.shape[1] < chunk_samples:
            first = block * size - back
            while start + lf_buffer.shape[1] < first + 2 * size:
                try:
                    lf_chunk, hf_chunk = next(pairs)
                except StopIteration:
                    return
                lf_buffer = np.concatenate([lf_buffer, lf_chunk], axis=1)
                hf_buffer = np.concatenate([hf_buffer, hf_chunk], axis=1)
            low = first - start
            ready = np.concatenate(
                [ready, combiner.block(lf_buffer[:, low : low + 2 * size], hf_buffer[:, low : low + 2 * size])], axis=1
            )
            drop = size  # the next block starts one block later
            lf_buffer, hf_buffer = lf_buffer[:, low + drop :], hf_buffer[:, low + drop :]
            start = first + drop
            block += 1
        yield ready[:, :chunk_samples].copy()
        ready = ready[:, chunk_samples:]


def interpolate_psd(
    frequencies: ArrayLike, table_frequencies: ArrayLike, table_values: ArrayLike, label: str = "PSD"
) -> NDArray[np.float64]:
    """Return a tabulated PSD at ``frequencies``, interpolated linearly in ``log f`` and ``log S``.

    Args:
        frequencies: Frequencies in hertz where the PSD is wanted, positive.
        table_frequencies: Strictly increasing, positive table frequencies in hertz (at least two).
        table_values: Strictly positive table values.
        label: Name of the curve in error messages.

    Returns:
        The interpolated PSD.

    Raises:
        ValueError: If the table is invalid, or any requested frequency lies outside the table's range.
    """
    grid = np.asarray(frequencies, dtype=float)
    table_f = np.asarray(table_frequencies, dtype=float)
    table_v = np.asarray(table_values, dtype=float)
    if table_f.ndim != 1 or table_f.shape != table_v.shape or table_f.size < 2:  # noqa: PLR2004
        raise ValueError(f"{label} needs two equally long 1-D columns of at least two rows.")
    if not (np.all(np.isfinite(table_f)) and np.all(np.isfinite(table_v))):
        raise ValueError(f"{label} must be finite.")
    if table_f[0] <= 0.0 or np.any(np.diff(table_f) <= 0.0):
        raise ValueError(f"{label} frequencies must be positive and strictly increasing.")
    if np.any(table_v <= 0.0):
        raise ValueError(f"{label} values must be strictly positive (they are interpolated in the logarithm).")
    if grid.size and (np.min(grid) < table_f[0] or np.max(grid) > table_f[-1] or np.min(grid) <= 0.0):
        raise ValueError(
            f"{label} covers {table_f[0]:g}-{table_f[-1]:g} Hz but {np.min(grid):g}-{np.max(grid):g} Hz is needed."
        )
    return np.exp(np.interp(np.log(grid), np.log(table_f), np.log(table_v)))


__all__ = [
    "ZeroPhaseCombiner",
    "combined_covariance",
    "combined_stream",
    "interpolate_psd",
    "lf_total_psd",
    "lfhf_weights",
]
