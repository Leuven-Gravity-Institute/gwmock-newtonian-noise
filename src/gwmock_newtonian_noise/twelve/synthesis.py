"""Seamless synthesis of correlated Gaussian series from a channel covariance ``C(f)``.

A spectral draw is periodic in its own length, so independent draws laid end to end (the ``"segmented"``
process of :mod:`gwmock_newtonian_noise._segments`) have a join at every boundary, and a crossfade of such
draws is not stationary either: inside the overlap the covariance of two samples a lag ``tau`` apart is
``cos(pi tau / 2 L) R(tau)`` instead of ``R(tau)``. This module instead filters white noise,

``x[n] = sum_{m=0}^{M-1} h[m] w[n + M - 1 - m]``,

with ``w`` white Gaussian noise and ``h`` a real ``M``-tap matrix filter. ``x`` is then exactly one stationary
Gaussian process: nothing depends on the position relative to a block boundary.

* The white noise is cut into blocks of ``B = M`` samples; block ``j`` comes from the PCG64 stream of
  ``segment_seed_sequence(entropy, j)``. Output block ``b`` (samples ``b B .. (b + 1) B - 1``) uses white
  blocks ``b`` and ``b + 1`` only, evaluated as one FFT convolution of length ``2 B``. Any sample is therefore
  fixed by ``(entropy, absolute sample index)``: a window can be drawn without drawing what precedes it, and
  any chunking of a stream is bit-identical to the batch.
* The transfer function is the Hermitian square root of the channel matrix,
  ``S(f) = sqrt(fs / 2) C^{1/2}(f)``, so ``S S^H = (fs / 2) C`` and the one-sided cross-spectrum of ``x`` is
  ``C`` (the package-wide convention of :mod:`gwmock_newtonian_noise.covariance`). The Hermitian root, unlike a
  Cholesky or eigenvector factor, is as smooth in ``f`` as ``C`` is, so its impulse response is compact enough
  to keep ``M`` taps without a visible truncation. Negative eigenvalues (round-off, interpolation) are set to
  zero.
* The filter is defined on the ``rfftfreq(B)`` grid, so the frequency resolution is ``fs / B``: ``C`` is
  reproduced exactly at those frequencies, and between them as the (band-limited) interpolation implied by a
  ``B``-tap filter (the bias is the difference between ``C`` and that interpolation, nil where ``C`` varies
  slowly on the scale ``fs / B``). For the smooth twelve-test-mass spectra tested the interpolation error is
  below ``1e-4`` of the PSD and ``1e-6`` of the complex coherence between grid frequencies, away from the first
  0.1 Hz above ``low_frequency_cutoff``; structure narrower than ``fs / B`` (a spectral line) would be smoothed.
* Below ``low_frequency_cutoff`` the spectrum is zero; above it the amplitude rises as ``sin^2`` over
  :data:`LOW_FREQUENCY_TAPER_WIDTH` (1 Hz), so the PSD is multiplied by that factor squared in
  ``[low_frequency_cutoff, low_frequency_cutoff + 1 Hz]``. The filter's frequency response is smooth because of the ramp; a hard
  edge would ring over the whole block. Take ``low_frequency_cutoff`` at least 1 Hz below the band of interest.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from gwmock_newtonian_noise.rng import create_generator, segment_seed_sequence

#: Shortest block (and filter) in seconds: a frequency resolution of ``1/64`` Hz or finer.
MIN_BLOCK_DURATION = 64.0
#: Width in hertz of the amplitude ramp above ``low_frequency_cutoff``.
LOW_FREQUENCY_TAPER_WIDTH = 1.0
#: Width in hertz of the amplitude fade below a ``high_frequency_cutoff``.
HIGH_FREQUENCY_TAPER_WIDTH = 1.0


def hermitian_square_root(matrix: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """Return ``V sqrt(max(Lambda, 0)) V^H`` for each Hermitian slice of ``matrix`` (shape ``(..., n, n)``).

    The matrix is symmetrised first, so a slice that is Hermitian up to round-off is accepted; the result
    squares back to the positive-semidefinite part of the input.
    """
    hermitian = 0.5 * (matrix + np.conj(np.swapaxes(matrix, -1, -2)))
    eigenvalues, vectors = np.linalg.eigh(hermitian)
    root = np.sqrt(np.clip(eigenvalues, 0.0, None))
    return (vectors * root[..., None, :]) @ np.conj(np.swapaxes(vectors, -1, -2))


def low_frequency_ramp(frequencies: NDArray[np.float64], low_frequency_cutoff: float) -> NDArray[np.float64]:
    """Return the amplitude factor: 0 below ``low_frequency_cutoff``, ``sin^2`` up to ``low_frequency_cutoff + 1 Hz``, then 1."""
    position = np.clip((frequencies - low_frequency_cutoff) / LOW_FREQUENCY_TAPER_WIDTH, 0.0, 1.0)
    return np.sin(0.5 * np.pi * position) ** 2


def high_frequency_ramp(frequencies: NDArray[np.float64], high_frequency_cutoff: float) -> NDArray[np.float64]:
    """Return the amplitude factor: 1 up to ``high_frequency_cutoff - 1 Hz``, ``sin^2`` down to 0 at the cutoff, then 0.

    The mirror image of :func:`low_frequency_ramp`; the PSD is multiplied by the factor squared.
    """
    position = np.clip((high_frequency_cutoff - frequencies) / HIGH_FREQUENCY_TAPER_WIDTH, 0.0, 1.0)
    return np.sin(0.5 * np.pi * position) ** 2


def channel_matrix_filter(
    matrix: NDArray[np.complex128],
    *,
    block_samples: int,
    sampling_frequency: float,
    low_frequency_cutoff: float,
) -> NDArray[np.float64]:
    """Return the real matrix filter ``(n, n, B)`` whose cross-spectrum is ``matrix`` above ``low_frequency_cutoff``.

    Args:
        matrix: One-sided cross-spectral matrix ``(F, n, n)`` on the ``rfftfreq(B, 1 / fs)`` grid; the DC row
            is ignored (set to zero) and only the real part is used at the Nyquist bin of an even ``B``, where
            the Fourier coefficient is real.
        block_samples: Number of samples ``B`` of the block, hence of taps.
        sampling_frequency: Sampling frequency in hertz.
        low_frequency_cutoff: Frequency in hertz below which the spectrum is zero.

    Returns:
        The taps ``h[a, b, m]``, delayed by ``B // 2`` samples so that they are causal (a common delay does
        not change the cross-spectrum).
    """
    frequencies = np.fft.rfftfreq(block_samples, d=1.0 / sampling_frequency)
    values = np.array(matrix, dtype=np.complex128)
    values[0] = 0.0
    if block_samples % 2 == 0:
        values[-1] = values[-1].real
    root = (
        hermitian_square_root(values)
        * (np.sqrt(0.5 * sampling_frequency) * low_frequency_ramp(frequencies, low_frequency_cutoff))[:, None, None]
    )
    taps = np.fft.irfft(np.moveaxis(root, 0, -1), n=block_samples, axis=-1)
    return np.roll(taps, block_samples // 2, axis=-1)


class SeamlessSynthesizer:
    """Draw a stationary multichannel Gaussian process from ``C(f)``, addressed by absolute sample index.

    Args:
        matrix: One-sided cross-spectral matrix ``(B // 2 + 1, n, n)`` on the ``rfftfreq(B, 1 / fs)`` grid, in
            ``unit^2 / Hz``.
        block_samples: Block length ``B`` in samples; at least ``64 fs`` (a resolution of ``1/64`` Hz or finer).
        sampling_frequency: Sampling frequency in hertz.
        low_frequency_cutoff: Frequency in hertz below which the spectrum is zero (see the module docstring).

    Raises:
        ValueError: If the block is shorter than 64 s or the matrix does not match the grid.
    """

    def __init__(
        self,
        matrix: NDArray[np.complex128],
        *,
        block_samples: int,
        sampling_frequency: float,
        low_frequency_cutoff: float,
    ) -> None:
        """Build the filter; see the class docstring for the arguments."""
        if block_samples < MIN_BLOCK_DURATION * sampling_frequency - 1e-9:
            raise ValueError(
                f"the block must last at least {MIN_BLOCK_DURATION:g} s, got {block_samples / sampling_frequency:g} s."
            )
        if matrix.ndim != 3 or matrix.shape[1] != matrix.shape[2] or matrix.shape[0] != block_samples // 2 + 1:  # noqa: PLR2004
            raise ValueError(
                f"matrix must have shape ({block_samples // 2 + 1}, n, n) for a block of {block_samples} samples, "
                f"got {matrix.shape}."
            )
        self._block = block_samples
        self._n_channels = matrix.shape[1]
        self._sampling_frequency = float(sampling_frequency)
        self._low_frequency_cutoff = float(low_frequency_cutoff)
        taps = channel_matrix_filter(
            matrix,
            block_samples=block_samples,
            sampling_frequency=sampling_frequency,
            low_frequency_cutoff=low_frequency_cutoff,
        )
        grid = np.fft.rfft(taps, axis=-1)
        self._target = 2.0 / sampling_frequency * np.einsum("abf,cbf->fac", grid, np.conj(grid))
        # Zero-padded to the convolution length 2 B; the transfer function on that grid, (F2, n, n).
        self._transfer = np.moveaxis(np.fft.rfft(taps, n=2 * block_samples, axis=-1), -1, 0)
        self._white_cache: dict[tuple[int, int], NDArray[np.float64]] = {}

    @property
    def block_samples(self) -> int:
        """Return the block length in samples."""
        return self._block

    @property
    def frequency_resolution(self) -> float:
        """Return the frequency resolution ``fs / B`` of the filter in hertz."""
        return self._sampling_frequency / self._block

    @property
    def low_frequency_cutoff(self) -> float:
        """Return the frequency in hertz below which the spectrum is zero."""
        return self._low_frequency_cutoff

    def target_matrix(self) -> NDArray[np.complex128]:
        """Return the cross-spectrum ``(B // 2 + 1, n, n)`` the process has on the filter's own grid.

        That is the input matrix times the low-cutoff ramp squared, with zero DC row: what a long periodogram
        of the output converges to at the grid frequencies.
        """
        return self._target.copy()

    def _white(self, entropy: int, index: int) -> NDArray[np.float64]:
        """Return white block ``index``, ``(n, B)`` standard normal, from its own stream (two are cached)."""
        key = (entropy, index)
        cached = self._white_cache.get(key)
        if cached is None:
            rng = create_generator(segment_seed_sequence(entropy, index))
            cached = rng.standard_normal((self._n_channels, self._block))
            if len(self._white_cache) >= 2:  # noqa: PLR2004 -- the previous block is all the next block reuses.
                self._white_cache.pop(next(iter(self._white_cache)))
            self._white_cache[key] = cached
        return cached

    def block(self, entropy: int, index: int) -> NDArray[np.float64]:
        """Return output block ``index``, ``(n, B)``: samples ``index B .. (index + 1) B - 1``."""
        white = np.concatenate([self._white(entropy, index), self._white(entropy, index + 1)], axis=-1)
        spectrum = np.einsum("fab,bf->af", self._transfer, np.fft.rfft(white, axis=-1))
        full = np.fft.irfft(spectrum, n=2 * self._block, axis=-1)
        # Circular convolution of 2 B samples with B taps: entries B - 1 .. 2 B - 2 are the linear convolution.
        return full[:, self._block - 1 : 2 * self._block - 1]

    def draw(self, entropy: int, start: int, n_samples: int) -> NDArray[np.float64]:
        """Return samples ``start .. start + n_samples - 1``, ``(n, n_samples)``."""
        output = np.empty((self._n_channels, n_samples), dtype=float)
        filled = 0
        while filled < n_samples:
            index, offset = divmod(start + filled, self._block)
            take = min(self._block - offset, n_samples - filled)
            output[:, filled : filled + take] = self.block(entropy, index)[:, offset : offset + take]
            filled += take
        return output


__all__ = [
    "HIGH_FREQUENCY_TAPER_WIDTH",
    "LOW_FREQUENCY_TAPER_WIDTH",
    "MIN_BLOCK_DURATION",
    "SeamlessSynthesizer",
    "channel_matrix_filter",
    "hermitian_square_root",
    "high_frequency_ramp",
    "low_frequency_ramp",
]
