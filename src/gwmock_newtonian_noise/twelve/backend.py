"""Strain-only joint backend ``newtonian_body12`` for the public ``gwmock_noise`` protocol.

:class:`TwelveTestMassJointSimulator` serves the twelve-test-mass covariance of
:func:`~gwmock_newtonian_noise.twelve.api.compute_twelve_tm_covariance` as correlated Gaussian strain series
for the three ET interferometers. It adds no physics: the ``(F, 3, 3)`` channel matrix comes from the
configuration alone, and there are no witness channels (``witnesses == []``; asking for one raises
``ValueError``).

The declared seeded process is the one of :mod:`gwmock_newtonian_noise._segments`: independent, fixed-length
segments of ``segment_duration``, segment ``k`` seeded by ``segment_seed_sequence(entropy, k)``, so a batch call
and any chunking of a stream over the same samples are bit-identical. Estimators should use segment-aligned
windows: a window that straddles a segment boundary sees a join of two independent draws.

``synthesis="seamless"`` replaces the segments by one stationary process (filtered white noise, see
:mod:`gwmock_newtonian_noise.twelve.synthesis`): there are no joins, ``block_duration`` (at least 64 s) sets the
frequency resolution ``fs / B`` and ``low_frequency_cutoff`` the frequency below which the spectrum is zero (take it at
least 1 Hz below the band of interest). Samples still depend only on ``(seed, absolute sample index)``. The rest
of this docstring describes the default ``"segmented"`` process.

Within a segment the process has the channel matrix on the segment's :func:`numpy.fft.rfftfreq` grid, which is
what :meth:`~TwelveTestMassJointSimulator.covariance` reports: the Fourier coefficients ``X = rfft(x)`` are
drawn as ``X_k = sqrt(fs N / 2) L_k z_k`` with ``L_k L_k^H = C_k`` and ``z_k`` standard complex normal (real at
the Nyquist bin, where the real part of ``C`` is used), so ``(2 / (fs N)) E[X_a conj(X_b)] = C_ab`` -- the
package-wide cross-spectrum convention of :mod:`gwmock_newtonian_noise.covariance`. The DC bin carries no power:
the model is defined for positive frequencies, so the DC row of the covariance is zero. ``C`` is factored with an
eigendecomposition whose negative eigenvalues (round-off, or interpolation) are set to zero.

``high_frequency_cutoff`` (either synthesis) band-limits the process from above: the amplitude falls as ``sin^2``
over the last hertz below the cutoff (the mirror image of the low-frequency ramp, see
:func:`~gwmock_newtonian_noise.twelve.synthesis.high_frequency_ramp`), so the PSD is multiplied by that factor
squared there. The channel matrix, and so :meth:`~TwelveTestMassJointSimulator.covariance`, is exactly zero at
and above the cutoff on the segment (or block) frequency grid. The fade is applied to the matrix before it is
factored (or the filter designed), so the realizations follow it: a segmented draw has power only on that grid,
while the seamless filter reproduces the matrix exactly at the grid frequencies only and follows the interpolation
of a finite filter between them (see :mod:`gwmock_newtonian_noise.twelve.synthesis`), so its output spectrum above
the cutoff is zero at the grid frequencies (up to round-off) but not necessarily between them. Use it
at high sampling rates: the Newtonian noise falls steeply with frequency, the model costs more per frequency the
higher the frequency, and the quadrature engine stops converging at some kilohertz (the exact frequency depends on
the site).

The model is evaluated only where the output spectrum is non-zero: above ``low_frequency_cutoff`` (seamless) and
below ``high_frequency_cutoff``. The highest of those frequencies is evaluated first: it is the most expensive one
and the first the engine fails at, so such a failure raises :class:`ValueError` at once, before the cost of the
lower frequencies (a failure there raises the same error after them). By default every frequency of
that band on the segment grid is evaluated, so the covariance is exact. That costs about 2 ms per frequency at a
few hertz up to about 50 ms at 1 kHz, and a long segment at a high rate has many bins (4096 s at 1024 Hz has 2.1
million, which is unusable); an exact evaluation of more than :data:`ENGINE_EVALUATION_WARNING_THRESHOLD`
frequencies warns. ``n_grid_points`` evaluates the model on that many log-spaced frequencies spanning the band and
interpolates (the diagonal in log-log, the complex coherence ``C_kl / sqrt(C_kk C_ll)`` in ``log f``, both by
cubic splines) onto the segment grid; :meth:`~TwelveTestMassJointSimulator.covariance` then reports the
interpolated matrix, which is also the one the realizations follow. The accuracy depends on the grid resolving
the structure of the covariance (the free-surface oscillation has a period of order ``c_s / (2 depth)`` in
frequency): compare against the exact grid for a given configuration before relying on a coarse one. For the
illustrative site of the documentation (300 m depth, ``c_s = 2500`` m/s), 1024 points from 1 to 200 Hz reproduce
the exact PSD to about ``1e-4`` and the complex coherence to about ``7e-5`` above 2 Hz.

The constructor logs the covariance step at INFO on the logger ``gwmock_newtonian_noise.twelve.backend``: a start
line with the number of model evaluations, their range, the engine and (with ``n_grid_points``) the number of bins
the grid is interpolated to, a progress line about every 10 % once the step has run for two seconds, and the total
time at the end. The lower frequencies are evaluated in up to ten pieces for that; the model is evaluated per
frequency, so the pieces give the same values as one call.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, TypedDict

import numpy as np
from gwmock_noise.simulators.joint_protocol import (
    ChannelDomain,
    ChannelKind,
    ChannelMetadata,
    JointCovariance,
)
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from gwmock_newtonian_noise._segments import SegmentedJointSimulator, segment_sample_count, sha256_array
from gwmock_newtonian_noise.provenance import TwelveRealizationProvenance, source_state
from gwmock_newtonian_noise.rng import create_generator
from gwmock_newtonian_noise.twelve.api import compute_twelve_tm_covariance
from gwmock_newtonian_noise.twelve.config import TwelveTestMassConfig
from gwmock_newtonian_noise.twelve.synthesis import MIN_BLOCK_DURATION, SeamlessSynthesizer, high_frequency_ramp
from gwmock_newtonian_noise.utils.log import ProgressLog, chunk_bounds
from gwmock_newtonian_noise.version import __version__

logger = logging.getLogger(__name__)

#: The backend identifier recorded in provenance and metadata, and the name this class is registered under in
#: ``[project.entry-points."gwmock_noise.joint_backends"]``.
BACKEND_NAME = "newtonian_body12"
#: Physical model identifier recorded in provenance and metadata.
PHYSICAL_MODEL = "twelve_test_mass_body_wave_newtonian_noise_et_delta"
#: Unit recorded for the three strain channels.
STRAIN_UNIT = "strain"
#: Number of interferometer channels.
N_CHANNELS = 3
#: Fewest log-spaced frequencies of a coarse grid (a cubic spline needs a few knots).
MIN_GRID_POINTS = 4
#: The two declared processes: independent segments, or one stationary series made of overlapping blocks.
SYNTHESES = ("segmented", "seamless")
#: Block length in seconds of the seamless process when none is given.
DEFAULT_BLOCK_DURATION = MIN_BLOCK_DURATION
#: ``low_frequency_cutoff`` in hertz of the seamless process when none is given.
DEFAULT_LOW_FREQUENCY_CUTOFF = 1.0
#: Smallest distance in hertz between ``high_frequency_cutoff`` and the low edge of the band (``low_frequency_cutoff``
#: for the seamless process, zero for the segmented one): room for both 1 Hz ramps and a flat part between them.
MIN_BAND_WIDTH = 2.0
#: Number of model evaluations on an exact grid (no ``n_grid_points``) above which construction warns: at 2-50 ms
#: per frequency that is at least about 20 s of work.
ENGINE_EVALUATION_WARNING_THRESHOLD = 10_000


def _interpolate_channel_matrix(
    grid: NDArray[np.float64], matrix: NDArray[np.complex128], frequencies: NDArray[np.float64]
) -> NDArray[np.complex128]:
    """Return ``matrix`` given on ``grid`` interpolated to ``frequencies`` (both strictly positive)."""
    diagonal = np.real(np.diagonal(matrix, axis1=1, axis2=2))
    if not np.all(diagonal > 0.0):
        raise ValueError("n_grid_points needs a strictly positive spectrum on the whole grid; use the exact grid.")
    log_grid, log_frequencies = np.log(grid), np.log(frequencies)
    amplitude = np.exp(CubicSpline(log_grid, np.log(diagonal), axis=0)(log_frequencies))
    scale = 1.0 / np.sqrt(diagonal)
    coherence = matrix * scale[:, :, None] * scale[:, None, :]
    interpolated = CubicSpline(log_grid, coherence.real, axis=0)(log_frequencies) + 1j * CubicSpline(
        log_grid, coherence.imag, axis=0
    )(log_frequencies)
    # The coherence of a channel with itself is one; the spline cannot be trusted to keep that exactly.
    interpolated[:, np.arange(N_CHANNELS), np.arange(N_CHANNELS)] = 1.0
    root = np.sqrt(amplitude)
    return interpolated * root[:, :, None] * root[:, None, :]


def _factor(matrix: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """Return ``L`` with ``L L^H`` the Hermitian part of each ``(3, 3)`` slice, negative eigenvalues zeroed."""
    hermitian = 0.5 * (matrix + np.conj(np.swapaxes(matrix, -1, -2)))
    eigenvalues, vectors = np.linalg.eigh(hermitian)
    return vectors * np.sqrt(np.clip(eigenvalues, 0.0, None))[..., None, :]


class _StreamDescription(TypedDict, total=False):
    """The provenance field naming the seed streams, absent where the default of the model holds."""

    rng_stream: str


class TwelveTestMassJointSimulator(SegmentedJointSimulator):
    """Strain-only joint simulator of the twelve-test-mass Newtonian noise.

    The three strain channels are the ET interferometers, in the order of the layout; ``witnesses`` is always
    empty. The detector names, the sampling frequency and the segment length are fixed for the lifetime of an
    instance (later calls may reorder the detectors but not change them).
    """

    def __init__(  # noqa: PLR0913 -- one parameter per physically distinct input.
        self,
        config: TwelveTestMassConfig | str | Path,
        *,
        sampling_frequency: float,
        segment_duration: float | None = None,
        detectors: Sequence[str] | None = None,
        seed: int | None = None,
        n_grid_points: int | None = None,
        synthesis: Literal["segmented", "seamless"] = "segmented",
        block_duration: float | None = None,
        low_frequency_cutoff: float | None = None,
        high_frequency_cutoff: float | None = None,
    ) -> None:
        """Compute the channel covariance of one segment.

        Args:
            config: The configuration, or the path of a YAML file holding it (relative curve files in it refer
                to the file's directory). A preset in it makes the result provisional and warns.
            sampling_frequency: Sampling frequency in hertz, strictly positive.
            segment_duration: Length in seconds of one segment of the ``"segmented"`` process (required
                there; an integer number of at least two samples). Not allowed for ``"seamless"``.
            detectors: The three channel names in interferometer order; default: the names of the layout.
            seed: Integer seed of the declared process, or ``None`` for fresh OS entropy (recorded in
                provenance, so still replayable).
            n_grid_points: Evaluate the model on this many log-spaced frequencies spanning the band where the
                spectrum is non-zero and interpolate onto the segment grid (at least four); ``None`` (default)
                evaluates every bin of that band, at about 2-50 ms per bin. Ignored (exact) if the band has no
                more bins than this; provenance records ``None`` then.
            synthesis: ``"segmented"`` (default): independent segments, with a join at each boundary.
                ``"seamless"``: one stationary process, see :mod:`gwmock_newtonian_noise.twelve.synthesis`;
                there is no boundary to avoid in an estimator.
            block_duration: ``"seamless"`` only: block (and filter) length in seconds, at least 64 s so that
                the frequency resolution is ``1/64`` Hz or finer; an integer number of samples. Default 64 s.
                The model is evaluated on that block's frequency grid, so the cost grows with it.
            low_frequency_cutoff: ``"seamless"`` only: frequency in hertz below which the spectrum is zero; above it
                the amplitude rises over 1 Hz (the PSD is reduced there). Choose it at least 1 Hz below the
                band of interest. Default 1 Hz. This is the counterpart of gwmock-noise's
                ``low_frequency_cutoff``, with a different edge: the spectrum is exactly zero below the value and
                rises over the next hertz, instead of gwmock-noise's default 2 Hz edge and Tukey taper.
            high_frequency_cutoff: Frequency in hertz at and above which the channel matrix is zero on the
                segment (or block) grid; below it the amplitude falls over 1 Hz (the PSD is reduced in
                ``[high_frequency_cutoff - 1, high_frequency_cutoff]`` Hz). For ``"seamless"`` the output spectrum is
                zero there at the grid frequencies only, see the module docstring. Finite, more than 2 Hz above ``low_frequency_cutoff`` (above 0 Hz for ``"segmented"``) and at
                most the Nyquist frequency. Default ``None``: no cutoff, the model is evaluated up to the Nyquist
                frequency.

        Raises:
            TypeError: If ``config`` is neither a configuration nor a path, or ``high_frequency_cutoff`` is not a
                number.
            ValueError: On invalid sampling frequency, segment or block length, detector names,
                ``n_grid_points``, ``synthesis``, ``high_frequency_cutoff`` or a parameter that does not belong to
                the chosen synthesis; or if the model cannot be evaluated at a frequency of the band (the message
                names the frequency and how to avoid it).
        """
        if isinstance(config, str | Path):
            config = TwelveTestMassConfig.from_yaml_file(config)
        if not isinstance(config, TwelveTestMassConfig):
            raise TypeError(f"config must be a TwelveTestMassConfig or a path, got {type(config).__name__}.")
        segment_duration, cutoff = self._resolve_synthesis(
            synthesis, segment_duration, block_duration, low_frequency_cutoff
        )
        segment_samples = segment_sample_count(sampling_frequency, segment_duration)
        if cutoff is not None:  # Only the seamless process has a low cutoff.
            if segment_duration < MIN_BLOCK_DURATION:
                raise ValueError(f"block_duration must be at least {MIN_BLOCK_DURATION:g} s, got {segment_duration}.")
            if cutoff >= sampling_frequency / 2.0:
                raise ValueError(f"low_frequency_cutoff must lie below the Nyquist frequency, got {cutoff} Hz.")
        names = tuple(config.geometry.to_layout().geometry.names) if detectors is None else tuple(detectors)
        if len(names) != N_CHANNELS or len(set(names)) != N_CHANNELS or not all(isinstance(n, str) for n in names):
            raise ValueError(f"detectors must be {N_CHANNELS} distinct names, got {names!r}.")
        if n_grid_points is not None and n_grid_points < MIN_GRID_POINTS:
            raise ValueError(f"n_grid_points must be at least {MIN_GRID_POINTS}, got {n_grid_points}.")
        high_cutoff = self._resolve_high_cutoff(high_frequency_cutoff, cutoff, sampling_frequency)

        self._config = config
        self._init_process(
            detector_names=names,
            witness_names=(),
            sampling_frequency=sampling_frequency,
            segment_duration=segment_duration,
            segment_samples=segment_samples,
            seed=seed,
        )
        self._frequencies = np.fft.rfftfreq(segment_samples, d=1.0 / self._sampling_frequency)
        self._matrix, self._run_metadata, caught = self._channel_matrix(n_grid_points, cutoff, high_cutoff)
        for warning in caught:  # Re-issued here so that the warning points at the caller of the constructor.
            warnings.warn(warning.message, stacklevel=2)
        if high_cutoff is not None:
            self._matrix *= (high_frequency_ramp(self._frequencies, high_cutoff) ** 2)[:, None, None]
        self._synthesis = synthesis
        self._low_frequency_cutoff = cutoff
        self._high_frequency_cutoff = high_cutoff
        self._synthesizer: SeamlessSynthesizer | None = None
        if cutoff is not None:
            self._synthesizer = SeamlessSynthesizer(
                self._matrix,
                block_samples=segment_samples,
                sampling_frequency=self._sampling_frequency,
                low_frequency_cutoff=cutoff,
            )
            self._matrix = self._synthesizer.target_matrix()
        else:
            self._factor = _factor(self._matrix)
            # At the Nyquist bin of an even segment the coefficient is real, so only the real part of C counts.
            self._nyquist = segment_samples % 2 == 0
            if self._nyquist:
                self._factor[-1] = _factor(self._matrix[-1].real.astype(np.complex128))
        self._fingerprint = sha256_array(self._matrix)
        self._source = source_state()

    @staticmethod
    def _resolve_synthesis(
        synthesis: str, segment_duration: float | None, block_duration: float | None, low_frequency_cutoff: float | None
    ) -> tuple[float, float | None]:
        """Return the segment (or block) length and the low cutoff after checking the options belong together."""
        if synthesis not in SYNTHESES:
            raise ValueError(f"synthesis must be one of {SYNTHESES}, got {synthesis!r}.")
        if synthesis == "segmented":
            if segment_duration is None:
                raise ValueError("segment_duration is required for synthesis='segmented'.")
            if block_duration is not None or low_frequency_cutoff is not None:
                raise ValueError("block_duration and low_frequency_cutoff apply to synthesis='seamless' only.")
            return segment_duration, None
        if segment_duration is not None:
            raise ValueError("segment_duration applies to synthesis='segmented'; use block_duration for 'seamless'.")
        cutoff = DEFAULT_LOW_FREQUENCY_CUTOFF if low_frequency_cutoff is None else float(low_frequency_cutoff)
        if not cutoff >= 0.0:
            raise ValueError(f"low_frequency_cutoff must be non-negative, got {low_frequency_cutoff}.")
        return (DEFAULT_BLOCK_DURATION if block_duration is None else block_duration), cutoff

    @staticmethod
    def _resolve_high_cutoff(
        high_frequency_cutoff: float | None, low_frequency_cutoff: float | None, sampling_frequency: float
    ) -> float | None:
        """Return the high cutoff as a float after checking it leaves a band below the Nyquist frequency."""
        if high_frequency_cutoff is None:
            return None
        if isinstance(high_frequency_cutoff, bool) or not isinstance(high_frequency_cutoff, int | float):
            raise TypeError(f"high_frequency_cutoff must be a number, got {high_frequency_cutoff!r}.")
        value = float(high_frequency_cutoff)
        low = 0.0 if low_frequency_cutoff is None else low_frequency_cutoff
        nyquist = sampling_frequency / 2.0
        if not (np.isfinite(value) and low + MIN_BAND_WIDTH < value <= nyquist):
            raise ValueError(
                f"high_frequency_cutoff must be finite, more than {MIN_BAND_WIDTH:g} Hz above the low edge of the "
                f"band ({low:g} Hz) and at most the Nyquist frequency ({nyquist:g} Hz), got {high_frequency_cutoff}."
            )
        return value

    def _channel_matrix(
        self, n_grid_points: int | None, low_cutoff: float | None, high_cutoff: float | None
    ) -> tuple[NDArray[np.complex128], dict[str, Any], list[warnings.WarningMessage]]:
        """Return the ``(F, 3, 3)`` matrix, the metadata of the run and the warnings raised.

        The matrix is evaluated where the output spectrum is non-zero (above ``low_cutoff``, below
        ``high_cutoff``) and is zero elsewhere, the DC row included; the fade below ``high_cutoff`` is applied by
        the caller.
        """
        inside = self._frequencies > (0.0 if low_cutoff is None else low_cutoff)
        if high_cutoff is not None:
            inside &= self._frequencies < high_cutoff
        band = self._frequencies[inside]
        if band.size == 0:
            resolution = self._sampling_frequency / self._segment_samples
            low = 0.0 if low_cutoff is None else low_cutoff
            high = self._sampling_frequency / 2.0 if high_cutoff is None else high_cutoff
            raise ValueError(
                f"no frequency bin of the segment grid (resolution {resolution:g} Hz) lies strictly between the "
                f"low edge of the band ({low:g} Hz) and its high edge ({high:g} Hz, high_frequency_cutoff or the "
                "Nyquist frequency); raise high_frequency_cutoff or use a longer segment."
            )
        coarse = False
        grid = band
        if n_grid_points is not None and band.size > n_grid_points:
            coarse = True
            grid = np.geomspace(band[0], band[-1], n_grid_points)
        progress = ProgressLog(logger, BACKEND_NAME, grid.size)
        engine = self._config.numerics.engine
        if coarse:
            description = (
                f"covariance at {grid.size} frequencies ({grid[0]:.2f}-{grid[-1]:.2f} Hz, engine {engine}, "
                f"log-spaced grid interpolated to {band.size} bins)"
            )
        else:
            description = f"covariance at {grid.size} frequencies ({grid[0]:.2f}-{grid[-1]:.2f} Hz, engine {engine})"
        progress.start(description)
        values, result_metadata, caught = self._evaluate(grid, coarse=coarse, progress=progress)
        progress.finish()
        if coarse:
            values = _interpolate_channel_matrix(grid, values, band)
        matrix = np.zeros((self._frequencies.size, N_CHANNELS, N_CHANNELS), dtype=np.complex128)
        matrix[inside] = values
        metadata = {key: result_metadata[key] for key in ("config_hash", "engine", "preset", "provisional")}
        metadata["n_grid_points"] = n_grid_points if coarse else None
        return matrix, metadata, caught

    def _evaluate(
        self, grid: NDArray[np.float64], *, coarse: bool, progress: ProgressLog
    ) -> tuple[NDArray[np.complex128], dict[str, Any], list[warnings.WarningMessage]]:
        """Return the channel matrix on ``grid``, the run metadata and the warnings, highest frequency first.

        The highest frequency is the most expensive one and the first the engine fails at, so it is evaluated on
        its own before the rest: a failure surfaces at once. Its result is kept and joined to the rest, which is
        evaluated in up to ten pieces, with ``progress`` told after each. The model is evaluated per frequency,
        so the split does not change the values. A warning raised by several pieces is returned once.
        """
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            top = self._run_model(grid[-1:])
        if not coarse and grid.size > ENGINE_EVALUATION_WARNING_THRESHOLD:
            warnings.warn(
                f"the Newtonian-noise model will be evaluated at {grid.size} frequencies (every bin from "
                f"{grid[0]:g} to {grid[-1]:g} Hz, about 2-50 ms each); pass n_grid_points (e.g. 1024) and/or a "
                "high_frequency_cutoff to reduce the cost.",
                UserWarning,
                stacklevel=4,
            )
        progress.update(1)
        if grid.size == 1:
            return top.channel_matrix, top.metadata, list(caught)
        collected = list(caught)
        seen = {(w.category, str(w.message)) for w in collected}
        pieces = []
        for start, stop in chunk_bounds(grid.size - 1):
            with warnings.catch_warnings(record=True) as caught_piece:
                warnings.simplefilter("always")
                pieces.append(self._run_model(grid[start:stop]).channel_matrix)
            for warning in caught_piece:
                key = (warning.category, str(warning.message))
                if key not in seen:
                    seen.add(key)
                    collected.append(warning)
            progress.update(stop + 1)
        return np.concatenate([*pieces, top.channel_matrix]), top.metadata, collected

    def _run_model(self, grid: NDArray[np.float64]) -> Any:
        """Return the model result on ``grid``; an engine that cannot reach a frequency raises ``ValueError``."""
        try:
            return compute_twelve_tm_covariance(self._config, grid)
        except RuntimeError as error:
            nyquist = self._sampling_frequency / 2.0
            where = f"{grid[0]:g} Hz" if grid.size == 1 else f"a frequency between {grid[0]:g} and {grid[-1]:g} Hz"
            raise ValueError(
                f"the Newtonian-noise model cannot be evaluated at {where} (Nyquist frequency {nyquist:g} Hz). "
                "Set high_frequency_cutoff (nn_high_frequency_cutoff in the gwmock backend newtonian_body12_et) "
                "below that frequency, for example 200 Hz, or lower the sampling frequency. The engine's error is "
                "chained as the cause."
            ) from error

    def _build_segment(self, index: int) -> NDArray[np.float64]:
        """Return segment ``index``: an independent draw, or the seamless block of that index."""
        if self._synthesizer is not None:
            return self._synthesizer.block(self._root_entropy(), index)
        return super()._build_segment(index)

    def _synthesize_segment(self, seed: np.random.SeedSequence) -> NDArray[np.float64]:
        """Return one segment of the three strain series, ``(3, segment_samples)``, drawn from ``seed``.

        Only the ``"segmented"`` process has independent segments; a seamless simulator builds its blocks in
        :meth:`_build_segment`.
        """
        if self._synthesizer is not None:
            raise RuntimeError("a seamless simulator has no independent segments; use _build_segment.")
        rng = create_generator(seed)
        shape = (self._frequencies.size, N_CHANNELS)
        white = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2.0)
        if self._nyquist:
            white[-1] = rng.standard_normal(N_CHANNELS)
        coefficients = np.sqrt(self._sampling_frequency * self._segment_samples / 2.0) * np.einsum(
            "fab,fb->af", self._factor, white
        )
        coefficients[:, 0] = 0.0
        return np.fft.irfft(coefficients, n=self._segment_samples, axis=1)

    def _validate_request(self, sampling_frequency: float, detectors: list[str], witnesses: list[str]) -> None:
        """Validate one call's sampling frequency and channel lists against the fixed configuration."""
        if not detectors:
            raise ValueError("detectors must contain at least one detector.")
        if witnesses:
            raise ValueError(f"this backend has no witness channels (unsupported request: {sorted(witnesses)}).")
        if len(set(detectors)) != len(detectors):
            raise ValueError("detectors must not contain duplicates.")
        if set(detectors) != set(self._detector_names):
            raise ValueError(
                "Changing the detector set after construction is unsupported "
                f"(configured: {sorted(self._detector_names)}, requested: {sorted(detectors)})."
            )
        if sampling_frequency != self._sampling_frequency:
            raise ValueError(
                "Changing the sampling frequency after construction is unsupported "
                f"(configured: {self._sampling_frequency} Hz, requested: {sampling_frequency} Hz)."
            )

    def covariance(self) -> JointCovariance:
        """Return the one-sided strain cross-spectral density on the segment's rfft grid.

        ``matrix[k, a, b]`` is in ``strain^2 / Hz``; the DC row is zero.
        """
        return JointCovariance(
            frequencies=self._frequencies.copy(), matrix=self._matrix.copy(), channel_order=list(self._channel_order)
        )

    @property
    def config(self) -> TwelveTestMassConfig:
        """Return the configuration the covariance was computed from."""
        return self._config

    @property
    def channel_metadata(self) -> dict[str, ChannelMetadata]:
        """Return typed metadata for the three strain channels."""
        return {
            name: ChannelMetadata(
                name=name,
                kind=ChannelKind.STRAIN,
                unit=STRAIN_UNIT,
                domain=ChannelDomain.TIME,
                sampling_frequency=self._sampling_frequency,
                dtype="float64",
            )
            for name in self._detector_names
        }

    def _provenance(self, start: int, n_samples: int) -> TwelveRealizationProvenance:
        """Return the provenance of the samples ``start .. start + n_samples - 1``."""
        return TwelveRealizationProvenance(
            backend=BACKEND_NAME,
            source_commit=self._source.commit,
            source_dirty=self._source.dirty,
            physical_model=PHYSICAL_MODEL,
            seed=self.seed,
            seed_entropy=str(self._entropy),
            sampling_frequency=self._sampling_frequency,
            segment_duration=self._segment_duration,
            segment_samples=self._segment_samples,
            start_sample=start,
            n_samples=n_samples,
            channel_order=self._channel_order,
            detector_channels=self._detector_names,
            witness_channels=(),
            covariance_sha256=self._fingerprint,
            config_hash=self._run_metadata["config_hash"],
            engine=self._run_metadata["engine"],
            preset=self._run_metadata["preset"],
            provisional=self._run_metadata["provisional"],
            n_grid_points=self._run_metadata["n_grid_points"],
            synthesis=self._synthesis,
            low_frequency_cutoff=self._low_frequency_cutoff,
            high_frequency_cutoff=self._high_frequency_cutoff,
            frequency_resolution=self._sampling_frequency / self._segment_samples,
            **self._stream_description(),
        )

    def _stream_description(self) -> _StreamDescription:
        """Return the provenance field naming the seed streams of the declared process."""
        if self._synthesis == "seamless":
            return {"rng_stream": "SeedSequence(seed_entropy, spawn_key=(block,)) per white block"}
        return {}

    @property
    def metadata(self) -> dict[str, Any]:
        """Return simulator metadata (same role as ``NoiseSimulator.metadata``)."""
        return {
            "implementation": BACKEND_NAME,
            "duration": self.duration,
            "sampling_frequency": self.sampling_frequency,
            "detectors": list(self.detectors),
            "witnesses": list(self.witnesses),
            "seed": self.seed,
            BACKEND_NAME: {
                "physical_model": PHYSICAL_MODEL,
                "channel_order": list(self._channel_order),
                "segment_duration": self._segment_duration,
                "segment_samples": self._segment_samples,
                "package_version": __version__,
                "source_commit": self._source.commit,
                "source_dirty": self._source.dirty,
                "config_hash": self._run_metadata["config_hash"],
                "engine": self._run_metadata["engine"],
                "preset": self._run_metadata["preset"],
                "provisional": self._run_metadata["provisional"],
                "n_grid_points": self._run_metadata["n_grid_points"],
                "synthesis": self._synthesis,
                "block_duration": self._segment_duration if self._synthesis == "seamless" else None,
                "low_frequency_cutoff": self._low_frequency_cutoff,
                "high_frequency_cutoff": self._high_frequency_cutoff,
                "frequency_resolution": self._sampling_frequency / self._segment_samples,
            },
        }


__all__ = [
    "BACKEND_NAME",
    "ENGINE_EVALUATION_WARNING_THRESHOLD",
    "PHYSICAL_MODEL",
    "STRAIN_UNIT",
    "TwelveTestMassJointSimulator",
]
