"""The declared seeded process shared by the physical joint backends.

A spectral-representation draw is periodic in its own duration, so a stream cannot be one draw over an
unbounded time. The physical backends therefore declare a sequence of independent, fixed-length segments:
sample ``n`` lies in segment ``n // segment_samples``, and segment ``k`` is drawn from
:func:`~gwmock_newtonian_noise.rng.segment_seed_sequence` ``(entropy, k)``. Every sample of the process is fixed
by the root entropy alone, so a batch call and any chunking of a stream over the same samples return
bit-identical arrays.

:class:`SegmentedJointSimulator` holds this machinery (restarting, segment cache, drawing across segment
boundaries, ``generate_joint`` and ``generate_joint_stream``). A backend subclasses it and supplies the physics:
how one segment is synthesized, which channel requests are valid, its channel metadata and its provenance.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Sequence
from typing import Any, cast

import numpy as np
from gwmock_noise.simulators.joint_protocol import ChannelMetadata, JointRealization
from numpy.typing import NDArray

from gwmock_newtonian_noise._sampling import sample_count
from gwmock_newtonian_noise.rng import segment_seed_sequence

#: Fewest samples a segment can hold (a start and an end sample).
MIN_SEGMENT_SAMPLES = 2


def sha256_array(array: NDArray[Any]) -> str:
    """Return the SHA-256 of an array's contiguous bytes."""
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def segment_sample_count(sampling_frequency: float, segment_duration: float) -> int:
    """Return the number of samples of one segment after validating the two inputs.

    Args:
        sampling_frequency: Sampling frequency in hertz, strictly positive.
        segment_duration: Segment length in seconds; an integer number of at least two samples.

    Returns:
        The number of samples per segment.

    Raises:
        ValueError: If the sampling frequency is not positive or the segment is not an integer number of at
            least two samples.
    """
    if not sampling_frequency > 0.0:
        raise ValueError(f"sampling_frequency must be greater than zero, got {sampling_frequency}.")
    samples = sample_count(segment_duration, sampling_frequency, "segment_duration")
    if samples < MIN_SEGMENT_SAMPLES:
        raise ValueError("segment_duration must span at least two samples.")
    return samples


class SegmentedJointSimulator:
    """Base class of a joint backend whose process is a sequence of independent seeded segments.

    A subclass calls :meth:`_init_process` from its constructor and implements :meth:`_synthesize_segment`,
    :meth:`_validate_request`, :meth:`_provenance` and :attr:`channel_metadata`.
    """

    detectors: list[str]
    witnesses: list[str]
    duration: float
    sampling_frequency: float
    seed: int | None

    def _init_process(  # noqa: PLR0913 -- one keyword per physically distinct input.
        self,
        *,
        detector_names: Sequence[str],
        witness_names: Sequence[str],
        sampling_frequency: float,
        segment_duration: float,
        segment_samples: int,
        seed: int | None,
    ) -> None:
        """Set the channel layout and the (not yet started) process state."""
        self._detector_names = tuple(detector_names)
        self._witness_names = tuple(witness_names)
        self._channel_order = (*self._detector_names, *self._witness_names)
        self._sampling_frequency = float(sampling_frequency)
        self._segment_duration = float(segment_duration)
        self._segment_samples = segment_samples

        self.detectors = list(self._detector_names)
        self.witnesses = list(self._witness_names)
        self.duration = self._segment_duration
        self.sampling_frequency = self._sampling_frequency
        self.seed = seed

        self._entropy: int | None = None
        self._cursor = 0
        self._cached_segment: tuple[int, NDArray[np.float64]] | None = None

    def _synthesize_segment(self, seed: np.random.SeedSequence) -> NDArray[np.float64]:
        """Return one segment, ``(n_channel, segment_samples)`` in channel order, drawn from ``seed``."""
        raise NotImplementedError

    def _validate_request(self, sampling_frequency: float, detectors: list[str], witnesses: list[str]) -> None:
        """Validate one call's sampling frequency and channel lists against the fixed configuration."""
        raise NotImplementedError

    def _provenance(self, start: int, n_samples: int) -> Any:
        """Return the provenance model of the samples ``start .. start + n_samples - 1``."""
        raise NotImplementedError

    @property
    def channel_metadata(self) -> dict[str, ChannelMetadata]:
        """Return typed metadata for every channel."""
        raise NotImplementedError

    def _restart(self, seed: int | None) -> None:
        """Restart the declared process from sample zero under ``seed``."""
        self.seed = seed
        # A sequence is seeded by one integer or by fresh OS entropy here, so its entropy is one integer.
        self._entropy = int(cast("int", np.random.SeedSequence(seed).entropy))
        self._cursor = 0
        self._cached_segment = None

    def _root_entropy(self) -> int:
        """Return the root entropy of the process, which exists once the process has started."""
        if self._entropy is None:
            raise RuntimeError("the process has not started, so it has no root entropy yet.")
        return self._entropy

    def _segment(self, index: int) -> NDArray[np.float64]:
        """Return segment ``index`` of the declared process, ``(n_channel, segment_samples)``."""
        if self._cached_segment is not None and self._cached_segment[0] == index:
            return self._cached_segment[1]
        stacked = self._build_segment(index)
        self._cached_segment = (index, stacked)
        return stacked

    def _build_segment(self, index: int) -> NDArray[np.float64]:
        """Return segment ``index`` computed from the root entropy; independent segments by default."""
        return self._synthesize_segment(segment_seed_sequence(self._root_entropy(), index))

    def _draw(self, start: int, n_samples: int) -> NDArray[np.float64]:
        """Return samples ``start .. start + n_samples - 1`` of the declared process."""
        output = np.empty((len(self._channel_order), n_samples), dtype=float)
        filled = 0
        while filled < n_samples:
            segment, offset = divmod(start + filled, self._segment_samples)
            take = min(self._segment_samples - offset, n_samples - filled)
            output[:, filled : filled + take] = self._segment(segment)[:, offset : offset + take]
            filled += take
        return output

    def generate_joint(
        self,
        duration: float,
        sampling_frequency: float,
        detectors: list[str],
        witnesses: list[str],
        seed: int | None = None,
    ) -> JointRealization:
        """Return the next ``duration`` seconds of the declared seeded process.

        An integer ``seed`` (or the first call) restarts the process at sample
        zero; ``seed=None`` on a started process continues from where the
        previous call stopped.
        """
        self._validate_request(sampling_frequency, detectors, witnesses)
        n_samples = sample_count(duration, sampling_frequency, "duration")
        if seed is not None or self._entropy is None:
            self._restart(seed if seed is not None else self.seed)
        start = self._cursor
        samples = self._draw(start, n_samples)
        self._cursor = start + n_samples

        self.duration = duration
        self.detectors = list(detectors)
        self.witnesses = list(witnesses)

        index = {name: position for position, name in enumerate(self._channel_order)}
        strain = {name: samples[index[name]].copy() for name in self.detectors}
        witness = {name: samples[index[name]].copy() for name in self.witnesses}
        return JointRealization(
            strain=strain,
            witness=witness,
            channel_metadata=self.channel_metadata,
            provenance=self._provenance(start, n_samples).to_dict(),
        )

    def generate_joint_stream(
        self,
        chunk_duration: float,
        sampling_frequency: float,
        detectors: list[str],
        witnesses: list[str],
        seed: int | None = None,
    ) -> Iterator[JointRealization]:
        """Yield consecutive ``chunk_duration`` chunks of the declared seeded process.

        Concatenating the chunks reproduces, bit for bit, the batch
        :meth:`generate_joint` call over the combined duration from the same seed.
        """
        while True:
            yield self.generate_joint(chunk_duration, sampling_frequency, detectors, witnesses, seed)
            seed = None

    @property
    def segment_samples(self) -> int:
        """Return the number of samples in one segment of the declared process."""
        return self._segment_samples


__all__ = ["MIN_SEGMENT_SAMPLES", "SegmentedJointSimulator", "segment_sample_count", "sha256_array"]
