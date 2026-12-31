"""Physical joint strain+witness backend for the public ``gwmock_noise`` protocol.

:class:`NewtonianJointSimulator` implements the optional
``gwmock_noise.JointStrainWitnessSimulator`` protocol on top of the physical
model: the three ET strains of :mod:`gwmock_newtonian_noise.detector.response` and the
seismic witnesses of :mod:`gwmock_newtonian_noise.witness`, all observing one shared
Rayleigh-wave field. It adds no physics of its own. Its realizations are
:func:`~gwmock_newtonian_noise.witness.response.synthesize_joint` draws and its
covariance is :func:`~gwmock_newtonian_noise.witness.response.joint_covariance`, both
from the one per-mode response matrix computed at construction.

The declared seeded process
---------------------------
A spectral-representation draw is periodic in its own duration, so a stream
cannot be one draw over an unbounded time. The process this backend declares is
therefore a sequence of independent, fixed-length segments: sample ``n`` lies
in segment ``n // segment_samples``, and segment ``k`` is the
:func:`~gwmock_newtonian_noise.witness.response.synthesize_joint` draw seeded by
:func:`~gwmock_newtonian_noise.rng.segment_seed_sequence` ``(entropy, k)``. Every
sample of the process is fixed by the root entropy alone, so a batch call and
any chunking of a stream over the same samples -- chunks inside a segment or
straddling segment boundaries -- return bit-identical arrays.

Within a segment the process has exactly the analytic covariance on the
segment's :func:`numpy.fft.rfftfreq` grid, which is what :meth:`covariance`
reports. Two segments are independent, so a window that straddles a segment
boundary sees a join between two independent draws rather than a continuation
of one; estimators should use segment-aligned windows.

Cross-spectrum convention: ``covariance().matrix[k, a, b]`` is estimated by
``(2 / (fs N)) E[X_a conj(X_b)]`` with ``X = numpy.fft.rfft(x)``; this is the
package-wide convention stated in :mod:`gwmock_newtonian_noise.covariance`.

The constructor logs the covariance step at INFO on the logger
``gwmock_newtonian_noise.joint``: a start line with the number of frequencies,
their range and the channel counts, a progress line about every 10 % once the
step has run for two seconds, and the total time at the end. The per-mode
responses are computed in up to ten pieces of the frequency grid for that; they
are computed per frequency, so the pieces give the same values as one call.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

import numpy as np
from gwmock_noise.simulators.joint_protocol import (
    ChannelDomain,
    ChannelKind,
    ChannelMetadata,
    JointCovariance,
)
from numpy.typing import NDArray

from gwmock_newtonian_noise._segments import SegmentedJointSimulator, segment_sample_count, sha256_array
from gwmock_newtonian_noise.detector.response import DetectorResponseConfig
from gwmock_newtonian_noise.provenance import JointRealizationProvenance, source_state
from gwmock_newtonian_noise.utils.log import ProgressLog, chunk_bounds
from gwmock_newtonian_noise.version import __version__
from gwmock_newtonian_noise.witness.array import ArrayManifest, WitnessArray
from gwmock_newtonian_noise.witness.response import (
    JointStrainWitnessCovariance,
    joint_covariance,
    joint_mode_responses,
    synthesize_joint,
)

logger = logging.getLogger(__name__)

#: The backend identifier recorded in provenance/metadata, and the name this
#: class is registered under in ``[project.entry-points."gwmock_noise.joint_backends"]``.
BACKEND_NAME = "newtonian_rayleigh"
#: Physical model identifier recorded in provenance and metadata.
PHYSICAL_MODEL = "rayleigh_wave_newtonian_noise_et_triangle_with_seismic_witnesses"
#: Unit recorded for the three strain channels.
STRAIN_UNIT = "strain"


class NewtonianJointSimulator(SegmentedJointSimulator):
    """Physical joint strain+witness simulator implementing the public protocol.

    The detector channels are the triangle geometry's names and the witness
    channels the array's active channel names; both sets are fixed for the
    lifetime of an instance (later calls may reorder but not change them), as
    is the sampling frequency the response matrix was computed at.
    """

    def __init__(  # noqa: PLR0913 -- one parameter per physically distinct input.
        self,
        detector_config: DetectorResponseConfig,
        array: WitnessArray,
        *,
        sampling_frequency: float,
        segment_duration: float,
        seed: int | None = None,
        manifest_frequency: float = 1.0,
    ) -> None:
        """Compute the per-mode response and the analytic covariance of one segment.

        Args:
            detector_config: The detector response configuration; its field is
                the latent field the witnesses also observe.
            array: The witness array; at least one sensor must be active.
            sampling_frequency: Sampling frequency in hertz, strictly positive.
            segment_duration: Length in seconds of one segment of the declared
                process (see the module docstring); an integer number of at
                least two samples.
            seed: Integer seed of the declared process, or ``None`` for fresh
                OS entropy (recorded in provenance, so still replayable).
            manifest_frequency: Frequency at which the array manifest is evaluated.
        """
        segment_samples = segment_sample_count(sampling_frequency, segment_duration)
        detector_names = detector_config.layout.geometry.names
        witness_names = array.channel_names
        if not witness_names:
            raise ValueError("array must have at least one active witness channel.")

        self._detector_config = detector_config
        self._array = array
        self._init_process(
            detector_names=detector_names,
            witness_names=witness_names,
            sampling_frequency=sampling_frequency,
            segment_duration=segment_duration,
            segment_samples=segment_samples,
            seed=seed,
        )

        frequencies = np.fft.rfftfreq(segment_samples, d=1.0 / self._sampling_frequency)
        progress = ProgressLog(logger, BACKEND_NAME, frequencies.size, what="joint covariance")
        progress.start(
            f"joint covariance at {frequencies.size} frequencies ({frequencies[0]:.2f}-{frequencies[-1]:.2f} Hz, "
            f"{len(detector_names)} strain and {len(witness_names)} witness channels)"
        )
        pieces = []
        for start, stop in chunk_bounds(frequencies.size):
            pieces.append(joint_mode_responses(frequencies[start:stop], detector_config, array))
            progress.update(stop)
        self._responses = np.concatenate(pieces)
        self._analytic = joint_covariance(
            frequencies, detector_config, array, manifest_frequency, responses=self._responses
        )
        progress.finish()
        self._fingerprints = {
            "responses_sha256": sha256_array(self._responses),
            "covariance_sha256": sha256_array(self._analytic.matrix),
            "array_manifest_sha256": hashlib.sha256(
                json.dumps(self._analytic.array_manifest.to_dict(), sort_keys=True).encode()
            ).hexdigest(),
        }
        self._source = source_state()

    def _validate_request(self, sampling_frequency: float, detectors: list[str], witnesses: list[str]) -> None:
        """Validate one call's sampling frequency and channel lists against the fixed configuration."""
        if not detectors:
            raise ValueError("detectors must contain at least one detector.")
        if not witnesses:
            raise ValueError("witnesses must contain at least one witness channel.")
        if len(set(detectors)) != len(detectors):
            raise ValueError("detectors must not contain duplicates.")
        if len(set(witnesses)) != len(witnesses):
            raise ValueError("witnesses must not contain duplicates.")
        if set(detectors) != set(self._detector_names):
            raise ValueError(
                "Changing the detector set after construction is unsupported "
                f"(configured: {sorted(self._detector_names)}, requested: {sorted(detectors)})."
            )
        if set(witnesses) != set(self._witness_names):
            raise ValueError(
                "Changing the witness set after construction is unsupported "
                f"(configured: {sorted(self._witness_names)}, requested: {sorted(witnesses)})."
            )
        if sampling_frequency != self._sampling_frequency:
            raise ValueError(
                "Changing the sampling frequency after construction is unsupported "
                f"(configured: {self._sampling_frequency} Hz, requested: {sampling_frequency} Hz)."
            )

    def _synthesize_segment(self, seed: np.random.SeedSequence) -> NDArray[np.float64]:
        """Return one segment, ``(n_channel, segment_samples)``, drawn from ``seed``."""
        series = synthesize_joint(
            self._responses,
            self._detector_config,
            self._array,
            self._segment_duration,
            self._sampling_frequency,
            seed,
        )
        return np.stack([series[name] for name in self._channel_order])

    def covariance(self) -> JointCovariance:
        """Return the one-sided joint cross-spectral density on the segment's rfft grid.

        ``matrix[k, a, b]`` is in ``unit_a * unit_b / Hz``, with the channel
        units of :attr:`channel_metadata`.
        """
        return JointCovariance(
            frequencies=self._analytic.frequencies.copy(),
            matrix=self._analytic.matrix.copy(),
            channel_order=list(self._channel_order),
        )

    @property
    def analytic_covariance(self) -> JointStrainWitnessCovariance:
        """Return the typed joint covariance (blocks, null projection, manifest)."""
        return self._analytic

    @property
    def array_manifest(self) -> ArrayManifest:
        """Return the typed witness-array manifest the covariance was built with."""
        return self._analytic.array_manifest

    @property
    def channel_metadata(self) -> dict[str, ChannelMetadata]:
        """Return typed metadata for every strain and witness channel."""
        metadata: dict[str, ChannelMetadata] = {}
        for name in self._detector_names:
            metadata[name] = ChannelMetadata(
                name=name,
                kind=ChannelKind.STRAIN,
                unit=STRAIN_UNIT,
                domain=ChannelDomain.TIME,
                sampling_frequency=self._sampling_frequency,
                dtype="float64",
            )
        for sensor in self._array.active_sensors:
            metadata[sensor.name] = ChannelMetadata(
                name=sensor.name,
                kind=ChannelKind.WITNESS,
                unit=sensor.unit,
                domain=ChannelDomain.TIME,
                sampling_frequency=self._sampling_frequency,
                dtype="float64",
            )
        return metadata

    def _provenance(self, start: int, n_samples: int) -> JointRealizationProvenance:
        """Return the provenance of the samples ``start .. start + n_samples - 1``."""
        return JointRealizationProvenance(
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
            witness_channels=self._witness_names,
            responses_sha256=self._fingerprints["responses_sha256"],
            covariance_sha256=self._fingerprints["covariance_sha256"],
            array_manifest_sha256=self._fingerprints["array_manifest_sha256"],
        )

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
            },
        }


__all__ = ["BACKEND_NAME", "PHYSICAL_MODEL", "STRAIN_UNIT", "NewtonianJointSimulator"]
