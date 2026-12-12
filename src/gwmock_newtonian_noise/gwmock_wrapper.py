"""The ``newtonian_body12_et`` noise backend for gwmock: instrument noise plus the correlated Newtonian noise.

:class:`NewtonianNoiseWithInstrument` is a ``gwmock.noise`` backend (entry point ``newtonian_body12_et``): its
output is the sum, on one sample grid, of

* the instrument noise of each interferometer, Gaussian and independent between interferometers, with the
  power spectral density read from a file per interferometer (the curve must *not* contain the modelled
  Newtonian noise), and
* the correlated Newtonian noise of the twelve test masses, the strain of the ``newtonian_body12`` backend
  (seamless synthesis by default).

The sum is a :class:`gwmock_noise.simulators.composite.CompositeNoiseSimulator`, so the channel PSD is the
instrument PSD plus the Newtonian-noise PSD and the cross-spectra are those of the Newtonian noise alone.
Both components use the same ``duration``, ``sampling_frequency``, ``detectors`` and one ``seed``; the seed of
each component is derived from it by gwmock-noise's composite scheme, which depends on the component's position
and name only. The two streams are therefore deterministic, different from each other, and changing the
instrument curve leaves the Newtonian-noise samples bit-identical.

The module needs no import of ``gwmock``: it depends on ``gwmock-noise`` only, so ``import gwmock_newtonian_noise``
works without the ``gwmock`` extra, which is only needed to run the backend from a gwmock configuration file.

Both components zero their spectrum below ``low_frequency_cutoff`` and raise it over the following hertz, and the
instrument noise also falls to zero over the last hertz below the Nyquist frequency: compare spectra with the
targets in the band from ``low_frequency_cutoff + 1`` Hz up to 1 Hz below the Nyquist frequency.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from gwmock_noise import ColoredNoiseSimulator
from gwmock_noise.simulators.composite import CompositeNoiseSimulator
from gwmock_noise.simulators.protocol import NoiseSimulator

from gwmock_newtonian_noise.adapter import StrainOnlyAdapter
from gwmock_newtonian_noise.rng import component_seed
from gwmock_newtonian_noise.twelve.backend import BACKEND_NAME, TwelveTestMassJointSimulator
from gwmock_newtonian_noise.twelve.config import TwelveTestMassConfig
from gwmock_newtonian_noise.version import __version__

#: The name this class is registered under in ``[project.entry-points."gwmock.noise"]``.
ENTRY_POINT_NAME = "newtonian_body12_et"
#: Component names of the composite. With the position they fix each component's seed, so they must not change
#: when a curve or a configuration does.
INSTRUMENT_COMPONENT = "instrument"
NEWTONIAN_COMPONENT = BACKEND_NAME
#: ``low_frequency_cutoff`` in hertz when none is given (the default of the Newtonian-noise backend).
DEFAULT_LOW_FREQUENCY_CUTOFF = 1.0


class _InstrumentNoise:
    """Independent colored Gaussian noise per interferometer, each from its own PSD file.

    gwmock-noise's colored simulator takes one curve for all the channels it generates, so one simulator per
    interferometer is held here and the seed of each is derived from the component seed and the detector name.
    """

    def __init__(  # noqa: PLR0913 -- one keyword per input of the component.
        self,
        psd_files: Mapping[str, Path],
        *,
        detectors: list[str],
        duration: float,
        sampling_frequency: float,
        seed: int | None,
        low_frequency_cutoff: float,
    ) -> None:
        """Build one colored simulator per detector (the files are read here).

        Args:
            psd_files: Detector name to the PSD file of its instrument noise.
            detectors: The detector names, in output order.
            duration: Nominal duration in seconds.
            sampling_frequency: Sampling frequency in hertz.
            seed: Seed of the component, or ``None``.
            low_frequency_cutoff: Lowest generated frequency in hertz.
        """
        self.detectors = list(detectors)
        self.duration = duration
        self.sampling_frequency = sampling_frequency
        self.seed = seed
        self._psd_files = {name: Path(psd_files[name]) for name in self.detectors}
        self._low_frequency_cutoff = low_frequency_cutoff
        self._simulators = {
            name: ColoredNoiseSimulator(
                psd_file=self._psd_files[name],
                detectors=[name],
                duration=duration,
                sampling_frequency=sampling_frequency,
                low_frequency_cutoff=low_frequency_cutoff,
            )
            for name in self.detectors
        }

    def _seed_of(self, name: str, seed: int | None) -> int | None:
        """Return the seed of one detector's simulator: derived from the component seed and the name alone."""
        if seed is None:
            return None
        return component_seed(seed, index=0, simulator_name=name)

    def generate(
        self, duration: float, sampling_frequency: float, detectors: list[str], seed: int | None = None
    ) -> dict[str, np.ndarray]:
        """Generate the instrument noise of every detector; an integer ``seed`` restarts, ``None`` continues."""
        self.duration, self.sampling_frequency = duration, sampling_frequency
        if seed is not None:
            self.seed = seed
        return {
            name: self._simulators[name].generate(duration, sampling_frequency, [name], seed=self._seed_of(name, seed))[
                name
            ]
            for name in detectors
        }

    def generate_stream(
        self, chunk_duration: float, sampling_frequency: float, detectors: list[str], seed: int | None = None
    ) -> Iterator[dict[str, np.ndarray]]:
        """Yield consecutive chunks of the instrument noise of every detector."""
        self.duration, self.sampling_frequency = chunk_duration, sampling_frequency
        if seed is not None:
            self.seed = seed
        streams = {
            name: self._simulators[name].generate_stream(
                chunk_duration, sampling_frequency, [name], seed=self._seed_of(name, seed)
            )
            for name in detectors
        }
        while True:
            yield {name: next(stream)[name] for name, stream in streams.items()}

    @property
    def metadata(self) -> dict[str, Any]:
        """Return the metadata of the component and of each detector's simulator."""
        return {
            "implementation": INSTRUMENT_COMPONENT,
            "duration": self.duration,
            "sampling_frequency": self.sampling_frequency,
            "detectors": list(self.detectors),
            "seed": self.seed,
            INSTRUMENT_COMPONENT: {
                "psd_files": {name: str(path) for name, path in self._psd_files.items()},
                "low_frequency_cutoff": self._low_frequency_cutoff,
                "simulators": {name: simulator.metadata for name, simulator in self._simulators.items()},
            },
        }


def _newtonian_config(nn_config: TwelveTestMassConfig | Mapping[str, Any] | str | Path) -> TwelveTestMassConfig | Path:
    """Return the configuration object, or the path of its YAML file (read, with its curve files, by the backend)."""
    if isinstance(nn_config, TwelveTestMassConfig):
        return nn_config
    if isinstance(nn_config, str | Path):
        return Path(nn_config)
    if isinstance(nn_config, Mapping):
        return TwelveTestMassConfig.model_validate(dict(nn_config))
    raise TypeError(
        f"nn_config must be a TwelveTestMassConfig, a mapping or a YAML path, got {type(nn_config).__name__}."
    )


class NewtonianNoiseWithInstrument:
    """Instrument noise plus correlated twelve-test-mass Newtonian noise, as one ``gwmock.noise`` backend.

    Satisfies :class:`gwmock_noise.simulators.protocol.NoiseSimulator`: ``generate`` and ``generate_stream``
    return a dictionary from detector name to strain array. A call with an integer ``seed`` restarts both
    components from sample zero; the composite's ``generate`` without a seed restarts from the constructor seed,
    whereas ``generate_stream`` continues from the end of the previous chunk (the composite's own stream would
    repeat its first chunk). The Newtonian noise does not depend on the chunking. The instrument noise
    does not either when the chunk length is a multiple of 32 s (half of the 64 s crossfade window of
    gwmock-noise's colored simulator); other chunk lengths give valid noise but different samples than one long
    call. ``generate`` and ``generate_stream`` share the components' state, so use one of them per run.
    """

    def __init__(  # noqa: PLR0913 -- the keyword arguments are the ``noise.arguments`` of a gwmock file.
        self,
        *,
        nn_config: TwelveTestMassConfig | Mapping[str, Any] | str | Path,
        instrument_psd_files: Mapping[str, str | Path],
        detectors: Sequence[str],
        duration: float,
        sampling_frequency: float,
        seed: int | None = None,
        low_frequency_cutoff: float | None = None,
        block_duration: float | None = None,
    ) -> None:
        """Build the two components and the composite.

        Args:
            nn_config: Configuration of the twelve-test-mass model: the object, a mapping holding its fields,
                or the path of a YAML file (relative curve files in it refer to the file's directory).
            instrument_psd_files: Detector name to a two-column file (frequency in hertz, strain PSD in
                1/Hz) with the instrument noise of that interferometer, without the Newtonian noise.
            detectors: The three channel names, in the order of the model's interferometers (the first name
                labels the first interferometer); names that gwmock accepts, such as ``E1``, ``E2``, ``E3``, are
                the usual choice. Also the keys of ``instrument_psd_files``.
            duration: Nominal duration in seconds of one ``generate`` call.
            sampling_frequency: Sampling frequency in hertz.
            seed: Integer seed of the run, or ``None`` for fresh entropy.
            low_frequency_cutoff: Frequency in hertz below which both components are zero; default 1 Hz. Choose it at
                least 1 Hz below the band of interest.
            block_duration: Block length in seconds of the Newtonian-noise synthesis (at least 64 s, the
                default); it sets the frequency resolution ``1 / block_duration``.

        Raises:
            TypeError: If ``nn_config`` has an unsupported type.
            ValueError: If there are not three distinct detector names, if the PSD files are not given for
                exactly these detectors, or on an invalid argument of a component.
        """
        detector_names = list(detectors)
        newtonian_config = _newtonian_config(nn_config)
        self._newtonian = TwelveTestMassJointSimulator(
            newtonian_config,
            sampling_frequency=sampling_frequency,
            detectors=detector_names,
            seed=None,
            synthesis="seamless",
            block_duration=block_duration,
            low_frequency_cutoff=low_frequency_cutoff,
        )
        if set(instrument_psd_files) != set(detector_names):
            raise ValueError(
                f"instrument_psd_files must name exactly the detectors {detector_names}, got {sorted(instrument_psd_files)}."
            )
        cutoff = DEFAULT_LOW_FREQUENCY_CUTOFF if low_frequency_cutoff is None else float(low_frequency_cutoff)
        self._instrument = _InstrumentNoise(
            {name: Path(path) for name, path in instrument_psd_files.items()},
            detectors=detector_names,
            duration=duration,
            sampling_frequency=sampling_frequency,
            seed=seed,
            low_frequency_cutoff=cutoff,
        )
        self._nn_component = StrainOnlyAdapter(self._newtonian)
        self._components: list[tuple[str, NoiseSimulator]] = [
            (INSTRUMENT_COMPONENT, self._instrument),
            (NEWTONIAN_COMPONENT, self._nn_component),
        ]
        self._composite = CompositeNoiseSimulator(
            self._components,
            detectors=detector_names,
            duration=duration,
            sampling_frequency=sampling_frequency,
            seed=seed,
        )
        self._fixed_sampling_frequency = float(sampling_frequency)
        self._block_duration = self._newtonian.metadata[BACKEND_NAME]["block_duration"]

    @property
    def duration(self) -> float:
        """Duration in seconds of the last (or the nominal) ``generate`` call."""
        return self._composite.duration

    @property
    def sampling_frequency(self) -> float:
        """Sampling frequency in hertz."""
        return self._composite.sampling_frequency

    @property
    def detectors(self) -> list[str]:
        """Channel names in output order."""
        return self._composite.detectors

    @property
    def seed(self) -> int | None:
        """Seed of the run."""
        return self._composite.seed

    def _check_request(self, sampling_frequency: float, detectors: list[str]) -> None:
        """Raise ``ValueError`` if a call changes the sampling frequency or the detector set."""
        if sampling_frequency != self._fixed_sampling_frequency:
            raise ValueError(
                "Changing the sampling frequency after construction is unsupported "
                f"(configured: {self._fixed_sampling_frequency} Hz, requested: {sampling_frequency} Hz)."
            )
        if sorted(detectors) != sorted(self._composite.detectors):
            raise ValueError(
                "Changing the detector set after construction is unsupported "
                f"(configured: {sorted(self._composite.detectors)}, requested: {sorted(detectors)})."
            )

    def generate(
        self, duration: float, sampling_frequency: float, detectors: list[str], seed: int | None = None
    ) -> dict[str, np.ndarray]:
        """Generate the instrument noise plus the Newtonian noise, restarting both from sample zero.

        Args:
            duration: Duration in seconds.
            sampling_frequency: Sampling frequency in hertz; must equal the configured one.
            detectors: Channel names; must be the configured ones.
            seed: Integer seed, or ``None`` for the constructor seed.

        Returns:
            Detector name to strain array.

        Raises:
            ValueError: If the sampling frequency or the detector set differs from the configured one.
        """
        self._check_request(sampling_frequency, list(detectors))
        return self._composite.generate(duration, sampling_frequency, list(detectors), seed)

    def generate_stream(
        self, chunk_duration: float, sampling_frequency: float, detectors: list[str], seed: int | None = None
    ) -> Iterator[dict[str, np.ndarray]]:
        """Yield consecutive chunks of the instrument noise plus the Newtonian noise.

        The component seeds are those of :meth:`generate`. Each component continues from the end of its
        previous chunk. The concatenated chunks equal one long :meth:`generate` call for the Newtonian noise
        whatever the chunk length, and for the instrument noise when the chunk length is a multiple of 32 s.

        Args:
            chunk_duration: Duration in seconds of each chunk.
            sampling_frequency: Sampling frequency in hertz; must equal the configured one.
            detectors: Channel names; must be the configured ones.
            seed: Integer seed of the first chunk, or ``None`` for the constructor seed.

        Yields:
            Detector name to strain array, one per chunk.

        Raises:
            ValueError: If the sampling frequency or the detector set differs from the configured one.
        """
        names = list(detectors)
        self._check_request(sampling_frequency, names)
        run_seed = self._composite.seed if seed is None else seed
        self._composite.seed = run_seed
        self._composite.duration, self._composite.sampling_frequency = chunk_duration, sampling_frequency
        self._composite.detectors = names
        streams = [
            component.generate_stream(
                chunk_duration,
                sampling_frequency,
                names,
                seed=None if run_seed is None else component_seed(run_seed, index=index, simulator_name=name),
            )
            for index, (name, component) in enumerate(self._components)
        ]
        while True:
            instrument, newtonian = (next(stream) for stream in streams)
            yield {
                name: np.asarray(instrument[name], dtype=float) + np.asarray(newtonian[name], dtype=float)
                for name in names
            }

    @property
    def metadata(self) -> dict[str, Any]:
        """Return the metadata of the composite and of both components, with the Newtonian-noise provenance."""
        newtonian = self._newtonian.metadata[BACKEND_NAME]
        return {
            **self._composite.metadata,
            ENTRY_POINT_NAME: {
                "package_version": __version__,
                "components": [name for name, _ in self._components],
                "instrument_psd_files": dict(self._instrument.metadata[INSTRUMENT_COMPONENT]["psd_files"]),
                "config_hash": newtonian["config_hash"],
                "engine": newtonian["engine"],
                "preset": newtonian["preset"],
                "provisional": newtonian["provisional"],
                "synthesis": newtonian["synthesis"],
                "block_duration": self._block_duration,
                "low_frequency_cutoff": newtonian["low_frequency_cutoff"],
                "frequency_resolution": newtonian["frequency_resolution"],
            },
        }


__all__ = ["ENTRY_POINT_NAME", "NewtonianNoiseWithInstrument"]
