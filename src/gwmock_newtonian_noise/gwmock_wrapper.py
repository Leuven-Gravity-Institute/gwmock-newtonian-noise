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

``mode="lfhf"`` adds a high-frequency (HF) noise stream and optionally an uncorrelated cavern-acoustic term, and
combines them with the low-frequency (LF) stream (instrument + Newtonian + acoustic) by inverse-noise weights
computed once per run from that run's own spectra: see :mod:`gwmock_newtonian_noise.combination` for the
formulas, :meth:`NewtonianNoiseWithInstrument.weights` and
:meth:`NewtonianNoiseWithInstrument.combined_covariance` for the analytic result. The curves are read from files,
interpolated log-log onto the frequency grid of the Newtonian-noise block, and must cover the range from
``low_frequency_cutoff`` to the Nyquist frequency; the time-domain components follow gwmock-noise's own (linear)
interpolation of the same files, so give the curves on a grid fine enough that the two agree.

Both components zero their spectrum below ``low_frequency_cutoff`` and raise it over the following hertz, and the
instrument noise also falls to zero over the last hertz below the Nyquist frequency: compare spectra with the
targets in the band from ``low_frequency_cutoff + 1`` Hz up to 1 Hz below the Nyquist frequency.

At high sampling rates the cost of building the backend is the Newtonian-noise model, evaluated at every frequency
bin of one block up to the Nyquist frequency (2 ms per bin at a few hertz, about 50 ms at 1 kHz; the quadrature
engine stops converging at some kilohertz). ``nn_high_frequency_cutoff`` sets the Newtonian-noise matrix to zero
on the block grid from that frequency up (with a 1 Hz fade below it), so the model is evaluated only below it. The synthesized Newtonian noise
is then zero there at the grid frequencies (up to round-off) and approximately zero between them: the filter
interpolates between grid frequencies, see :mod:`gwmock_newtonian_noise.twelve.synthesis`. ``n_grid_points``
evaluates the model on that many log-spaced frequencies and interpolates. The instrument noise is not affected. The highest frequency
is evaluated first, so a model that cannot reach the Nyquist frequency raises :class:`ValueError` before the lower
frequencies are computed.

The covariance step is logged (logger ``gwmock_newtonian_noise.twelve.backend``, INFO): its size, progress and
time. gwmock configures only its own loggers, so the constructor gives the package logger ``gwmock_newtonian_noise``
the level, handlers and propagation of the ``gwmock`` logger when the package logger has no handler and no level
of its own and the ``gwmock`` logger has a handler; the lines then appear in gwmock's console at its verbosity. A
package logger configured by the user is left alone.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from gwmock_noise import ColoredNoiseSimulator
from gwmock_noise.simulators.composite import CompositeNoiseSimulator
from gwmock_noise.simulators.protocol import NoiseSimulator

from gwmock_newtonian_noise._sampling import sample_count
from gwmock_newtonian_noise.adapter import StrainOnlyAdapter
from gwmock_newtonian_noise.combination import (
    ZeroPhaseCombiner,
    combined_covariance,
    combined_stream,
    interpolate_psd,
    lf_total_psd,
    lfhf_weights,
)
from gwmock_newtonian_noise.rng import component_seed
from gwmock_newtonian_noise.twelve.backend import BACKEND_NAME, TwelveTestMassJointSimulator
from gwmock_newtonian_noise.twelve.config import TwelveTestMassConfig
from gwmock_newtonian_noise.utils.log import share_logger_with
from gwmock_newtonian_noise.version import __version__

#: The name this class is registered under in ``[project.entry-points."gwmock.noise"]``.
ENTRY_POINT_NAME = "newtonian_body12_et"
#: Component names of the composite. With the position they fix each component's seed, so they must not change
#: when a curve or a configuration does.
INSTRUMENT_COMPONENT = "instrument"
NEWTONIAN_COMPONENT = BACKEND_NAME
#: The extra components of ``mode="lfhf"``, appended after the two above so that their seeds do not move.
HF_COMPONENT = "instrument_hf"
CAVERN_COMPONENT = "cavern_acoustic"
#: The two modes: the sum of instrument and Newtonian noise, or the inverse-noise LF/HF combination.
MODES = ("lf", "lfhf")
#: Number of corners (and of interferometers) of the ET-Delta model.
N_CORNERS = 3
#: ``low_frequency_cutoff`` in hertz when none is given (the default of the Newtonian-noise backend).
DEFAULT_LOW_FREQUENCY_CUTOFF = 1.0
#: The logger of this package, parent of every module logger in it.
PACKAGE_LOGGER = "gwmock_newtonian_noise"
#: The logger gwmock's command line configures (console handler, verbosity, ``propagate = False``).
GWMOCK_LOGGER = "gwmock"


class _InstrumentNoise:
    """Independent colored Gaussian noise per interferometer, each from its own PSD file (instrument, HF or cavern).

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
        name: str = INSTRUMENT_COMPONENT,
    ) -> None:
        """Build one colored simulator per detector (the files are read here).

        Args:
            psd_files: Detector name to the PSD file of its noise.
            detectors: The detector names, in output order.
            duration: Nominal duration in seconds.
            sampling_frequency: Sampling frequency in hertz.
            seed: Seed of the component, or ``None``.
            low_frequency_cutoff: Lowest generated frequency in hertz.
            name: The component name recorded in the metadata.
        """
        self.name = name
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
            "implementation": self.name,
            "duration": self.duration,
            "sampling_frequency": self.sampling_frequency,
            "detectors": list(self.detectors),
            "seed": self.seed,
            self.name: {
                "psd_files": {name: str(path) for name, path in self._psd_files.items()},
                "low_frequency_cutoff": self._low_frequency_cutoff,
                "simulators": {name: simulator.metadata for name, simulator in self._simulators.items()},
            },
        }


def _newtonian_config(nn_config: TwelveTestMassConfig | Mapping[str, Any] | str | Path) -> TwelveTestMassConfig:
    """Return the configuration object (a YAML path is read here, with its curve files)."""
    if isinstance(nn_config, TwelveTestMassConfig):
        return nn_config
    if isinstance(nn_config, str | Path):
        return TwelveTestMassConfig.from_yaml_file(Path(nn_config))
    if isinstance(nn_config, Mapping):
        return TwelveTestMassConfig.model_validate(dict(nn_config))
    raise TypeError(
        f"nn_config must be a TwelveTestMassConfig, a mapping or a YAML path, got {type(nn_config).__name__}."
    )


def _corner_kappa(kappa: float | Sequence[float] | None) -> tuple[float, ...] | None:
    """Return the amplitude mitigation factor of each corner (a scalar applies to all three), or ``None``."""
    if kappa is None:
        return None
    values = (kappa,) * N_CORNERS if isinstance(kappa, int | float) else tuple(kappa)
    if len(values) != N_CORNERS or isinstance(kappa, bool):
        raise ValueError(f"kappa must be one number or {N_CORNERS} numbers (one per corner), got {kappa!r}.")
    if not all(isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) and v > 0.0 for v in values):
        raise ValueError(f"kappa must be finite and strictly positive, got {kappa!r}.")
    return tuple(float(v) for v in values)


def _apply_kappa(config: TwelveTestMassConfig, kappa: tuple[float, ...] | None) -> TwelveTestMassConfig:
    """Return ``config`` with the level factor ``1 / kappa^2`` of each corner; the configuration's own are kept.

    The mitigation factor is applied once, as the level factor of the corner's seismic field. A corner whose
    configuration already carries a level factor other than one cannot also get a ``kappa`` other than one.
    """
    if kappa is None or all(value == 1.0 for value in kappa):
        return config
    if config.normalisation.mode != "none":
        raise ValueError("kappa has no effect with a normalisation (it rescales the level last); remove one of them.")
    fields = []
    for corner, (field, value) in enumerate(zip(config.fields, kappa, strict=True)):
        if value != 1.0 and field.level_factor != 1.0:
            raise ValueError(
                f"kappa would be applied twice for corner {corner}: the configuration already has "
                f"level_factor={field.level_factor} and kappa={value}."
            )
        fields.append(field.model_copy(update={"level_factor": 1.0 / value**2}) if value != 1.0 else field)
    return config.model_copy(update={"field": tuple(fields)})


def _read_curve(path: Path, label: str) -> tuple[np.ndarray, np.ndarray]:
    """Read a two-column table (``.csv`` comma-separated, otherwise whitespace): frequency in Hz, strain PSD in 1/Hz."""
    try:
        table = np.loadtxt(path, delimiter="," if path.suffix.lower() == ".csv" else None, ndmin=2)
    except ValueError as error:
        raise ValueError(f"{label} {path} is not a numeric two-column table: {error}") from error
    if table.ndim != 2 or table.shape[1] != 2:  # noqa: PLR2004 -- frequency and PSD
        raise ValueError(f"{label} {path} must have two columns, got shape {table.shape}.")
    order = np.argsort(table[:, 0])
    return table[order, 0], table[order, 1]


def _file_sha256(path: Path) -> str:
    """Return the SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _detector_files(files: Mapping[str, str | Path], detectors: Sequence[str], label: str) -> dict[str, Path]:
    """Return ``files`` as paths, checking that they name exactly the detectors."""
    if set(files) != set(detectors):
        raise ValueError(f"{label} must name exactly the detectors {list(detectors)}, got {sorted(files)}.")
    return {name: Path(files[name]) for name in detectors}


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
        mode: Literal["lf", "lfhf"] = "lf",
        hf_psd_files: Mapping[str, str | Path] | None = None,
        cavern_psd_files: Mapping[str, str | Path] | None = None,
        a_ac: float = 0.0,
        kappa: float | Sequence[float] | None = None,
        nn_high_frequency_cutoff: float | None = None,
        n_grid_points: int | None = None,
    ) -> None:
        """Build the components and the composite.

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
            mode: ``"lf"`` (default): the sum of the instrument and the Newtonian noise. ``"lfhf"``: that sum is
                the LF stream, combined with an independent HF stream (and the acoustic term) by inverse-noise
                weights; needs ``hf_psd_files``.
            hf_psd_files: ``"lfhf"`` only: detector name to a two-column file (hertz, strain PSD in 1/Hz) of the
                HF noise of that interferometer.
            cavern_psd_files: ``"lfhf"`` only: detector name to a two-column file of the cavern-acoustic strain
                PSD ``S_cav`` of that interferometer, with its own mitigation already applied. The term is
                independent per interferometer and of every other noise; its amplitude is ``a_ac``.
            a_ac: ``"lfhf"`` only: amplitude of the cavern-acoustic term, any finite value ``>= 0`` (the PSD is
                ``a_ac**2 S_cav``); 0 (default) gives the same samples as a run without ``cavern_psd_files``.
            kappa: Amplitude mitigation factor of the seismic field, one number or one per corner (the corner
                order of the configuration); the level of the corner is divided by ``kappa**2``. Default
                ``None``: no mitigation (a factor of one, never an assumed one of three). It is applied once,
                as the corner's ``level_factor``, so it cannot be combined with a ``level_factor`` other than
                one in the configuration, nor with a normalisation of the configuration.
            nn_high_frequency_cutoff: Frequency in hertz at and above which the Newtonian-noise matrix is zero on
                the block grid (the samples follow it exactly at the grid frequencies and approximately between
                them); its amplitude falls over the last hertz below it. More than 2 Hz above ``low_frequency_cutoff`` and at
                most the Nyquist frequency. Default ``None``: Newtonian noise up to the Nyquist frequency. Take it
                where the Newtonian noise is far below the instrument noise (for example 200 Hz); it is the
                setting that makes high sampling rates affordable.
            n_grid_points: Evaluate the Newtonian-noise model on this many log-spaced frequencies between the
                two cutoffs and interpolate onto the block grid (at least four); default ``None``: every bin
                (exact). 1024 points with a 200 Hz cutoff cost a few seconds; check a coarse grid against the
                exact one for your configuration.

        Raises:
            TypeError: If ``nn_config`` has an unsupported type.
            ValueError: If there are not three distinct detector names, if the PSD files are not given for
                exactly these detectors, on an invalid ``mode``, ``a_ac`` or ``kappa``, if an option belongs to
                the other mode, if a curve does not cover ``low_frequency_cutoff`` to the Nyquist frequency, on
                an invalid argument of a component, or if the Newtonian-noise model cannot be evaluated at a
                frequency below the Nyquist frequency (or ``nn_high_frequency_cutoff``).
        """
        detector_names = list(detectors)
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}.")
        if mode == "lf" and (hf_psd_files is not None or cavern_psd_files is not None or a_ac != 0.0):
            raise ValueError("hf_psd_files, cavern_psd_files and a_ac apply to mode='lfhf' only.")
        if mode == "lfhf" and hf_psd_files is None:
            raise ValueError("mode='lfhf' needs hf_psd_files.")
        if cavern_psd_files is None and a_ac != 0.0:
            raise ValueError("a_ac needs cavern_psd_files.")
        if not (isinstance(a_ac, int | float) and not isinstance(a_ac, bool) and math.isfinite(a_ac) and a_ac >= 0.0):
            raise ValueError(f"a_ac must be a finite number >= 0, got {a_ac!r}.")
        share_logger_with(PACKAGE_LOGGER, GWMOCK_LOGGER)
        newtonian_config = _apply_kappa(_newtonian_config(nn_config), _corner_kappa(kappa))
        self._kappa = None if kappa is None else _corner_kappa(kappa)
        self._level_factor = tuple(field.level_factor for field in newtonian_config.fields)
        self._newtonian = TwelveTestMassJointSimulator(
            newtonian_config,
            sampling_frequency=sampling_frequency,
            detectors=detector_names,
            seed=None,
            synthesis="seamless",
            block_duration=block_duration,
            low_frequency_cutoff=low_frequency_cutoff,
            high_frequency_cutoff=nn_high_frequency_cutoff,
            n_grid_points=n_grid_points,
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
            # The protocol declares its attributes as writable, and the adapter's are read-only properties. The
            # composite only calls ``generate`` and reads ``metadata``.
            (NEWTONIAN_COMPONENT, cast("NoiseSimulator", self._nn_component)),
        ]
        self._mode = mode
        self._detector_names = detector_names
        self._a_ac = float(a_ac)
        self._combiner: ZeroPhaseCombiner | None = None
        self._cavern: _InstrumentNoise | None = None
        self._lfhf: dict[str, Any] = {}
        if mode == "lfhf":
            self._setup_lfhf(
                hf_psd_files=hf_psd_files or {},
                cavern_psd_files=cavern_psd_files,
                instrument_psd_files=instrument_psd_files,
                seed=seed,
                duration=duration,
                sampling_frequency=sampling_frequency,
                cutoff=cutoff,
            )
        self._composite = CompositeNoiseSimulator(
            self._components,
            detectors=detector_names,
            duration=duration,
            sampling_frequency=sampling_frequency,
            seed=seed,
        )
        self._fixed_sampling_frequency = float(sampling_frequency)
        self._block_duration = self._newtonian.metadata[BACKEND_NAME]["block_duration"]

    def _setup_lfhf(  # noqa: PLR0913 -- the inputs of the extra components.
        self,
        *,
        hf_psd_files: Mapping[str, str | Path],
        cavern_psd_files: Mapping[str, str | Path] | None,
        instrument_psd_files: Mapping[str, str | Path],
        seed: int | None,
        duration: float,
        sampling_frequency: float,
        cutoff: float,
    ) -> None:
        """Add the HF (and acoustic) components and design the weights from this run's spectra."""
        names = self._detector_names
        hf_files = _detector_files(hf_psd_files, names, "hf_psd_files")
        cavern_files = (
            None if cavern_psd_files is None else _detector_files(cavern_psd_files, names, "cavern_psd_files")
        )
        instrument_files = _detector_files(instrument_psd_files, names, "instrument_psd_files")
        common = {
            "detectors": names,
            "duration": duration,
            "sampling_frequency": sampling_frequency,
            "seed": seed,
            "low_frequency_cutoff": cutoff,
        }
        self._hf = _InstrumentNoise(hf_files, name=HF_COMPONENT, **common)
        self._components.append((HF_COMPONENT, self._hf))
        if cavern_files is not None and self._a_ac > 0.0:
            self._cavern = _InstrumentNoise(cavern_files, name=CAVERN_COMPONENT, **common)
            self._components.append((CAVERN_COMPONENT, self._cavern))

        # The spectra of this run on the frequency grid of the Newtonian-noise block (clamped to the cutoff below
        # it, where every stream is zero anyway, so that the weights stay continuous).
        covariance = self._newtonian.covariance()
        grid = np.maximum(covariance.frequencies, cutoff)

        def curves(files: Mapping[str, Path], label: str) -> np.ndarray:
            return np.stack(
                [interpolate_psd(grid, *_read_curve(files[n], label), label=f"{label} {n}") for n in names], axis=1
            )

        s_instrument = curves(instrument_files, "instrument_psd_files")
        s_hf = curves(hf_files, "hf_psd_files")
        s_cavern = None if cavern_files is None else curves(cavern_files, "cavern_psd_files")
        self._frequencies = covariance.frequencies
        self._c_nn = covariance.matrix
        self._s_instrument, self._s_hf, self._s_cavern = s_instrument, s_hf, s_cavern
        s_lf = lf_total_psd(self._c_nn, s_instrument, s_cavern, self._a_ac)
        self._w_lf, self._w_hf = lfhf_weights(s_lf, s_hf)
        block_samples = sample_count(
            self._newtonian.metadata[BACKEND_NAME]["block_duration"], sampling_frequency, "block_duration"
        )
        self._combiner = ZeroPhaseCombiner(self._w_lf, self._w_hf, block_samples)
        self._lfhf = {
            "hf_psd_files": {n: str(p) for n, p in hf_files.items()},
            "cavern_psd_files": None if cavern_files is None else {n: str(p) for n, p in cavern_files.items()},
            "file_sha256": {
                "instrument": {n: _file_sha256(p) for n, p in instrument_files.items()},
                "hf": {n: _file_sha256(p) for n, p in hf_files.items()},
                "cavern": None if cavern_files is None else {n: _file_sha256(p) for n, p in cavern_files.items()},
            },
            "a_ac": self._a_ac,
            "weights_sha256": hashlib.sha256(
                np.ascontiguousarray(np.stack([self._w_lf, self._w_hf])).tobytes()
            ).hexdigest(),
        }

    def weights(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(frequencies, w_LF, w_HF)``: the weights of this run, ``(F,)`` and two ``(F, 3)`` arrays.

        They are on the frequency grid of the Newtonian-noise block (``F = B // 2 + 1`` bins) and follow from
        the spectra this run was built with (``mode="lfhf"`` only).

        Raises:
            ValueError: In ``mode="lf"``.
        """
        if self._combiner is None:
            raise ValueError("weights exist in mode='lfhf' only.")
        return self._frequencies.copy(), self._w_lf.copy(), self._w_hf.copy()

    def combined_covariance(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(frequencies, C_comb)``: the analytic channel matrix ``(F, 3, 3)`` of the combined output.

        The matrix is that of :func:`gwmock_newtonian_noise.combination.combined_covariance` for the inputs of
        this run, on the frequency grid of the Newtonian-noise block, with the Newtonian-noise matrix the
        process actually has (after ``kappa``, the low-frequency ramp and the fade below
        ``nn_high_frequency_cutoff``). The output samples match it from
        ``low_frequency_cutoff + 1`` Hz to 1 Hz below the Nyquist frequency.

        Raises:
            ValueError: In ``mode="lf"``.
        """
        if self._combiner is None:
            raise ValueError("the combined covariance exists in mode='lfhf' only.")
        matrix = combined_covariance(self._c_nn, self._s_instrument, self._s_hf, self._s_cavern, self._a_ac)
        return self._frequencies.copy(), matrix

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

        In ``mode="lfhf"`` this is the first chunk of :meth:`generate_stream` (one call computes the filter's
        lookahead beyond ``duration`` too, about half a block of samples, and discards it).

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
        if self._combiner is not None:
            return next(self.generate_stream(duration, sampling_frequency, list(detectors), seed))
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
        if self._combiner is None:
            while True:
                instrument, newtonian = (next(stream) for stream in streams)
                yield {
                    name: np.asarray(instrument[name], dtype=float) + np.asarray(newtonian[name], dtype=float)
                    for name in names
                }
        yield from self._combined_chunks(
            streams, names, sample_count(chunk_duration, sampling_frequency, "chunk_duration")
        )

    def _combined_chunks(
        self, streams: list[Iterator[dict[str, np.ndarray]]], names: list[str], chunk_samples: int
    ) -> Iterator[dict[str, np.ndarray]]:
        """Yield the LF/HF combination of the component streams, per detector, in the order of ``names``."""
        order = self._detector_names
        cavern = self._cavern is not None
        factor = self._a_ac

        def stack(chunk: dict[str, np.ndarray]) -> np.ndarray:
            return np.array([np.asarray(chunk[name], dtype=float) for name in order])

        def pairs() -> Iterator[tuple[np.ndarray, np.ndarray]]:
            while True:
                chunks = [next(stream) for stream in streams]
                low = stack(chunks[0]) + stack(chunks[1])
                if cavern:
                    low = low + factor * stack(chunks[3])
                yield low, stack(chunks[2])

        assert self._combiner is not None  # noqa: S101 -- narrows the type; set whenever this is called.
        for block in combined_stream(self._combiner, pairs(), chunk_samples):
            yield {name: block[order.index(name)] for name in names}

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
                "nn_high_frequency_cutoff": newtonian["high_frequency_cutoff"],
                "n_grid_points": newtonian["n_grid_points"],
                "frequency_resolution": newtonian["frequency_resolution"],
                "mode": self._mode,
                "kappa": None if self._kappa is None else list(self._kappa),
                "level_factor": list(self._level_factor),
                **({"lfhf": self._lfhf} if self._combiner is not None else {}),
            },
        }


__all__ = ["ENTRY_POINT_NAME", "NewtonianNoiseWithInstrument"]
