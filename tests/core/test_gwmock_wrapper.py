"""Tests of the ``newtonian_body12_et`` gwmock noise backend: resolution, seeds, spectra, streaming and metadata."""

from __future__ import annotations

import copy
import json
import logging
import subprocess
import sys
import textwrap
from importlib import metadata as importlib_metadata
from pathlib import Path

import numpy as np
import pytest
from gwmock_noise.simulators.protocol import NoiseSimulator
from scipy.signal import csd, welch

from gwmock_newtonian_noise.adapter import StrainOnlyAdapter
from gwmock_newtonian_noise.gwmock_wrapper import (
    ENTRY_POINT_NAME,
    INSTRUMENT_COMPONENT,
    NEWTONIAN_COMPONENT,
    NewtonianNoiseWithInstrument,
)
from gwmock_newtonian_noise.rng import component_seed
from gwmock_newtonian_noise.twelve import TwelveTestMassConfig
from gwmock_newtonian_noise.twelve.backend import TwelveTestMassJointSimulator

pytestmark = pytest.mark.unit

DATA = Path(__file__).resolve().parent.parent / "data"
FS = 32.0
DETECTORS = ["ET1", "ET2", "ET3"]
#: One file per interferometer, with three different curves: a flat one, a power law and a lower flat one.
PSD_FILES = {
    "ET1": DATA / "instrument_psd_flat_high.txt",
    "ET2": DATA / "instrument_psd_power_law.txt",
    "ET3": DATA / "instrument_psd_flat_low.txt",
}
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


def _nn_config() -> TwelveTestMassConfig:
    return TwelveTestMassConfig.model_validate(copy.deepcopy(SITE))


def _wrapper(*, seed: int | None = 7, duration: float = 64.0, files=None, **kwargs) -> NewtonianNoiseWithInstrument:
    kwargs.setdefault("nn_config", _nn_config())
    return NewtonianNoiseWithInstrument(
        instrument_psd_files=PSD_FILES if files is None else files,
        detectors=DETECTORS,
        duration=duration,
        sampling_frequency=FS,
        seed=seed,
        **kwargs,
    )


@pytest.fixture
def wrapper() -> NewtonianNoiseWithInstrument:
    """A freshly constructed backend (a seeded call records its seed on the instance)."""
    return _wrapper()


def _scaled_file(tmp_path: Path, source: Path, factor: float, name: str) -> Path:
    table = np.loadtxt(source)
    table[:, 1] *= factor
    path = tmp_path / name
    np.savetxt(path, table)
    return path


class TestRegistration:
    """The backend is registered under the gwmock entry-point group and satisfies gwmock's noise contract."""

    def test_entry_point_loads_the_class_without_gwmock(self) -> None:
        """The ``gwmock.noise`` entry point names the class; resolving it does not need gwmock."""
        points = [p for p in importlib_metadata.entry_points(group="gwmock.noise") if p.name == ENTRY_POINT_NAME]
        assert len(points) == 1
        assert points[0].load() is NewtonianNoiseWithInstrument

    def test_satisfies_the_noise_protocol_and_the_attribute_contract(self, wrapper) -> None:
        """The attributes and callables gwmock's validator checks are present with the expected types."""
        assert isinstance(wrapper, NoiseSimulator)
        assert isinstance(wrapper.duration, int | float)
        assert isinstance(wrapper.sampling_frequency, int | float)
        assert isinstance(wrapper.detectors, list)
        assert wrapper.seed is None or isinstance(wrapper.seed, int)
        assert isinstance(wrapper.metadata, dict)
        assert callable(wrapper.generate)
        assert callable(wrapper.generate_stream)

    def test_gwmock_resolves_and_validates_the_backend(self) -> None:
        """Gwmock's own ``instantiate_backend`` resolves the entry point and accepts the instance."""
        resolver = pytest.importorskip("gwmock.cli.utils.backend_resolver")
        backend = resolver.instantiate_backend(
            "noise",
            ENTRY_POINT_NAME,
            init_kwargs={
                "nn_config": SITE,
                "instrument_psd_files": {name: str(path) for name, path in PSD_FILES.items()},
                "detectors": DETECTORS,
                "duration": 64.0,
                "sampling_frequency": FS,
                "seed": 3,
            },
        )
        assert isinstance(backend, NewtonianNoiseWithInstrument)
        assert backend.detectors == DETECTORS
        assert set(backend.generate(8.0, FS, DETECTORS, seed=3)) == set(DETECTORS)

    def test_gwmock_refuses_an_unknown_name_listing_the_group(self) -> None:
        """A misspelt backend name is an error, so the registered name is the one that resolves."""
        resolver = pytest.importorskip("gwmock.cli.utils.backend_resolver")
        with pytest.raises(ValueError, match=r"gwmock\.noise"):
            resolver.resolve_backend_class("noise", "newtonian_body12_etx")


class TestImportWithoutGwmock:
    """``gwmock`` is an optional extra: nothing in the package imports it."""

    def test_package_and_wrapper_import_with_gwmock_blocked(self) -> None:
        """A fresh interpreter that refuses to import ``gwmock`` still imports the package and the wrapper."""
        program = textwrap.dedent(
            """
            import sys

            class Block:
                def find_spec(self, name, path=None, target=None):
                    if name == "gwmock" or name.startswith("gwmock."):
                        raise ImportError("gwmock is blocked")
                    return None

            sys.meta_path.insert(0, Block())
            import gwmock_newtonian_noise
            import gwmock_newtonian_noise.gwmock_wrapper as wrapper
            assert wrapper.NewtonianNoiseWithInstrument
            assert not any(m == "gwmock" or m.startswith("gwmock.") for m in sys.modules)
            """
        )
        result = subprocess.run(  # noqa: S603 -- runs this interpreter on a fixed program
            [sys.executable, "-c", program], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stderr


class TestConstruction:
    """The constructor accepts the three forms of the Newtonian-noise configuration and checks the names."""

    def test_accepts_object_mapping_and_yaml_path(self, tmp_path) -> None:
        """The three forms of ``nn_config`` give the same Newtonian-noise covariance hash."""
        path = tmp_path / "nn.yaml"
        path.write_text(_nn_config().to_yaml(), encoding="utf-8")
        hashes = {
            _wrapper(nn_config=config).metadata[ENTRY_POINT_NAME]["config_hash"]
            for config in (_nn_config(), copy.deepcopy(SITE), path, str(path))
        }
        assert len(hashes) == 1

    def test_unsupported_config_type_raises(self) -> None:
        """A number is neither a configuration, a mapping nor a path."""
        with pytest.raises(TypeError, match="nn_config"):
            _wrapper(nn_config=3.0)

    def test_detector_names_must_be_three_distinct_names(self) -> None:
        """Two names, or a repeated name, raise before anything is generated."""
        for names in (["ET1", "ET2"], ["ET1", "ET1", "ET2"]):
            with pytest.raises(ValueError, match="detectors"):
                NewtonianNoiseWithInstrument(
                    nn_config=_nn_config(),
                    instrument_psd_files=dict.fromkeys(names, PSD_FILES["ET1"]),
                    detectors=names,
                    duration=8.0,
                    sampling_frequency=FS,
                )

    def test_psd_files_must_name_the_detectors(self) -> None:
        """A missing or an extra detector in the PSD mapping is an error."""
        with pytest.raises(ValueError, match="instrument_psd_files"):
            _wrapper(files={"ET1": PSD_FILES["ET1"], "ET2": PSD_FILES["ET2"]})
        with pytest.raises(ValueError, match="instrument_psd_files"):
            _wrapper(files={**PSD_FILES, "ET4": PSD_FILES["ET1"]})

    def test_missing_psd_file_raises(self, tmp_path) -> None:
        """A PSD file that does not exist fails at construction."""
        with pytest.raises(FileNotFoundError):
            _wrapper(files={**PSD_FILES, "ET1": tmp_path / "absent.txt"})

    def test_names_label_the_interferometers_in_order(self) -> None:
        """Other names (the ones gwmock accepts) label the same three channels: the first name is the first one."""
        names = ["E1", "E2", "E3"]
        zero = DATA / "instrument_psd_zero.txt"
        relabelled = NewtonianNoiseWithInstrument(
            nn_config=_nn_config(),
            instrument_psd_files=dict.fromkeys(names, zero),
            detectors=names,
            duration=8.0,
            sampling_frequency=FS,
            seed=2,
        )
        reference = _wrapper(seed=2, duration=8.0, files=dict.fromkeys(DETECTORS, zero))
        a = relabelled.generate(8.0, FS, names, seed=2)
        b = reference.generate(8.0, FS, DETECTORS, seed=2)
        assert relabelled.detectors == names
        for new, old in zip(names, DETECTORS, strict=True):
            np.testing.assert_array_equal(a[new], b[old])

    def test_nn_options_reach_the_backend(self) -> None:
        """``low_frequency_cutoff`` and ``block_duration`` are those of the Newtonian-noise synthesis."""
        provenance = _wrapper(low_frequency_cutoff=1.5, block_duration=128.0).metadata[ENTRY_POINT_NAME]
        assert provenance["low_frequency_cutoff"] == 1.5
        assert provenance["block_duration"] == 128.0
        assert provenance["frequency_resolution"] == FS / (128.0 * FS)
        with pytest.raises(ValueError, match="block_duration"):
            _wrapper(block_duration=32.0)

    def test_request_must_match_the_configuration(self, wrapper) -> None:
        """A call that changes the sampling frequency or the detector set is refused."""
        with pytest.raises(ValueError, match="sampling frequency"):
            wrapper.generate(8.0, 2 * FS, DETECTORS)
        with pytest.raises(ValueError, match="detector set"):
            wrapper.generate(8.0, FS, ["ET1", "ET2"])
        with pytest.raises(ValueError, match="detector set"):
            next(wrapper.generate_stream(8.0, FS, ["ET1"]))


class TestSeeds:
    """The run seed gives every component its own deterministic seed."""

    def test_same_seed_is_bit_identical_and_other_seeds_differ(self, wrapper) -> None:
        """Repeating a seed repeats every channel exactly; another seed changes every channel."""
        first = wrapper.generate(16.0, FS, DETECTORS, seed=5)
        again = wrapper.generate(16.0, FS, DETECTORS, seed=5)
        other = wrapper.generate(16.0, FS, DETECTORS, seed=6)
        for name in DETECTORS:
            np.testing.assert_array_equal(first[name], again[name])
            assert not np.array_equal(first[name], other[name])
        assert wrapper.generate(16.0, FS, DETECTORS)[DETECTORS[0]].shape == (512,)

    def test_two_instances_agree(self) -> None:
        """Equal arguments and seed give equal samples on a second instance."""
        a = _wrapper(seed=11, duration=8.0).generate(8.0, FS, DETECTORS)
        b = _wrapper(seed=11, duration=8.0).generate(8.0, FS, DETECTORS)
        for name in DETECTORS:
            np.testing.assert_array_equal(a[name], b[name])

    def test_component_seeds_are_those_of_the_composite_and_differ(self, wrapper) -> None:
        """Each component records the seed gwmock-noise's scheme derives, and the three detectors differ."""
        wrapper.generate(8.0, FS, DETECTORS, seed=9)
        components = wrapper.metadata["components"]
        assert [c["simulator"] for c in components] == [INSTRUMENT_COMPONENT, NEWTONIAN_COMPONENT]
        expected = [
            component_seed(9, index=i, simulator_name=name)
            for i, name in enumerate([INSTRUMENT_COMPONENT, NEWTONIAN_COMPONENT])
        ]
        assert [c["metadata"]["seed"] for c in components] == expected
        assert expected[0] != expected[1]
        detector_seeds = [
            simulator["seed"] for simulator in components[0]["metadata"][INSTRUMENT_COMPONENT]["simulators"].values()
        ]
        assert len(set(detector_seeds)) == len(DETECTORS)

    def test_newtonian_component_is_the_backend_under_its_component_seed(self) -> None:
        """With a zero instrument curve the output is the Newtonian-noise backend's, bit for bit."""
        zero = dict.fromkeys(DETECTORS, DATA / "instrument_psd_zero.txt")
        output = _wrapper(seed=13, files=zero).generate(32.0, FS, DETECTORS)
        backend = StrainOnlyAdapter(
            TwelveTestMassJointSimulator(_nn_config(), sampling_frequency=FS, seed=None, synthesis="seamless")
        )
        seed = component_seed(13, index=1, simulator_name=NEWTONIAN_COMPONENT)
        reference = backend.generate(32.0, FS, DETECTORS, seed=seed)
        for name in DETECTORS:
            np.testing.assert_array_equal(output[name], reference[name])

    def test_changing_only_the_instrument_curve_leaves_the_newtonian_noise_unchanged(self, tmp_path) -> None:
        """Quadrupling every instrument PSD doubles the instrument noise and moves nothing else."""
        zero = dict.fromkeys(DETECTORS, DATA / "instrument_psd_zero.txt")
        quadrupled = {n: _scaled_file(tmp_path, p, 4.0, f"{n}.txt") for n, p in PSD_FILES.items()}
        newtonian = _wrapper(seed=21, files=zero).generate(48.0, FS, DETECTORS)
        base = _wrapper(seed=21).generate(48.0, FS, DETECTORS)
        scaled = _wrapper(seed=21, files=quadrupled).generate(48.0, FS, DETECTORS)
        for name in DETECTORS:
            instrument = base[name] - newtonian[name]
            assert np.max(np.abs(instrument)) > 0.0
            np.testing.assert_allclose(scaled[name] - newtonian[name], 2.0 * instrument, rtol=1e-9, atol=0.0)


class TestSpectra:
    """Short-run statistics: channel PSD is instrument plus Newtonian noise, cross-spectra are Newtonian only."""

    #: Six hours at 32 Hz: 5400 non-overlapping 4 s Welch segments per channel.
    DURATION = 6 * 3600.0
    NPERSEG = 128
    BANDS = ((3.0, 4.5), (4.5, 7.0), (7.0, 10.0), (10.0, 14.0))

    @pytest.fixture(scope="class")
    @classmethod
    def run(cls):
        """One six-hour realization with the target spectra on the Welch frequency grid."""
        backend = _wrapper(seed=1234, duration=cls.DURATION)
        data = backend.generate(cls.DURATION, FS, DETECTORS, seed=1234)
        stacked = np.array([data[name] for name in DETECTORS])
        frequencies, _ = welch(stacked[0], fs=FS, nperseg=cls.NPERSEG, window="hann")
        newtonian = TwelveTestMassJointSimulator(
            _nn_config(), sampling_frequency=FS, seed=0, synthesis="seamless"
        ).covariance()
        # The Newtonian-noise matrix is given on the 64 s block grid; interpolate it to the Welch grid.
        matrix = np.empty((frequencies.size, 3, 3), dtype=complex)
        for a in range(3):
            for b in range(3):
                matrix[:, a, b] = np.interp(frequencies, newtonian.frequencies, newtonian.matrix[:, a, b].real) + 1j * (
                    np.interp(frequencies, newtonian.frequencies, newtonian.matrix[:, a, b].imag)
                )
        instrument = np.array([np.interp(frequencies, *np.loadtxt(PSD_FILES[name]).T) for name in DETECTORS])  # (3, F)
        return frequencies, stacked, matrix, instrument

    def _band(self, frequencies, low, high):
        return (frequencies >= low) & (frequencies < high)

    def test_channel_psd_is_instrument_plus_newtonian_noise(self, run) -> None:
        """The band-mean PSD of each channel matches instrument + Newtonian PSD within 5 sigma."""
        frequencies, stacked, matrix, instrument = run
        segments = stacked.shape[1] / self.NPERSEG
        for channel in range(3):
            _, estimate = welch(stacked[channel], fs=FS, nperseg=self.NPERSEG, window="hann")
            target = instrument[channel] + matrix[:, channel, channel].real
            for low, high in self.BANDS:
                band = self._band(frequencies, low, high)
                ratio = estimate[band].mean() / target[band].mean()
                # One Welch average of K independent segments has a relative standard deviation 1/sqrt(K); the
                # 50 % overlap makes the true spread smaller, so this is conservative.
                assert abs(ratio - 1.0) < 5.0 / np.sqrt(segments), (channel, low, high, ratio)

    def test_instrument_term_is_needed_where_it_matters(self, run) -> None:
        """Control: dropping the instrument term, or the Newtonian term, would fail the PSD check somewhere."""
        frequencies, stacked, matrix, instrument = run
        tolerance = 5.0 / np.sqrt(stacked.shape[1] / self.NPERSEG)
        worst_without_instrument = worst_without_newtonian = 0.0
        for channel in range(3):
            _, estimate = welch(stacked[channel], fs=FS, nperseg=self.NPERSEG, window="hann")
            newtonian = matrix[:, channel, channel].real
            for low, high in self.BANDS:
                band = self._band(frequencies, low, high)
                worst_without_instrument = max(
                    worst_without_instrument, abs(estimate[band].mean() / newtonian[band].mean() - 1.0)
                )
                worst_without_newtonian = max(
                    worst_without_newtonian, abs(estimate[band].mean() / instrument[channel][band].mean() - 1.0)
                )
        assert worst_without_instrument > 3 * tolerance
        assert worst_without_newtonian > 3 * tolerance

    def test_cross_spectra_are_the_newtonian_ones_only(self, run) -> None:
        """The band-mean cross-spectra match the Newtonian-noise ones (real and imaginary part) within 5 sigma."""
        frequencies, stacked, matrix, instrument = run
        segments = stacked.shape[1] / self.NPERSEG
        auto = np.array([instrument[c] + matrix[:, c, c].real for c in range(3)])
        strongest_signal = 0.0
        for a, b in ((0, 1), (0, 2), (1, 2)):
            _, cross = csd(stacked[a], stacked[b], fs=FS, nperseg=self.NPERSEG, window="hann")
            for low, high in self.BANDS:
                band = self._band(frequencies, low, high)
                target = matrix[band, a, b].mean()
                # Standard deviation of the real and imaginary part of a cross-spectrum average of K segments is
                # sqrt(S_a S_b / (2 K)) at most sqrt(S_a S_b / K); it is taken in the band mean of the PSDs.
                sigma = np.sqrt(auto[a][band].mean() * auto[b][band].mean() / segments)
                assert abs(cross[band].mean() - target) < 5.0 * sigma, (a, b, low, high)
                strongest_signal = max(strongest_signal, abs(target) / (5.0 * sigma))
        # The check has power: the Newtonian cross-spectrum itself is larger than the tolerance somewhere.
        assert strongest_signal > 1.0

    def test_instrument_noise_is_uncorrelated_between_detectors(self) -> None:
        """The instrument component alone has a vanishing cross-spectrum between two detectors, within 5 sigma."""
        data = _wrapper(seed=77, duration=3600.0)._instrument.generate(3600.0, FS, DETECTORS, seed=77)
        segments = data["ET1"].size / self.NPERSEG
        _, cross = csd(data["ET1"], data["ET3"], fs=FS, nperseg=self.NPERSEG, window="hann")
        _, auto1 = welch(data["ET1"], fs=FS, nperseg=self.NPERSEG, window="hann")
        _, auto3 = welch(data["ET3"], fs=FS, nperseg=self.NPERSEG, window="hann")
        frequencies = np.fft.rfftfreq(self.NPERSEG, 1.0 / FS)
        band = (frequencies >= 3.0) & (frequencies < 14.0)
        sigma = np.sqrt(auto1[band].mean() * auto3[band].mean() / segments)
        assert abs(cross[band].mean()) < 5.0 * sigma


class TestStreaming:
    """``generate_stream`` continues where it stopped, unlike the composite's own stream."""

    def test_stream_chunks_differ_and_match_one_long_call(self, wrapper) -> None:
        """Chunks of 32 s are new samples and their concatenation equals one 96 s call."""
        batch = wrapper.generate(96.0, FS, DETECTORS, seed=4)
        stream = wrapper.generate_stream(32.0, FS, DETECTORS, seed=4)
        chunks = [next(stream) for _ in range(3)]
        assert not np.array_equal(chunks[0]["ET1"], chunks[1]["ET1"])
        for name in DETECTORS:
            joined = np.concatenate([chunk[name] for chunk in chunks])
            np.testing.assert_allclose(joined, batch[name], rtol=1e-9, atol=1e-9 * np.max(np.abs(batch[name])))

    def test_composite_stream_would_repeat_its_first_chunk(self, wrapper) -> None:
        """Why the wrapper streams the components itself: the composite restarts its seed on every chunk."""
        stream = wrapper._composite.generate_stream(8.0, FS, DETECTORS, 4)
        first, second = next(stream), next(stream)
        np.testing.assert_array_equal(first["ET1"], second["ET1"])

    def test_newtonian_noise_is_independent_of_the_chunk_length(self) -> None:
        """An odd chunk length does not change the Newtonian-noise samples (zero instrument curve)."""
        zero = dict.fromkeys(DETECTORS, DATA / "instrument_psd_zero.txt")
        backend = _wrapper(seed=8, files=zero)
        batch = backend.generate(30.0, FS, DETECTORS, seed=8)
        stream = backend.generate_stream(10.0, FS, DETECTORS, seed=8)
        chunks = [next(stream) for _ in range(3)]
        for name in DETECTORS:
            np.testing.assert_array_equal(np.concatenate([chunk[name] for chunk in chunks]), batch[name])

    def test_stream_without_a_seed_uses_the_constructor_seed(self, wrapper) -> None:
        """No stream seed means the run seed, recorded on the backend."""
        stream = wrapper.generate_stream(8.0, FS, DETECTORS)
        first = next(stream)
        assert wrapper.seed == 7
        again = next(wrapper.generate_stream(8.0, FS, DETECTORS))
        np.testing.assert_array_equal(first["ET1"], again["ET1"])

    def test_unseeded_wrapper_streams_without_error(self) -> None:
        """With no seed at all, components draw their own entropy and still produce finite chunks."""
        backend = _wrapper(seed=None, duration=8.0)
        stream = backend.generate_stream(8.0, FS, DETECTORS)
        chunk = next(stream)
        assert all(np.all(np.isfinite(chunk[name])) for name in DETECTORS)
        assert backend.seed is None


class TestMetadata:
    """The metadata merges the component metadata with the Newtonian-noise provenance and is JSON-serialisable."""

    def test_metadata_content(self, wrapper) -> None:
        """Composite fields, both components, and the configuration hash and engine of the model."""
        wrapper.generate(8.0, FS, DETECTORS, seed=3)
        meta = wrapper.metadata
        json.dumps(meta)
        assert meta["implementation"] == "composed"
        assert meta["detectors"] == DETECTORS
        assert meta["seed"] == 3
        extra = meta[ENTRY_POINT_NAME]
        assert extra["components"] == [INSTRUMENT_COMPONENT, NEWTONIAN_COMPONENT]
        assert len(extra["config_hash"]) == 64
        assert extra["engine"]
        assert extra["synthesis"] == "seamless"
        assert extra["instrument_psd_files"]["ET2"] == str(PSD_FILES["ET2"])
        component_names = [c["simulator"] for c in meta["components"]]
        assert component_names == [INSTRUMENT_COMPONENT, NEWTONIAN_COMPONENT]
        newtonian = meta["components"][1]["metadata"]
        assert newtonian["implementation"] == "newtonian_body12"
        assert newtonian["newtonian_body12"]["config_hash"] == extra["config_hash"]

    def test_hash_follows_the_configuration(self) -> None:
        """A different Newtonian-noise configuration gives a different hash; the instrument curve does not."""
        other = copy.deepcopy(SITE)
        other["field"]["spectrum"] = 2e-12
        base = _wrapper(duration=8.0).metadata[ENTRY_POINT_NAME]["config_hash"]
        assert _wrapper(nn_config=other, duration=8.0).metadata[ENTRY_POINT_NAME]["config_hash"] != base
        swapped = dict.fromkeys(DETECTORS, PSD_FILES["ET3"])
        assert _wrapper(duration=8.0, files=swapped).metadata[ENTRY_POINT_NAME]["config_hash"] == base


class TestHighSamplingRateOptions:
    """``nn_high_frequency_cutoff`` and ``n_grid_points`` reach the Newtonian-noise backend and the metadata."""

    def test_options_reach_the_backend_and_the_metadata(self) -> None:
        """Both options are passed on and recorded; the Newtonian-noise matrix is zero above the cutoff."""
        wrapper = _wrapper(duration=8.0, nn_high_frequency_cutoff=6.0, n_grid_points=64)
        extra = wrapper.metadata[ENTRY_POINT_NAME]
        assert extra["nn_high_frequency_cutoff"] == 6.0
        assert extra["n_grid_points"] == 64
        json.dumps(wrapper.metadata)
        backend = wrapper._newtonian.metadata["newtonian_body12"]
        assert backend["high_frequency_cutoff"] == 6.0
        assert backend["n_grid_points"] == 64
        covariance = wrapper._newtonian.covariance()
        above = covariance.matrix[covariance.frequencies >= 6.0]
        assert np.max(np.abs(above)) <= 1e-25 * np.max(np.abs(covariance.matrix))

    def test_defaults_are_recorded_as_none(self, wrapper) -> None:
        """Without the options the metadata records ``None`` for both."""
        extra = wrapper.metadata[ENTRY_POINT_NAME]
        assert extra["nn_high_frequency_cutoff"] is None
        assert extra["n_grid_points"] is None

    @pytest.mark.parametrize("value", [float("nan"), 2.5, 17.0])
    def test_invalid_cutoff_raises(self, value) -> None:
        """A cutoff too close to the low cutoff or above the Nyquist frequency is refused."""
        with pytest.raises(ValueError, match="high_frequency_cutoff"):
            _wrapper(duration=8.0, nn_high_frequency_cutoff=value)

    def test_unreachable_frequency_fails_fast_with_the_wrapper_option_named(self) -> None:
        """A model that cannot reach the Nyquist frequency raises at once and names ``nn_high_frequency_cutoff``."""
        slow = copy.deepcopy(SITE)
        slow["medium"] = {"c_p": 600.0, "c_s": 300.0, "density": 2700.0}
        with pytest.raises(ValueError, match="nn_high_frequency_cutoff") as caught:
            NewtonianNoiseWithInstrument(
                nn_config=slow,
                instrument_psd_files=PSD_FILES,
                detectors=DETECTORS,
                duration=64.0,
                sampling_frequency=512.0,
                seed=1,
            )
        assert "256 Hz" in str(caught.value)

    def test_lfhf_weights_and_combined_covariance_use_the_faded_matrix(self) -> None:
        """Above the cutoff the LF/HF weights and the combined matrix are those of a run without Newtonian noise."""
        from gwmock_newtonian_noise.combination import combined_covariance, lf_total_psd, lfhf_weights

        cutoff = 6.0
        faded = _wrapper(duration=8.0, mode="lfhf", hf_psd_files=PSD_FILES, nn_high_frequency_cutoff=cutoff)
        plain = _wrapper(duration=8.0, mode="lfhf", hf_psd_files=PSD_FILES)
        frequencies, w_lf, w_hf = faded.weights()
        np.testing.assert_array_equal(faded._c_nn, faded._newtonian.covariance().matrix)
        above = frequencies >= cutoff
        no_nn = np.zeros_like(faded._c_nn)
        w_lf_free, w_hf_free = lfhf_weights(lf_total_psd(no_nn, faded._s_instrument, None, 0.0), faded._s_hf)
        np.testing.assert_allclose(w_lf[above], w_lf_free[above], rtol=1e-12)
        np.testing.assert_allclose(w_hf[above], w_hf_free[above], rtol=1e-12)
        combined = faded.combined_covariance()[1]
        free = combined_covariance(no_nn, faded._s_instrument, faded._s_hf, None, 0.0)
        np.testing.assert_allclose(combined[above], free[above], rtol=1e-12, atol=1e-30 * np.max(np.abs(free)))
        below = (frequencies > 2.0) & (frequencies < cutoff - 1.0)
        np.testing.assert_allclose(combined[below], plain.combined_covariance()[1][below], rtol=1e-9)
        assert not np.allclose(plain.combined_covariance()[1][above], free[above], rtol=1e-6, atol=0.0)


EXAMPLE = Path(__file__).resolve().parents[2] / "docs" / "examples" / "gwmock_newtonian_noise.yaml"


class TestExampleConfiguration:
    """The documented gwmock configuration names the backend and arguments the class accepts."""

    def test_example_arguments_are_constructor_arguments(self) -> None:
        """Every key of the example's ``noise.arguments`` is a keyword of the constructor, and the model builds."""
        import inspect

        import yaml

        document = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
        noise = document["orchestration"]["noise"]
        assert noise["backend"] == ENTRY_POINT_NAME
        parameters = inspect.signature(NewtonianNoiseWithInstrument).parameters
        assert set(noise["arguments"]) <= set(parameters)
        required = {name for name, p in parameters.items() if p.default is inspect.Parameter.empty}
        assert required <= set(noise["arguments"])
        simulator = document["globals"]["simulator-arguments"]
        assert noise["arguments"]["duration"] == simulator["duration"]
        assert noise["arguments"]["sampling_frequency"] == simulator["sampling-frequency"]
        assert TwelveTestMassConfig.model_validate(noise["arguments"]["nn_config"])


@pytest.mark.integration
class TestGwmockRun:
    """A gwmock configuration that names the backend writes three channels with the intended spectra."""

    DURATION = 600.0
    TOTAL = 7200.0
    NPERSEG = 128
    BANDS = ((3.0, 4.5), (4.5, 7.0), (7.0, 10.0), (10.0, 14.0))

    def test_example_configuration_validates_in_gwmock(self) -> None:
        """Gwmock's own loader accepts the documented configuration."""
        config_module = pytest.importorskip("gwmock.cli.utils.config")
        config = config_module.load_config(EXAMPLE)
        assert config.orchestration.noise.backend == ENTRY_POINT_NAME

    def test_yaml_run_writes_three_channels_with_the_intended_spectra(self, tmp_path, monkeypatch) -> None:
        """Run a configuration end to end; the written files have the instrument PSD plus the Newtonian noise."""
        simulate = pytest.importorskip("gwmock.cli.simulate")
        hdf5 = pytest.importorskip("gwmock_data.hdf5")
        import yaml

        names = ["E1", "E2", "E3"]
        flat = str(DATA / "instrument_psd_flat_low.txt")
        configuration = {
            "globals": {
                "simulator-arguments": {
                    "sampling-frequency": int(FS),
                    "duration": int(self.DURATION),
                    "total-duration": int(self.TOTAL),
                    "start-time": 1577491218,
                },
                "working-directory": str(tmp_path),
                "output-directory": "output",
                "metadata-directory": "metadata",
            },
            "orchestration": {
                "noise": {
                    "backend": ENTRY_POINT_NAME,
                    "arguments": {
                        "nn_config": copy.deepcopy(SITE),
                        "instrument_psd_files": dict.fromkeys(names, flat),
                        "detectors": names,
                        "duration": self.DURATION,
                        "sampling_frequency": FS,
                        "seed": 42,
                    },
                    "output": {
                        "output_directory": "noise",
                        "file_name": "E-{{ detectors }}_STRAIN_NOISE-{{ start_time }}-{{ duration }}.hdf5",
                        "arguments": {"channel": "{{ detectors }}:STRAIN"},
                    },
                }
            },
        }
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(configuration, sort_keys=False), encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        simulate._simulate_impl(str(path), overwrite=True, metadata=True)

        files = sorted((tmp_path / "output" / "noise").glob("E-E1_STRAIN_NOISE-*.hdf5"))
        assert len(files) == round(self.TOTAL / self.DURATION)
        series = {}
        for name in names:
            pieces = []
            for first in files:
                group = hdf5.read(first.with_name(first.name.replace("E-E1_STRAIN_NOISE", f"E-{name}_STRAIN_NOISE")))
                pieces.append(np.asarray(group.members[f"{name}:STRAIN"].data))
            series[name] = np.concatenate(pieces)
        assert all(piece.size == round(self.TOTAL * FS) for piece in series.values())
        # The run is one realization: consecutive files are different noise, not a repeated chunk.
        first_file = series["E1"][: round(self.DURATION * FS)]
        second_file = series["E1"][round(self.DURATION * FS) : 2 * round(self.DURATION * FS)]
        assert not np.array_equal(first_file, second_file)

        stacked = np.array([series[name] for name in names])
        segments = stacked.shape[1] / self.NPERSEG
        frequencies, _ = welch(stacked[0], fs=FS, nperseg=self.NPERSEG, window="hann")
        newtonian = TwelveTestMassJointSimulator(
            _nn_config(), sampling_frequency=FS, detectors=names, seed=0, synthesis="seamless"
        ).covariance()
        matrix = np.empty((frequencies.size, 3, 3), dtype=complex)
        for a in range(3):
            for b in range(3):
                real = np.interp(frequencies, newtonian.frequencies, newtonian.matrix[:, a, b].real)
                imaginary = np.interp(frequencies, newtonian.frequencies, newtonian.matrix[:, a, b].imag)
                matrix[:, a, b] = real + 1j * imaginary
        instrument = np.interp(frequencies, *np.loadtxt(flat).T)
        auto = [instrument + matrix[:, c, c].real for c in range(3)]
        strongest_signal = 0.0
        for channel in range(3):
            _, estimate = welch(stacked[channel], fs=FS, nperseg=self.NPERSEG, window="hann")
            for low, high in self.BANDS:
                band = (frequencies >= low) & (frequencies < high)
                ratio = estimate[band].mean() / auto[channel][band].mean()
                assert abs(ratio - 1.0) < 5.0 / np.sqrt(segments), (channel, low, high, ratio)
        for a, b in ((0, 1), (0, 2), (1, 2)):
            _, cross = csd(stacked[a], stacked[b], fs=FS, nperseg=self.NPERSEG, window="hann")
            for low, high in self.BANDS:
                band = (frequencies >= low) & (frequencies < high)
                target = matrix[band, a, b].mean()
                sigma = np.sqrt(auto[a][band].mean() * auto[b][band].mean() / segments)
                assert abs(cross[band].mean() - target) < 5.0 * sigma, (a, b, low, high)
                strongest_signal = max(strongest_signal, abs(target) / (5.0 * sigma))
        assert strongest_signal > 1.0


class _Recorder(logging.Handler):
    """A handler that keeps the records it receives."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.mark.usefixtures("fresh_loggers")
class TestLogVisibility:
    """The covariance-step lines reach gwmock's handlers; a user-configured package logger is left alone."""

    @staticmethod
    def _configure_like_gwmock(level: int = logging.INFO) -> _Recorder:
        """Configure the ``gwmock`` logger as gwmock's ``setup_logging`` does: one handler, no propagation."""
        source = logging.getLogger("gwmock")
        recorder = _Recorder()
        recorder.setLevel(level)
        source.handlers = [recorder]
        source.setLevel(level)
        source.propagate = False
        return recorder

    def test_lines_reach_the_gwmock_handler(self) -> None:
        """Start and end lines of the covariance step arrive at gwmock's handler at INFO."""
        recorder = self._configure_like_gwmock()
        _wrapper()
        messages = [r.getMessage() for r in recorder.records if r.name == "gwmock_newtonian_noise.twelve.backend"]
        assert messages[0].startswith("newtonian_body12: covariance at ")
        assert messages[-1].startswith("newtonian_body12: covariance done in ")
        package = logging.getLogger("gwmock_newtonian_noise")
        assert package.handlers == [recorder]
        assert package.level == logging.INFO
        assert package.propagate is False

    def test_gwmock_verbosity_applies(self) -> None:
        """At gwmock's WARNING verbosity the INFO lines are dropped."""
        recorder = self._configure_like_gwmock(logging.WARNING)
        _wrapper()
        assert not [r for r in recorder.records if r.name.startswith("gwmock_newtonian_noise")]

    @pytest.mark.parametrize("configure", ["handler", "level"])
    def test_user_configured_package_logger_is_unchanged(self, configure: str) -> None:
        """A handler or level of the user's own on the package logger is kept, and gwmock's handler gets nothing."""
        recorder = self._configure_like_gwmock()
        package = logging.getLogger("gwmock_newtonian_noise")
        own = _Recorder()
        if configure == "handler":
            package.addHandler(own)
        else:
            package.setLevel(logging.WARNING)
        _wrapper()
        assert package.handlers == ([own] if configure == "handler" else [])
        assert package.level == (logging.NOTSET if configure == "handler" else logging.WARNING)
        assert package.propagate is True
        assert not [r for r in recorder.records if r.name.startswith("gwmock_newtonian_noise")]

    def test_with_gwmock_setup_logging(self) -> None:
        """With gwmock's own ``setup_logging`` the package logger gets gwmock's handlers and level."""
        main = pytest.importorskip("gwmock.cli.main")
        main.setup_logging(main.LoggingLevel.INFO)
        recorder = _Recorder()
        logging.getLogger("gwmock").addHandler(recorder)
        _wrapper()
        package = logging.getLogger("gwmock_newtonian_noise")
        assert package.handlers == logging.getLogger("gwmock").handlers
        assert package.level == logging.INFO
        assert any(r.getMessage().startswith("newtonian_body12: covariance done in ") for r in recorder.records)
