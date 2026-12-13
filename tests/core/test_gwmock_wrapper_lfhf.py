"""Tests of the LF/HF mode of the ``newtonian_body12_et`` backend: weights, acoustic term, kappa, streaming, spectra."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import csd, welch

from gwmock_newtonian_noise.combination import combined_covariance
from gwmock_newtonian_noise.gwmock_wrapper import (
    CAVERN_COMPONENT,
    ENTRY_POINT_NAME,
    HF_COMPONENT,
    INSTRUMENT_COMPONENT,
    NEWTONIAN_COMPONENT,
    NewtonianNoiseWithInstrument,
    _apply_kappa,
    _corner_kappa,
)
from gwmock_newtonian_noise.rng import component_seed
from gwmock_newtonian_noise.twelve import TwelveTestMassConfig

pytestmark = pytest.mark.unit

FS = 32.0
DETECTORS = ["ET1", "ET2", "ET3"]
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
FREQUENCIES = np.arange(0.5, 20.0 + 1e-9, 1.0 / 16.0)


def _config(*, spectrum: float = 1e-12, **field) -> TwelveTestMassConfig:
    site = copy.deepcopy(SITE)
    site["field"] = {**site["field"], "spectrum": spectrum, **field}
    return TwelveTestMassConfig.model_validate(site)


def _table(directory: Path, name: str, values) -> Path:
    """Write a two-column file on the dense grid ``FREQUENCIES`` (0.5-20 Hz, 1/16 Hz apart) and return its path."""
    path = directory / name
    np.savetxt(path, np.column_stack([FREQUENCIES, values(FREQUENCIES)]))
    return path


def _files(directory: Path, prefix: str, values) -> dict[str, Path]:
    """One file per detector; ``values`` is a function of frequency, or a list of three of them."""
    functions = values if isinstance(values, list) else [values] * 3
    return {name: _table(directory, f"{prefix}_{name}.txt", fn) for name, fn in zip(DETECTORS, functions, strict=True)}


def _flat(level: float):
    return lambda f: np.full_like(f, level)


@pytest.fixture(scope="module")
def curves(tmp_path_factory) -> dict[str, dict[str, Path]]:
    """Instrument (flat, power law, flat), HF, cavern and tiny/huge curves; all dense and positive."""
    directory = tmp_path_factory.mktemp("curves")
    return {
        "instrument": _files(directory, "inst", [_flat(5e-39), lambda f: 6.4e-37 / f**2, _flat(2e-39)]),
        "hf": _files(directory, "hf", [_flat(4e-37), _flat(2e-37), _flat(8e-37)]),
        "cavern": _files(directory, "cav", [_flat(1e-39), _flat(2e-39), _flat(3e-39)]),
        "tiny": _files(directory, "tiny", _flat(1e-60)),
        "huge": _files(directory, "huge", _flat(1e-10)),
        # For the hand-computed weights: HF flat 4e-38, instrument 6.4e-37 / f^2, acoustic flat 1e-39.
        "hand_hf": _files(directory, "hand_hf", _flat(4e-38)),
        "hand_instrument": _files(directory, "hand_inst", lambda f: 6.4e-37 / f**2),
        "hand_cavern": _files(directory, "hand_cav", _flat(1e-39)),
    }


def _backend(curves, *, seed: int | None = 7, duration: float = 64.0, **kwargs) -> NewtonianNoiseWithInstrument:
    kwargs.setdefault("nn_config", _config())
    kwargs.setdefault("instrument_psd_files", curves["instrument"])
    if kwargs.get("mode", "lfhf") == "lfhf":
        kwargs.setdefault("hf_psd_files", curves["hf"])
        kwargs.setdefault("mode", "lfhf")
    return NewtonianNoiseWithInstrument(
        detectors=DETECTORS, duration=duration, sampling_frequency=FS, seed=seed, **kwargs
    )


class TestConstructionAndValidation:
    """Mode, file and amplitude arguments are checked at construction."""

    def test_default_mode_is_lf_and_reproduces_the_sum_of_the_two_components(self, curves) -> None:
        """Without ``mode`` (or with ``mode='lf'``) the output is the instrument plus the Newtonian noise, as before."""
        default = _backend(curves, mode="lf").generate(32.0, FS, DETECTORS, seed=5)
        plain = NewtonianNoiseWithInstrument(
            nn_config=_config(),
            instrument_psd_files=curves["instrument"],
            detectors=DETECTORS,
            duration=64.0,
            sampling_frequency=FS,
            seed=5,
        )
        again = plain.generate(32.0, FS, DETECTORS, seed=5)
        instrument = plain._instrument.generate(
            32.0, FS, DETECTORS, seed=component_seed(5, index=0, simulator_name="instrument")
        )
        newtonian = plain._nn_component.generate(
            32.0, FS, DETECTORS, seed=component_seed(5, index=1, simulator_name=NEWTONIAN_COMPONENT)
        )
        for name in DETECTORS:
            np.testing.assert_array_equal(default[name], again[name])
            np.testing.assert_array_equal(again[name], instrument[name] + newtonian[name])
        assert plain.metadata[ENTRY_POINT_NAME]["mode"] == "lf"
        assert "lfhf" not in plain.metadata[ENTRY_POINT_NAME]

    def test_lf_mode_has_no_weights(self, curves) -> None:
        """The analytic results exist only for the combination."""
        backend = _backend(curves, mode="lf")
        with pytest.raises(ValueError, match="lfhf"):
            backend.weights()
        with pytest.raises(ValueError, match="lfhf"):
            backend.combined_covariance()

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"mode": "hf"}, "mode must be"),
            ({"mode": "lf", "hf_psd_files": "hf"}, "lfhf"),
            ({"mode": "lf", "cavern_psd_files": "cavern"}, "lfhf"),
            ({"mode": "lf", "a_ac": 1.0}, "lfhf"),
            ({"hf_psd_files": None}, "needs hf_psd_files"),
            ({"a_ac": 1.0}, "needs cavern_psd_files"),
            ({"a_ac": -1.0, "cavern_psd_files": "cavern"}, "a_ac"),
            ({"a_ac": float("nan"), "cavern_psd_files": "cavern"}, "a_ac"),
            ({"a_ac": True, "cavern_psd_files": "cavern"}, "a_ac"),
        ],
    )
    def test_invalid_mode_and_options_raise(self, curves, change, message) -> None:
        """Options of the other mode, a missing HF file set and an invalid amplitude are refused."""
        arguments = {
            key: curves.get(value, value) if isinstance(value, str) else value for key, value in change.items()
        }
        arguments.setdefault("mode", "lfhf")
        if arguments["mode"] == "lfhf":
            arguments.setdefault("hf_psd_files", curves["hf"])
        with pytest.raises(ValueError, match=message):
            NewtonianNoiseWithInstrument(
                nn_config=_config(),
                instrument_psd_files=curves["instrument"],
                detectors=DETECTORS,
                duration=64.0,
                sampling_frequency=FS,
                **arguments,
            )

    def test_curve_files_must_name_the_detectors(self, curves) -> None:
        """HF and cavern mappings need exactly the three detectors."""
        short = {k: v for k, v in curves["hf"].items() if k != "ET3"}
        with pytest.raises(ValueError, match="hf_psd_files"):
            _backend(curves, hf_psd_files=short)
        with pytest.raises(ValueError, match="cavern_psd_files"):
            _backend(curves, cavern_psd_files={**curves["cavern"], "ET9": curves["cavern"]["ET1"]})

    def test_curves_must_cover_the_cutoff_to_nyquist_range(self, curves, tmp_path) -> None:
        """A curve that stops below the Nyquist frequency (16 Hz) or starts above the cutoff raises, naming the range."""
        short = {name: _table(tmp_path, f"short_{name}.txt", _flat(1e-38)) for name in DETECTORS}
        for path in short.values():
            table = np.loadtxt(path)
            np.savetxt(path, table[table[:, 0] <= 10.0])
        with pytest.raises(ValueError, match=r"hf_psd_files ET1 covers 0\.5-10 Hz"):
            _backend(curves, hf_psd_files=short)
        with pytest.raises(ValueError, match="instrument_psd_files ET1 covers"):
            _backend(curves, instrument_psd_files=short)
        with pytest.raises(ValueError, match="covers"):
            _backend(curves, low_frequency_cutoff=0.25)

    def test_a_zero_curve_has_no_weights(self, curves) -> None:
        """Curves are interpolated in the logarithm, so a curve with a zero is refused in this mode."""
        zero = dict.fromkeys(DETECTORS, Path(__file__).resolve().parent.parent / "data" / "instrument_psd_zero.txt")
        with pytest.raises(ValueError, match="strictly positive"):
            _backend(curves, hf_psd_files=zero)

    def test_unreadable_curve_files_raise(self, curves, tmp_path) -> None:
        """A missing file, a one-column file and a text file are refused."""
        with pytest.raises(OSError, match="absent"):
            _backend(curves, hf_psd_files=dict.fromkeys(DETECTORS, tmp_path / "absent.txt"))
        one = tmp_path / "one.txt"
        np.savetxt(one, np.arange(5.0))
        with pytest.raises(ValueError, match=r"shape \(N, 2\)|two columns"):
            _backend(curves, hf_psd_files=dict.fromkeys(DETECTORS, one))
        text = tmp_path / "words.txt"
        text.write_text("a b\nc d\n", encoding="utf-8")
        with pytest.raises(ValueError, match=r"convert|could not"):
            _backend(curves, hf_psd_files=dict.fromkeys(DETECTORS, text))

    def test_csv_curves_are_read(self, curves, tmp_path) -> None:
        """A comma-separated ``.csv`` file gives the same weights as the whitespace file."""
        paths = {}
        for name, source in curves["hf"].items():
            paths[name] = tmp_path / f"{name}.csv"
            np.savetxt(paths[name], np.loadtxt(source), delimiter=",")
        a = _backend(curves, hf_psd_files=paths).weights()
        b = _backend(curves).weights()
        np.testing.assert_array_equal(a[1], b[1])


class TestWeightsByHand:
    """Weights per channel and frequency, against values worked out by hand (zero Newtonian noise)."""

    @pytest.fixture(scope="class")
    @classmethod
    def hand(cls, curves):
        """No Newtonian noise: S_LF = 6.4e-37 / f^2 (+ 9 S_cav), S_HF = 4e-38 flat; the channel matrix is zero."""
        return _backend(
            curves,
            nn_config=_config(spectrum=0.0),
            instrument_psd_files=curves["hand_instrument"],
            hf_psd_files=curves["hand_hf"],
        )

    def _at(self, backend, frequency):
        frequencies, w_lf, w_hf = backend.weights()
        index = int(np.argmin(np.abs(frequencies - frequency)))
        assert frequencies[index] == pytest.approx(frequency, abs=1e-12)
        return w_lf[index], w_hf[index]

    def test_weights_at_three_frequencies(self, hand) -> None:
        """F = 2, 4, 8 Hz: S_LF = 1.6e-37, 4e-38, 1e-38 against S_HF = 4e-38 give w_LF = 1/5, 1/2, 4/5."""
        for frequency, w_lf in ((2.0, 0.2), (4.0, 0.5), (8.0, 0.8)):
            low, high = self._at(hand, frequency)
            np.testing.assert_allclose(low, w_lf, rtol=1e-12, atol=0.0)
            np.testing.assert_allclose(high, 1.0 - w_lf, rtol=1e-12, atol=0.0)

    def test_acoustic_term_enters_the_low_frequency_total(self, curves) -> None:
        """a_ac = 3 with S_cav = 1e-39 adds 9e-39: w_LF = 40/209, 40/89, 40/59 at 2, 4, 8 Hz."""
        backend = _backend(
            curves,
            nn_config=_config(spectrum=0.0),
            instrument_psd_files=curves["hand_instrument"],
            hf_psd_files=curves["hand_hf"],
            cavern_psd_files=curves["hand_cavern"],
            a_ac=3.0,
        )
        for frequency, w_lf in ((2.0, 40.0 / 209.0), (4.0, 40.0 / 89.0), (8.0, 40.0 / 59.0)):
            np.testing.assert_allclose(self._at(backend, frequency)[0], w_lf, rtol=1e-12, atol=0.0)

    def test_weights_use_the_newtonian_noise_the_run_has(self, curves) -> None:
        """With the Newtonian noise on, S_LF also holds the diagonal of the channel matrix (after kappa)."""
        backend = _backend(
            curves,
            nn_config=_config(spectrum=1e-11),
            instrument_psd_files=curves["hand_instrument"],
            hf_psd_files=curves["hand_hf"],
        )
        frequencies, w_lf, _ = backend.weights()
        index = int(np.argmin(np.abs(frequencies - 4.0)))
        matrix = backend._newtonian.covariance().matrix[index]
        expected = 4e-38 / (4e-38 + 4e-38 + matrix[0, 0].real)
        np.testing.assert_allclose(w_lf[index, 0], expected, rtol=1e-12)
        assert matrix[0, 0].real > 1e-37  # the term matters here

    def test_below_the_cutoff_the_weights_are_continuous(self, hand) -> None:
        """Under the cutoff every stream is zero; the weights are held at the cutoff value rather than jumping."""
        frequencies, w_lf, _ = hand.weights()
        cutoff = int(np.argmin(np.abs(frequencies - 1.0)))
        assert np.all(w_lf[: cutoff + 1, 1] == w_lf[cutoff, 1])
        assert abs(w_lf[cutoff + 1, 1] - w_lf[cutoff, 1]) < 1e-2

    def test_combined_covariance_is_the_analytic_function_of_the_same_inputs(self, curves) -> None:
        """The method gives the module function of this run's spectra, Hermitian, on the weights' grid."""
        backend = _backend(curves, cavern_psd_files=curves["cavern"], a_ac=2.0)
        frequencies, matrix = backend.combined_covariance()
        _, w_lf, w_hf = backend.weights()
        assert matrix.shape == (frequencies.size, 3, 3)
        np.testing.assert_allclose(matrix, np.conj(np.swapaxes(matrix, 1, 2)), rtol=0.0, atol=1e-52)
        index = int(np.argmin(np.abs(frequencies - 6.0)))
        c_nn = backend._newtonian.covariance().matrix[index]
        np.testing.assert_allclose(matrix[index, 0, 1], w_lf[index, 0] * w_lf[index, 1] * c_nn[0, 1], rtol=1e-12)
        assert np.all(w_hf + w_lf == pytest.approx(1.0, abs=1e-12))
        reference = combined_covariance(
            backend._newtonian.covariance().matrix, backend._s_instrument, backend._s_hf, backend._s_cavern, 2.0
        )
        np.testing.assert_array_equal(matrix, reference)


class TestAcousticTerm:
    """The cavern-acoustic term: independent, scaled in amplitude by a_ac, and absent for a_ac = 0."""

    def test_a_ac_zero_is_bit_identical_to_a_run_without_cavern_files(self, curves) -> None:
        """Same seed, a_ac = 0: the cavern files change no sample (batch and stream)."""
        without = _backend(curves, seed=9)
        zero = _backend(curves, seed=9, cavern_psd_files=curves["cavern"], a_ac=0.0)
        a = without.generate(64.0, FS, DETECTORS, seed=9)
        b = zero.generate(64.0, FS, DETECTORS, seed=9)
        for name in DETECTORS:
            np.testing.assert_array_equal(a[name], b[name])
        np.testing.assert_array_equal(without.weights()[1], zero.weights()[1])
        assert zero.metadata[ENTRY_POINT_NAME]["lfhf"]["a_ac"] == 0.0
        assert [c["simulator"] for c in zero.metadata["components"]] == [
            INSTRUMENT_COMPONENT,
            NEWTONIAN_COMPONENT,
            HF_COMPONENT,
        ]

    def test_a_positive_amplitude_changes_the_output_and_adds_a_component(self, curves) -> None:
        """a_ac > 0 adds the fourth component with its own composite seed and changes every channel."""
        base = _backend(curves, seed=9).generate(64.0, FS, DETECTORS, seed=9)
        loud = _backend(curves, seed=9, cavern_psd_files=curves["cavern"], a_ac=3.0)
        out = loud.generate(64.0, FS, DETECTORS, seed=9)
        components = loud.metadata["components"]
        assert [c["simulator"] for c in components] == [
            INSTRUMENT_COMPONENT,
            NEWTONIAN_COMPONENT,
            HF_COMPONENT,
            CAVERN_COMPONENT,
        ]
        assert components[3]["metadata"]["seed"] == component_seed(9, index=3, simulator_name=CAVERN_COMPONENT)
        for name in DETECTORS:
            assert not np.array_equal(base[name], out[name])

    def test_extra_components_do_not_move_the_seeds_of_the_first_two(self, curves) -> None:
        """Instrument and Newtonian-noise seeds are those of the two-component backend."""
        backend = _backend(curves, seed=12, cavern_psd_files=curves["cavern"], a_ac=1.0)
        backend.generate(8.0, FS, DETECTORS, seed=12)
        seeds = [c["metadata"]["seed"] for c in backend.metadata["components"]]
        names = [INSTRUMENT_COMPONENT, NEWTONIAN_COMPONENT, HF_COMPONENT, CAVERN_COMPONENT]
        assert seeds == [component_seed(12, index=i, simulator_name=n) for i, n in enumerate(names)]
        assert len(set(seeds)) == 4

    def test_a_ac_is_an_amplitude(self, curves) -> None:
        """The acoustic PSD scales as a_ac squared: a_ac = 2 with S_cav equals a_ac = 1 with 4 S_cav (weights and noise)."""
        quadrupled = {
            name: _table(Path(path).parent, f"quad_{name}.txt", lambda f, p=path: 4.0 * np.interp(f, *np.loadtxt(p).T))
            for name, path in curves["cavern"].items()
        }
        a = _backend(curves, seed=4, cavern_psd_files=curves["cavern"], a_ac=2.0)
        b = _backend(curves, seed=4, cavern_psd_files=quadrupled, a_ac=1.0)
        np.testing.assert_allclose(a.weights()[1], b.weights()[1], rtol=1e-12)
        x = a.generate(64.0, FS, DETECTORS, seed=4)
        y = b.generate(64.0, FS, DETECTORS, seed=4)
        for name in DETECTORS:
            np.testing.assert_allclose(x[name], y[name], rtol=1e-9, atol=1e-9 * np.max(np.abs(x[name])))


class TestKappa:
    """kappa is applied once, as the level factor ``1 / kappa^2`` of each corner."""

    def test_default_is_no_mitigation(self, curves) -> None:
        """No kappa: every level factor is one and nothing records a mitigation (never a hidden 3)."""
        provenance = _backend(curves).metadata[ENTRY_POINT_NAME]
        assert provenance["kappa"] is None
        assert provenance["level_factor"] == [1.0, 1.0, 1.0]

    def test_scalar_kappa_divides_the_newtonian_amplitude(self, curves) -> None:
        """Kappa = 3 divides the Newtonian-noise samples by 3 (level factor 1/9), the rest unchanged."""
        zero = dict.fromkeys(DETECTORS, Path(__file__).resolve().parent.parent / "data" / "instrument_psd_zero.txt")
        base = _backend(curves, mode="lf", seed=3, instrument_psd_files=zero).generate(32.0, FS, DETECTORS, seed=3)
        scaled = _backend(curves, mode="lf", seed=3, instrument_psd_files=zero, kappa=3.0)
        out = scaled.generate(32.0, FS, DETECTORS, seed=3)
        for name in DETECTORS:
            np.testing.assert_allclose(out[name], base[name] / 3.0, rtol=1e-9, atol=1e-9 * np.max(np.abs(base[name])))
        provenance = scaled.metadata[ENTRY_POINT_NAME]
        assert provenance["kappa"] == [3.0, 3.0, 3.0]
        np.testing.assert_allclose(provenance["level_factor"], [1.0 / 9.0] * 3, rtol=1e-15)

    def test_per_corner_kappa_sets_each_corner_level_factor(self) -> None:
        """Three values go to the three corners in order."""
        config = _apply_kappa(_config(), _corner_kappa([1.0, 2.0, 4.0]))
        assert [field.level_factor for field in config.fields] == [1.0, 0.25, 1.0 / 16.0]
        assert _apply_kappa(_config(), _corner_kappa(1.0)) is not None

    def test_kappa_enters_the_weights_through_the_channel_matrix(self, curves) -> None:
        """A larger kappa lowers the Newtonian-noise part of S_LF, hence raises w_LF where it dominated."""
        low = _backend(curves).weights()[1]
        high = _backend(curves, kappa=3.0).weights()[1]
        index = int(np.argmin(np.abs(_backend(curves).weights()[0] - 4.0)))
        assert np.all(high[index] > low[index])

    def test_kappa_and_a_configured_level_factor_cannot_both_apply(self, curves) -> None:
        """A configuration that already has a level factor refuses a kappa on the same corner."""
        configured = _config(level_factor=0.25)
        with pytest.raises(ValueError, match="applied twice for corner 0"):
            _backend(curves, nn_config=configured, kappa=2.0)
        # A kappa of one is no mitigation, so the configured factor stands; and a kappa alone is fine.
        assert (
            _backend(curves, nn_config=configured, kappa=1.0).metadata[ENTRY_POINT_NAME]["level_factor"] == [0.25] * 3
        )
        assert _backend(curves, nn_config=configured).metadata[ENTRY_POINT_NAME]["level_factor"] == [0.25] * 3

    def test_the_guard_is_per_corner(self) -> None:
        """Mitigation on one corner and a configured factor on another is not a double application."""
        config = TwelveTestMassConfig.model_validate(
            {**copy.deepcopy(SITE), "field": [{**SITE["field"], "level_factor": 0.5}, SITE["field"], SITE["field"]]}
        )
        assert [f.level_factor for f in _apply_kappa(config, (1.0, 2.0, 1.0)).fields] == [0.5, 0.25, 1.0]
        with pytest.raises(ValueError, match="corner 0"):
            _apply_kappa(config, (2.0, 1.0, 1.0))

    def test_normalisation_would_undo_kappa(self) -> None:
        """A normalisation rescales the level last, so a kappa next to it is refused."""
        config = _config()
        normalised = config.model_copy(
            update={"normalisation": config.normalisation.model_copy(update={"mode": "test_mass"})}
        )
        with pytest.raises(ValueError, match="normalisation"):
            _apply_kappa(normalised, (3.0, 3.0, 3.0))
        assert _apply_kappa(normalised, (1.0, 1.0, 1.0)) is normalised

    @pytest.mark.parametrize(
        "kappa", [0.0, -1.0, float("nan"), float("inf"), [1.0, 2.0], [1.0, 2.0, 3.0, 4.0], True, "3"]
    )
    def test_invalid_kappa_raises(self, kappa) -> None:
        """Non-positive, non-finite, boolean, text or wrongly sized kappa is refused."""
        with pytest.raises(ValueError, match="kappa"):
            _corner_kappa(kappa)

    def test_yaml_path_configuration_takes_kappa(self, curves, tmp_path) -> None:
        """A configuration given as a YAML file is read before kappa is applied."""
        path = tmp_path / "nn.yaml"
        path.write_text(_config().to_yaml(), encoding="utf-8")
        backend = _backend(curves, nn_config=path, kappa=2.0)
        assert backend.metadata[ENTRY_POINT_NAME]["level_factor"] == [0.25] * 3


class TestStreaming:
    """The combined output does not depend on how it is chunked."""

    def test_chunks_of_32_and_64_seconds_equal_one_batch_call_bit_for_bit(self, curves) -> None:
        """Chunks that are a multiple of the instrument stream's frame step concatenate to the batch."""
        backend = _backend(curves, seed=4, cavern_psd_files=curves["cavern"], a_ac=2.0)
        batch = backend.generate(192.0, FS, DETECTORS, seed=4)
        for chunk, count in ((32.0, 6), (64.0, 3)):
            stream = backend.generate_stream(chunk, FS, DETECTORS, seed=4)
            chunks = [next(stream) for _ in range(count)]
            for name in DETECTORS:
                np.testing.assert_array_equal(np.concatenate([c[name] for c in chunks]), batch[name])

    def test_chunks_are_new_samples_and_a_seed_restarts(self, curves) -> None:
        """Consecutive chunks differ; a second stream with the same seed repeats the first."""
        backend = _backend(curves, seed=4)
        first = backend.generate_stream(32.0, FS, DETECTORS, seed=4)
        a, b = next(first), next(first)
        assert not np.array_equal(a["ET1"], b["ET1"])
        again = next(backend.generate_stream(32.0, FS, DETECTORS, seed=4))
        np.testing.assert_array_equal(a["ET1"], again["ET1"])

    def test_any_chunk_length_gives_the_same_combination_of_the_same_inputs(self, curves) -> None:
        """With the instrument and HF noise negligible, 10 s chunks equal one long call: the filter does not chunk."""
        backend = _backend(curves, seed=8, instrument_psd_files=curves["tiny"], hf_psd_files=curves["huge"])
        batch = backend.generate(100.0, FS, DETECTORS, seed=8)
        stream = backend.generate_stream(10.0, FS, DETECTORS, seed=8)
        chunks = [next(stream) for _ in range(10)]
        for name in DETECTORS:
            data = np.concatenate([c[name] for c in chunks])
            np.testing.assert_allclose(data, batch[name], rtol=1e-9, atol=1e-9 * np.max(np.abs(batch[name])))
            assert np.max(np.abs(data)) > 0.0

    def test_detector_order_of_a_request_does_not_change_the_data(self, curves) -> None:
        """Asking for the channels in another order returns the same arrays under their names."""
        backend = _backend(curves, seed=6)
        a = backend.generate(32.0, FS, DETECTORS, seed=6)
        b = backend.generate(32.0, FS, DETECTORS[::-1], seed=6)
        for name in DETECTORS:
            np.testing.assert_array_equal(a[name], b[name])
        assert list(b) == DETECTORS[::-1]

    def test_request_must_match_the_configuration(self, curves) -> None:
        """The sampling frequency and the detector set are fixed in this mode too."""
        backend = _backend(curves)
        with pytest.raises(ValueError, match="sampling frequency"):
            backend.generate(8.0, 2 * FS, DETECTORS)
        with pytest.raises(ValueError, match="detector set"):
            next(backend.generate_stream(8.0, FS, ["ET1"]))

    def test_output_is_finite_with_the_requested_length(self, curves) -> None:
        """A short call returns exactly the requested number of finite samples per channel."""
        out = _backend(curves).generate(8.0, FS, DETECTORS, seed=1)
        assert {name: out[name].shape for name in DETECTORS} == dict.fromkeys(DETECTORS, (256,))
        assert all(np.all(np.isfinite(out[name])) for name in DETECTORS)


class TestMetadata:
    """The provenance of the combination: files, amplitude, kappa and weights."""

    def test_provenance_is_complete_and_serialisable(self, curves) -> None:
        """Hashes of the three curve sets, a_ac, kappa, the level factors and the weights are recorded."""
        backend = _backend(curves, cavern_psd_files=curves["cavern"], a_ac=3.0, kappa=[1.0, 2.0, 3.0])
        backend.generate(8.0, FS, DETECTORS, seed=2)
        provenance = backend.metadata[ENTRY_POINT_NAME]
        json.dumps(backend.metadata)
        assert provenance["mode"] == "lfhf"
        assert provenance["kappa"] == [1.0, 2.0, 3.0]
        lfhf = provenance["lfhf"]
        assert lfhf["a_ac"] == 3.0
        assert set(lfhf["file_sha256"]) == {"instrument", "hf", "cavern"}
        assert all(len(h) == 64 for group in lfhf["file_sha256"].values() for h in group.values())
        assert lfhf["hf_psd_files"]["ET2"] == str(curves["hf"]["ET2"])
        assert len(lfhf["weights_sha256"]) == 64

    def test_hash_changes_with_the_inputs(self, curves) -> None:
        """The weights fingerprint follows a_ac and kappa, and is stable for equal inputs."""

        def fingerprint(**kwargs):
            return _backend(curves, **kwargs).metadata[ENTRY_POINT_NAME]["lfhf"]["weights_sha256"]

        base = fingerprint()
        assert fingerprint() == base
        assert fingerprint(kappa=2.0) != base
        assert fingerprint(cavern_psd_files=curves["cavern"], a_ac=1.0) != base
        assert _backend(curves, cavern_psd_files=curves["cavern"]).metadata[ENTRY_POINT_NAME]["lfhf"][
            "cavern_psd_files"
        ]


class TestSpectra:
    """Short-run statistics: Welch PSD and CSD of the combined output match the analytic matrix."""

    #: Two hours at 32 Hz; the first block of data is discarded (the filter has no history before sample zero).
    DURATION = 7200.0
    NPERSEG = 128
    BANDS = ((3.0, 5.0), (5.0, 8.0), (8.0, 11.0), (11.0, 14.0))
    A_AC = 3.0

    @pytest.fixture(scope="class")
    @classmethod
    def run(cls, curves):
        """One realization with the analytic target on the Welch grid."""
        backend = _backend(
            curves,
            seed=2024,
            duration=cls.DURATION,
            nn_config=_config(spectrum=1e-11),
            cavern_psd_files=curves["cavern"],
            a_ac=cls.A_AC,
        )
        data = backend.generate(cls.DURATION, FS, DETECTORS, seed=2024)
        stacked = np.array([data[name] for name in DETECTORS])[:, int(64 * FS) :]
        frequencies = np.fft.rfftfreq(cls.NPERSEG, 1.0 / FS)
        grid, matrix = backend.combined_covariance()
        target = np.empty((frequencies.size, 3, 3), dtype=complex)
        for a in range(3):
            for b in range(3):
                target[:, a, b] = np.interp(frequencies, grid, matrix[:, a, b].real) + 1j * np.interp(
                    frequencies, grid, matrix[:, a, b].imag
                )
        s_lf = backend._newtonian.covariance().matrix
        naive_lf = np.stack(
            [
                np.interp(frequencies, grid, np.real(np.diagonal(s_lf, axis1=1, axis2=2))[:, c])
                + np.interp(frequencies, grid, backend._s_instrument[:, c])
                + cls.A_AC**2 * np.interp(frequencies, grid, backend._s_cavern[:, c])
                for c in range(3)
            ]
        )
        hf = np.stack([np.interp(frequencies, grid, backend._s_hf[:, c]) for c in range(3)])
        return frequencies, stacked, target, naive_lf, hf

    def _bands(self, frequencies):
        return [(low, high, (frequencies >= low) & (frequencies < high)) for low, high in self.BANDS]

    def _sigma(self, run, nbins: int) -> float:
        """Relative 5-sigma tolerance of a band mean of ``nbins`` Welch bins of K non-overlapping segments.

        Adjacent Hann bins are correlated, so about ``nbins / 1.5`` of them are independent.
        """
        stacked = run[1]
        segments = stacked.shape[1] / self.NPERSEG
        return 5.0 * np.sqrt(1.5 / (segments * nbins))

    def test_channel_psd_matches_the_analytic_diagonal(self, run) -> None:
        """Band-mean PSD of each channel equals the diagonal of the combined matrix within 5 sigma."""
        frequencies, stacked, target, _, _ = run
        for channel in range(3):
            _, estimate = welch(stacked[channel], fs=FS, nperseg=self.NPERSEG, window="hann")
            for low, high, band in self._bands(frequencies):
                ratio = estimate[band].mean() / target[band, channel, channel].real.mean()
                assert abs(ratio - 1.0) < self._sigma(run, int(band.sum())), (channel, low, high, ratio)

    def test_the_weights_matter(self, run) -> None:
        """Control: the unweighted LF or HF PSD alone would fail the check by several tolerances somewhere."""
        frequencies, stacked, _, naive_lf, hf = run
        worst_lf = worst_hf = 0.0
        tolerance = self._sigma(run, 8)
        for channel in range(3):
            _, estimate = welch(stacked[channel], fs=FS, nperseg=self.NPERSEG, window="hann")
            for _, _, band in self._bands(frequencies):
                worst_lf = max(worst_lf, abs(estimate[band].mean() / naive_lf[channel][band].mean() - 1.0))
                worst_hf = max(worst_hf, abs(estimate[band].mean() / hf[channel][band].mean() - 1.0))
        assert worst_lf > 3 * tolerance
        assert worst_hf > 3 * tolerance

    def test_cross_spectra_are_the_weighted_newtonian_ones(self, run) -> None:
        """Band-mean cross-spectra follow ``w_LF,k w_LF,l C_NN,kl``: each within 5 sigma, and the pooled amplitude is 1."""
        frequencies, stacked, target, _, _ = run
        segments = stacked.shape[1] / self.NPERSEG
        numerator = denominator = 0.0
        for a, b in ((0, 1), (0, 2), (1, 2)):
            _, cross = csd(stacked[a], stacked[b], fs=FS, nperseg=self.NPERSEG, window="hann")
            for low, high, band in self._bands(frequencies):
                expected = target[band, a, b].mean()
                sigma2 = target[band, a, a].real.mean() * target[band, b, b].real.mean() / segments
                assert abs(cross[band].mean() - expected) < 5.0 * np.sqrt(sigma2), (a, b, low, high)
                numerator += np.real(cross[band].mean() * np.conj(expected)) / sigma2
                denominator += abs(expected) ** 2 / sigma2
        # Amplitude of the measured cross-spectra in units of the expected ones: 1 if the model is right, 0 if the
        # cross-spectrum were absent. Its standard deviation is sqrt(1 / (2 denominator)); the check has power if
        # zero lies more than five of them away.
        amplitude, spread = numerator / denominator, np.sqrt(0.5 / denominator)
        assert abs(amplitude - 1.0) < 5.0 * spread
        assert 5.0 * spread < 1.0

    def test_hf_and_acoustic_noise_are_uncorrelated_between_channels(self, curves) -> None:
        """The HF and cavern components alone have no cross-spectrum between detectors, within 5 sigma."""
        backend = _backend(curves, seed=31, cavern_psd_files=curves["cavern"], a_ac=1.0)
        for component in (backend._hf, backend._cavern):
            data = component.generate(3600.0, FS, DETECTORS, seed=31)
            frequencies, auto1 = welch(data["ET1"], fs=FS, nperseg=self.NPERSEG, window="hann")
            _, auto2 = welch(data["ET2"], fs=FS, nperseg=self.NPERSEG, window="hann")
            _, cross = csd(data["ET1"], data["ET2"], fs=FS, nperseg=self.NPERSEG, window="hann")
            band = (frequencies >= 3.0) & (frequencies < 14.0)
            sigma = np.sqrt(auto1[band].mean() * auto2[band].mean() / (data["ET1"].size / self.NPERSEG))
            assert abs(cross[band].mean()) < 5.0 * sigma
