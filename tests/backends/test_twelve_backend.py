"""Tests of the ``newtonian_body12`` backend: protocol, covariance, seeded process, adapter and provenance."""

from __future__ import annotations

import copy
import json
import warnings

import numpy as np
import pytest
from gwmock_noise import load_joint_backend
from gwmock_noise.simulators.joint_protocol import JointStrainWitnessSimulator
from scipy.signal import csd

from gwmock_newtonian_noise.adapter import StrainOnlyAdapter
from gwmock_newtonian_noise.twelve import TwelveTestMassConfig, compute_twelve_tm_covariance
from gwmock_newtonian_noise.twelve.backend import BACKEND_NAME, TwelveTestMassJointSimulator

pytestmark = pytest.mark.unit

FS = 16.0
SEGMENT = 2.0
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


def _config(**overrides) -> TwelveTestMassConfig:
    return TwelveTestMassConfig.model_validate({**copy.deepcopy(SITE), **overrides})


def _backend(seed: int | None = 5, **kwargs) -> TwelveTestMassJointSimulator:
    kwargs.setdefault("sampling_frequency", FS)
    kwargs.setdefault("segment_duration", SEGMENT)
    return TwelveTestMassJointSimulator(_config(), seed=seed, **kwargs)


@pytest.fixture(scope="module")
def backend() -> TwelveTestMassJointSimulator:
    """One constructed backend shared by read-only tests."""
    return _backend()


def _generate(simulator, duration, seed=None):
    return simulator.generate_joint(duration, FS, list(simulator.detectors), [], seed=seed)


class TestRegistration:
    """The backend is discoverable and speaks the protocol with three strain channels and no witness."""

    def test_loads_through_the_public_entry_point(self) -> None:
        """``load_joint_backend`` resolves the registered name to the class."""
        assert load_joint_backend(BACKEND_NAME) is TwelveTestMassJointSimulator

    def test_satisfies_the_protocol_with_three_strains_and_no_witness(self, backend) -> None:
        """Three strain channels, ``witnesses == []``."""
        assert isinstance(backend, JointStrainWitnessSimulator)
        assert backend.detectors == ["ET1", "ET2", "ET3"]
        assert backend.witnesses == []
        realization = _generate(backend, SEGMENT, seed=1)
        assert set(realization.strain) == {"ET1", "ET2", "ET3"}
        assert realization.witness == {}

    def test_builds_from_a_yaml_path(self, tmp_path) -> None:
        """A YAML file gives the same covariance as the configuration object."""
        path = tmp_path / "config.yaml"
        path.write_text(_config().to_yaml(), encoding="utf-8")
        from_file = TwelveTestMassJointSimulator(path, sampling_frequency=FS, segment_duration=SEGMENT)
        np.testing.assert_array_equal(from_file.covariance().matrix, _backend().covariance().matrix)
        from_text = TwelveTestMassJointSimulator(str(path), sampling_frequency=FS, segment_duration=SEGMENT)
        assert from_text.config == from_file.config

    def test_a_preset_warns_and_marks_the_result_provisional(self) -> None:
        """A preset configuration warns at construction and is flagged in provenance."""
        config = TwelveTestMassConfig.model_validate({"preset": "simplified_400m", "field": {"spectrum": 1e-12}})
        with pytest.warns(UserWarning, match="provisional") as record:
            simulator = TwelveTestMassJointSimulator(config, sampling_frequency=FS, segment_duration=SEGMENT)
        assert [warning.filename for warning in record] == [__file__]  # attributed to the caller, not the backend
        provenance = _generate(simulator, SEGMENT, seed=1).provenance
        assert provenance["preset"] == "simplified_400m"
        assert provenance["provisional"] is True

    def test_a_wrong_config_type_is_refused(self) -> None:
        """Neither a configuration nor a path: ``TypeError``."""
        with pytest.raises(TypeError, match="TwelveTestMassConfig"):
            TwelveTestMassJointSimulator({"a": 1}, sampling_frequency=FS, segment_duration=SEGMENT)


class TestChannels:
    """Detector names come from the constructor; other requests are refused."""

    def test_names_default_to_the_layout_and_can_be_overridden(self) -> None:
        """Custom names replace the layout's, in order."""
        simulator = _backend(detectors=["E1", "E2", "E3"])
        assert simulator.detectors == ["E1", "E2", "E3"]
        assert list(simulator.covariance().channel_order) == ["E1", "E2", "E3"]
        assert set(_generate(simulator, SEGMENT, seed=1).strain) == {"E1", "E2", "E3"}

    @pytest.mark.parametrize("names", [["A", "B"], ["A", "A", "B"], ["A", "B", "C", "D"], ["A", "B", 3]])
    def test_bad_detector_lists_are_refused(self, names) -> None:
        """Exactly three distinct string names are required."""
        with pytest.raises(ValueError, match="detectors"):
            _backend(detectors=names)

    def test_a_different_detector_list_is_refused(self, backend) -> None:
        """Another detector set raises ``ValueError``; reordering is allowed."""
        with pytest.raises(ValueError, match="unsupported"):
            backend.generate_joint(SEGMENT, FS, ["ET1", "ET2", "X"], [], seed=1)
        with pytest.raises(ValueError, match="detectors"):
            backend.generate_joint(SEGMENT, FS, [], [], seed=1)
        with pytest.raises(ValueError, match="duplicates"):
            backend.generate_joint(SEGMENT, FS, ["ET1", "ET1"], [], seed=1)
        reordered = backend.generate_joint(SEGMENT, FS, ["ET3", "ET1", "ET2"], [], seed=1)
        assert set(reordered.strain) == {"ET1", "ET2", "ET3"}

    def test_any_witness_is_refused(self, backend) -> None:
        """There are no witness channels: asking for one raises ``ValueError``."""
        with pytest.raises(ValueError, match="unsupported"):
            backend.generate_joint(SEGMENT, FS, ["ET1", "ET2", "ET3"], ["SEIS1"], seed=1)

    def test_a_different_sampling_frequency_is_refused(self, backend) -> None:
        """The sampling frequency is fixed at construction."""
        with pytest.raises(ValueError, match="sampling frequency"):
            backend.generate_joint(SEGMENT, 2 * FS, list(backend.detectors), [], seed=1)

    @pytest.mark.parametrize(
        "kwargs",
        [{"sampling_frequency": 0.0}, {"segment_duration": 0.03}, {"segment_duration": 0.0625}, {"n_grid_points": 3}],
    )
    def test_bad_construction_arguments_are_refused(self, kwargs) -> None:
        """Invalid rate, segment length (non-integer or fewer than two samples) or grid size raise."""
        with pytest.raises(ValueError, match=r"sampling_frequency|segment_duration|n_grid_points"):
            _backend(**kwargs)


class TestCovariance:
    """``covariance()`` is the model's channel matrix on the segment grid."""

    def test_equals_the_channel_matrix_at_the_grid_frequencies(self, backend) -> None:
        """Exactly the result of the public API at the positive bins; the DC row is zero."""
        covariance = backend.covariance()
        frequencies = np.fft.rfftfreq(int(SEGMENT * FS), 1.0 / FS)
        np.testing.assert_array_equal(covariance.frequencies, frequencies)
        expected = compute_twelve_tm_covariance(_config(), frequencies[1:]).channel_matrix
        np.testing.assert_array_equal(covariance.matrix[1:], expected)
        assert not np.any(covariance.matrix[0])
        assert covariance.matrix.shape == (frequencies.size, 3, 3)

    def test_returned_arrays_are_copies(self, backend) -> None:
        """Changing a returned covariance does not change the simulator."""
        first = backend.covariance()
        first.matrix[...] = 0.0
        assert np.any(backend.covariance().matrix)

    def test_coarse_grid_interpolation_error_is_bounded(self) -> None:
        """A 128-point grid for 512 bins is within 1e-3 of the exact covariance (normalised elementwise)."""
        config = _config()
        kwargs = {"sampling_frequency": FS, "segment_duration": 64.0}
        exact = TwelveTestMassJointSimulator(config, **kwargs).covariance().matrix[1:]
        coarse = TwelveTestMassJointSimulator(config, n_grid_points=128, **kwargs).covariance().matrix[1:]
        scale = np.sqrt(np.einsum("fkk->fk", exact).real[:, :, None] * np.einsum("fkk->fk", exact).real[:, None, :])
        assert np.max(np.abs(coarse - exact) / scale) <= 1e-3

    def test_a_grid_larger_than_the_segment_is_exact(self) -> None:
        """If the segment has no more positive bins than ``n_grid_points`` nothing is interpolated."""
        np.testing.assert_array_equal(_backend(n_grid_points=50).covariance().matrix, _backend().covariance().matrix)

    def test_interpolation_needs_a_positive_spectrum(self) -> None:
        """A zero spectrum cannot be interpolated in log-log: the error says so."""
        zero = _config(field={"spectrum": 0.0, "p": 0.5})
        with pytest.raises(ValueError, match="strictly positive"):
            TwelveTestMassJointSimulator(zero, sampling_frequency=32.0, segment_duration=16.0, n_grid_points=8)


class TestProcess:
    """Seeded, segmented realisations."""

    def test_same_seed_is_bit_identical_and_other_seed_differs(self) -> None:
        """Equal seeds reproduce; different seeds do not."""
        first, second, other = (_generate(_backend(None), 3 * SEGMENT, seed=s) for s in (4, 4, 5))
        for name in first.strain:
            np.testing.assert_array_equal(first.strain[name], second.strain[name])
            assert not np.array_equal(first.strain[name], other.strain[name])

    def test_stream_chunks_equal_the_batch_across_segment_boundaries(self) -> None:
        """Chunks of 0.75 s (straddling 2 s segments) concatenate to the batch."""
        batch = _generate(_backend(None), 6.0, seed=9)
        simulator = _backend(None)
        stream = simulator.generate_joint_stream(0.75, FS, list(simulator.detectors), [], seed=9)
        chunks = [next(stream) for _ in range(8)]
        for name in batch.strain:
            np.testing.assert_array_equal(np.concatenate([c.strain[name] for c in chunks]), batch.strain[name])

    def test_unseeded_process_is_replayable_from_the_recorded_entropy(self) -> None:
        """``seed=None`` records its OS entropy, which replays the draw."""
        first = _generate(_backend(None), SEGMENT)
        replay = _generate(_backend(None), SEGMENT, seed=int(first.provenance["seed_entropy"]))
        for name in first.strain:
            np.testing.assert_array_equal(first.strain[name], replay.strain[name])

    def test_the_draw_follows_the_cross_spectrum_sign_convention(self) -> None:
        """A complex Hermitian covariance is reproduced as ``E[X_a conj(X_b)]``, not as its conjugate.

        The model's own matrix is real to round-off, so only a hand-built complex matrix pins the sign. With 2000
        segments the estimate is within about 0.05 of the matrix (scaled by its largest entry); the conjugate
        is about 0.6 away.
        """
        from gwmock_newtonian_noise.twelve.backend import _factor

        rng = np.random.default_rng(0)
        root = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        target = root @ root.conj().T
        simulator = _backend()
        simulator._matrix = np.zeros_like(simulator._matrix)
        simulator._matrix[1:-1] = target
        simulator._factor = _factor(simulator._matrix)
        n_samples = int(SEGMENT * FS)
        segments = np.stack(
            [simulator._synthesize_segment(np.random.SeedSequence(2, spawn_key=(k,))) for k in range(2000)]
        )
        coefficients = np.fft.rfft(segments, axis=2)[:, :, 3]
        estimate = (2.0 / (FS * n_samples)) * np.einsum("ma,mb->ab", coefficients, np.conj(coefficients)) / 2000
        scale = np.abs(target).max()
        assert np.abs(estimate - target).max() / scale < 0.1
        assert np.abs(estimate - target.conj()).max() / scale > 0.3

    def test_dc_carries_no_power(self) -> None:
        """Every segment has zero mean."""
        samples = _generate(_backend(), SEGMENT, seed=2).strain
        for series in samples.values():
            assert abs(series.mean()) < 1e-12 * np.abs(series).max()

    def test_welch_estimate_agrees_with_the_covariance(self) -> None:
        """Segment-aligned Welch estimates of 256 segments match ``covariance()`` within 5 sigma.

        The mean of ``M`` periodograms of a Gaussian vector has, per entry, a standard error of
        ``sqrt((C_aa C_bb + |C_ab|^2) / M)`` (complex entries: that bounds the modulus of the error).
        """
        n_segments = 256
        simulator = _backend()
        samples = _generate(simulator, n_segments * SEGMENT, seed=123).strain
        covariance = simulator.covariance()
        names = covariance.channel_order
        n = int(SEGMENT * FS)
        interior = slice(1, -1)  # DC carries no power and scipy does not double the Nyquist bin.
        for a, name_a in enumerate(names):
            for b, name_b in enumerate(names):
                _, estimate = csd(
                    samples[name_a],
                    samples[name_b],
                    fs=FS,
                    window="boxcar",
                    nperseg=n,
                    noverlap=0,
                    detrend=False,
                )
                # scipy's csd(x, y) is the conjugate of this package's convention.
                estimate = np.conj(estimate)[interior]
                expected = covariance.matrix[interior, a, b]
                sigma = np.sqrt(
                    (
                        covariance.matrix[interior, a, a].real * covariance.matrix[interior, b, b].real
                        + np.abs(expected) ** 2
                    )
                    / n_segments
                )
                assert np.all(np.abs(estimate - expected) <= 5.0 * sigma), (name_a, name_b)


class TestAdapterAndProvenance:
    """The strain-only adapter and the recorded provenance."""

    def test_adapter_returns_the_three_strain_series(self) -> None:
        """``StrainOnlyAdapter`` wraps the backend and yields the three series."""
        adapter = StrainOnlyAdapter(_backend())
        strain = adapter.generate(SEGMENT, FS, ["ET1", "ET2", "ET3"], seed=3)
        assert set(strain) == {"ET1", "ET2", "ET3"}
        assert all(series.shape == (int(SEGMENT * FS),) for series in strain.values())
        chunks = adapter.generate_stream(SEGMENT, FS, ["ET1", "ET2", "ET3"], seed=3)
        np.testing.assert_array_equal(next(chunks)["ET1"], strain["ET1"])

    def test_provenance_and_metadata_record_the_configuration(self, backend) -> None:
        """Backend name, versions, config hash, engine and preset are recorded and JSON-native."""
        provenance = _generate(backend, SEGMENT, seed=3).provenance
        assert json.loads(json.dumps(provenance)) == provenance
        config = _config()
        assert provenance["backend"] == BACKEND_NAME
        assert provenance["config_hash"] == config.config_hash
        assert provenance["engine"] == "quadrature"
        assert provenance["preset"] is None
        assert provenance["provisional"] is False
        assert provenance["n_grid_points"] is None
        assert provenance["witness_channels"] == []
        assert provenance["package_version"]
        assert provenance["gwmock_noise_version"]
        record = backend.metadata[BACKEND_NAME]
        assert record["config_hash"] == config.config_hash
        assert record["engine"] == "quadrature"
        assert record["package_version"] == provenance["package_version"]

    @pytest.mark.parametrize(("n_grid_points", "recorded"), [(None, None), (8, 8), (600, None)])
    def test_the_coarse_grid_size_is_recorded_only_when_it_was_used(self, n_grid_points, recorded) -> None:
        """Provenance and metadata hold ``n_grid_points`` if interpolation happened, else ``None``."""
        simulator = TwelveTestMassJointSimulator(
            _config(), sampling_frequency=FS, segment_duration=64.0, n_grid_points=n_grid_points
        )
        assert _generate(simulator, 64.0, seed=1).provenance["n_grid_points"] == recorded
        assert simulator.metadata[BACKEND_NAME]["n_grid_points"] == recorded

    def test_the_covariance_fingerprint_changes_with_the_configuration(self) -> None:
        """Another spectrum gives another config hash and covariance fingerprint."""
        other = TwelveTestMassJointSimulator(
            _config(field={"spectrum": 2e-12, "p": 1.0 / 3.0}), sampling_frequency=FS, segment_duration=SEGMENT, seed=5
        )
        first = _generate(_backend(), SEGMENT, seed=3).provenance
        second = _generate(other, SEGMENT, seed=3).provenance
        assert first["config_hash"] != second["config_hash"]
        assert first["covariance_sha256"] != second["covariance_sha256"]

    def test_odd_segment_length_has_no_nyquist_bin(self) -> None:
        """A segment of odd length (here 21 samples) is drawn and has the expected shape."""
        simulator = TwelveTestMassJointSimulator(_config(), sampling_frequency=7.0, segment_duration=3.0, seed=1)
        series = simulator.generate_joint(3.0, 7.0, list(simulator.detectors), [], seed=1).strain
        assert all(values.shape == (21,) and np.all(np.isfinite(values)) for values in series.values())


def test_construction_does_not_warn_for_an_explicit_configuration() -> None:
    """An explicit configuration builds without any warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _backend()


def test_the_segmented_base_class_leaves_the_physics_to_subclasses() -> None:
    """A bare base class refuses every hook a backend must supply."""
    from gwmock_newtonian_noise._segments import SegmentedJointSimulator

    base = SegmentedJointSimulator()
    with pytest.raises(NotImplementedError):
        base._synthesize_segment(np.random.SeedSequence(1))
    with pytest.raises(NotImplementedError):
        base._validate_request(1.0, [], [])
    with pytest.raises(NotImplementedError):
        base._provenance(0, 1)
    with pytest.raises(NotImplementedError):
        _ = base.channel_metadata


@pytest.mark.parametrize("synthesis", ["segmented", "seamless"])
def test_no_segment_exists_before_the_process_starts(synthesis: str) -> None:
    """A segment is drawn from the root entropy, which the first call of ``generate_joint`` sets."""
    length = {"segment_duration": SEGMENT} if synthesis == "segmented" else {"block_duration": 64.0}
    simulator = TwelveTestMassJointSimulator(_config(), sampling_frequency=FS, synthesis=synthesis, **length)
    with pytest.raises(RuntimeError, match="has not started"):
        simulator._segment(0)


def test_backend_is_exported_from_the_package() -> None:
    """The class is importable from the package root and from the twelve namespace."""
    import gwmock_newtonian_noise
    from gwmock_newtonian_noise import twelve

    assert gwmock_newtonian_noise.TwelveTestMassJointSimulator is TwelveTestMassJointSimulator
    assert twelve.TwelveTestMassJointSimulator is TwelveTestMassJointSimulator
