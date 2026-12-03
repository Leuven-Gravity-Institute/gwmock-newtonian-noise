"""Tests for the package-wide sample-count policy (non-integer ``duration * fs`` is refused)."""

from __future__ import annotations

import numpy as np
import pytest

from gwmock_newtonian_noise._sampling import sample_count
from gwmock_newtonian_noise.config import NewtonianScaffoldConfig
from gwmock_newtonian_noise.families.response import synthesize_family_joint
from gwmock_newtonian_noise.seismic.field import RayleighWaveFieldConfig, realize
from gwmock_newtonian_noise.seismic.medium import ElasticHalfSpace
from gwmock_newtonian_noise.seismic.spectrum import power_law_psd, uniform_directional_density
from gwmock_newtonian_noise.simulator import NewtonianScaffoldSimulator
from gwmock_newtonian_noise.witness.response import realize_joint, synthesize_joint

pytestmark = pytest.mark.unit

_MESSAGE = "integer number of samples"


def _uniform_config() -> RayleighWaveFieldConfig:
    """Return a small illustrative field (UNANCHORED values; only exercises the sample-count path)."""
    return RayleighWaveFieldConfig(
        medium=ElasticHalfSpace(p_wave_speed=5800.0, s_wave_speed=3200.0, density=2700.0),
        surface_displacement_psd=power_law_psd(reference_frequency=1.0, reference_psd=1.0, exponent=0.0),
        directional_density=uniform_directional_density,
        n_azimuth=8,
    )


class TestSampleCountHelper:
    """Unit tests of :func:`sample_count`."""

    def test_integer_product(self) -> None:
        """A whole number of samples is returned as an int."""
        assert sample_count(2.0, 16.0, "duration") == 32

    def test_near_integer_within_tolerance(self) -> None:
        """Floating-point noise in the product is tolerated (0.1 * 30 = 3.0000000000000004)."""
        assert sample_count(0.1, 30.0, "duration") == 3

    @pytest.mark.parametrize(("duration", "fs"), [(0.03, 16.0), (1.0 / 3.0, 16.0), (1.5, 1.0)])
    def test_non_integer_product_is_refused(self, duration: float, fs: float) -> None:
        """A fractional product raises instead of rounding."""
        with pytest.raises(ValueError, match=_MESSAGE):
            sample_count(duration, fs, "duration")

    @pytest.mark.parametrize("duration", [0.0, -1.0, float("nan")])
    def test_non_positive_duration_is_refused(self, duration: float) -> None:
        """The duration must be strictly positive, and the label appears in the message."""
        with pytest.raises(ValueError, match="my_label must be greater than zero"):
            sample_count(duration, 16.0, "my_label")

    @pytest.mark.parametrize(("duration", "fs"), [(1.0, float("nan")), (1.0, float("inf")), (float("inf"), 16.0)])
    def test_non_finite_product_is_refused(self, duration: float, fs: float) -> None:
        """A NaN or infinite product raises the standard ValueError, not a conversion error."""
        with pytest.raises(ValueError, match=_MESSAGE):
            sample_count(duration, fs, "duration")

    def test_non_positive_rate_is_refused(self) -> None:
        """A non-positive sampling rate yields no samples."""
        with pytest.raises(ValueError, match=_MESSAGE):
            sample_count(1.0, 0.0, "duration")

    def test_label_in_message(self) -> None:
        """The label names the offending argument."""
        with pytest.raises(ValueError, match="segment_duration \\* sampling_frequency"):
            sample_count(0.03, 16.0, "segment_duration")


class TestPublicEntryPoints:
    """Every public ``(duration, sampling_frequency)`` entry point refuses a fractional product."""

    def test_field_realize(self) -> None:
        """``seismic.field.realize``: integer works, fractional raises."""
        config = _uniform_config()
        signals = realize([(0.0, 0.0, 0.0)], 2.0, 8.0, config, seed=0)
        assert next(iter(signals.values())).shape == (16,)
        with pytest.raises(ValueError, match=_MESSAGE):
            realize([(0.0, 0.0, 0.0)], 0.3, 8.0, config, seed=0)

    def test_scaffold_simulator(self, base_config: NewtonianScaffoldConfig) -> None:
        """The scaffold simulator: integer works, fractional raises."""
        simulator = NewtonianScaffoldSimulator(base_config)
        names = (base_config.detectors, base_config.witnesses)
        realization = simulator.generate_joint(1.0, 64.0, *names, seed=1)
        assert next(iter(realization.strain.values())).shape == (64,)
        with pytest.raises(ValueError, match=_MESSAGE):
            simulator.generate_joint(0.03, 64.0, *names, seed=1)

    def test_synthesize_joint(self, joint_detector_config, joint_array) -> None:
        """``witness.response.synthesize_joint`` checks the count before the response shape."""
        with pytest.raises(ValueError, match=_MESSAGE):
            synthesize_joint(np.zeros((1, 1, 1)), joint_detector_config, joint_array, 0.03, 16.0, 0)

    def test_realize_joint(self, joint_detector_config, joint_array) -> None:
        """``witness.response.realize_joint``: integer works, fractional raises."""
        signals = realize_joint(joint_detector_config, joint_array, 1.0, 8.0, 0)
        assert all(series.shape == (8,) for series in signals.values())
        with pytest.raises(ValueError, match=_MESSAGE):
            realize_joint(joint_detector_config, joint_array, 0.3, 8.0, 0)

    def test_synthesize_family_joint(self) -> None:
        """``families.response.synthesize_family_joint`` checks the count before the response shape."""
        with pytest.raises(ValueError, match=_MESSAGE):
            synthesize_family_joint(np.zeros((1, 1, 1)), np.zeros((1, 1)), None, 0.03, 16.0, 0)  # type: ignore[arg-type]
