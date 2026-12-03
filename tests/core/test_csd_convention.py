"""Package-wide cross-spectral density convention ``C_ab = (2 / (fs N)) E[X_a conj(X_b)]``.

The convention is Harms' (``<x~(f) y~*(f')> = 1/2 delta(f - f') S_xy(f)``) and is stated once
in :mod:`gwmock_newtonian_noise.covariance`. A pure delay ``x_b(t) = x_a(t - tau)`` must give
``C_ab = S_aa exp(+2 pi i f tau)``: that fixes the sign independently of the production
estimators, and every test below checks it through the package's own analytic matrices and
seeded synthesis. All numeric fixtures are UNANCHORED and illustrative.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.signal

from gwmock_newtonian_noise.detector.geometry import equilateral_triangle
from gwmock_newtonian_noise.detector.masses import shared_vertex_layout
from gwmock_newtonian_noise.detector.response import DetectorResponseConfig, strain_covariance
from gwmock_newtonian_noise.families import FamilyJointModel, RayleighFamily
from gwmock_newtonian_noise.families.response import family_joint_mode_responses, synthesize_family_joint
from gwmock_newtonian_noise.seismic.field import RayleighWaveFieldConfig, analytic_covariance
from gwmock_newtonian_noise.seismic.medium import ElasticHalfSpace
from gwmock_newtonian_noise.seismic.spectrum import power_law_psd, uniform_directional_density
from gwmock_newtonian_noise.witness.array import ExplicitNoise, WitnessArray
from gwmock_newtonian_noise.witness.response import joint_covariance, joint_mode_responses, synthesize_joint
from gwmock_newtonian_noise.witness.sensor import WitnessSensor

pytestmark = pytest.mark.unit

_FS = 32.0
_DURATION = 4.0
_N = round(_FS * _DURATION)
#: Timing offset in seconds: ``x_b(t) = x_a(t - tau)``.
_TAU = 0.05
_FLAT_PSD = power_law_psd(reference_frequency=1.0, reference_psd=1.0, exponent=0.0)
_MEDIUM = ElasticHalfSpace(p_wave_speed=5800.0, s_wave_speed=3200.0, density=2700.0)
#: Phase-agreement bound, in sampling sigmas, for the partially coherent noise test.
_SIGMAS = 5.0


def _field(**overrides) -> RayleighWaveFieldConfig:
    kwargs = {
        "medium": _MEDIUM,
        "surface_displacement_psd": _FLAT_PSD,
        "directional_density": uniform_directional_density,
        "n_azimuth": 16,
    }
    kwargs.update(overrides)
    return RayleighWaveFieldConfig(**kwargs)


def _config(**field_overrides) -> DetectorResponseConfig:
    return DetectorResponseConfig(
        field=_field(**field_overrides),
        layout=shared_vertex_layout(equilateral_triangle(10_000.0), test_mass_depth=20.0),
        n_depth=48,
    )


def _grid() -> np.ndarray:
    return np.fft.rfftfreq(_N, d=1.0 / _FS)


def _interior() -> np.ndarray:
    frequencies = _grid()
    return (frequencies > 0.3) & (frequencies < _FS / 2.0 - 0.3)


def _delayed_pair() -> WitnessArray:
    """Two co-located, noiseless sensors; ``B`` records ``A`` delayed by ``_TAU``."""
    return WitnessArray(
        sensors=(
            WitnessSensor(name="A", position=(0.0, 0.0, 0.0)),
            WitnessSensor(name="B", position=(0.0, 0.0, 0.0), timing_offset=_TAU),
        )
    )


def _periodogram(spectra: np.ndarray) -> np.ndarray:
    """Return ``(2 / (fs N)) X_a conj(X_b)`` as ``(n_freq, n_channel, n_channel)``."""
    return np.einsum("af,bf->fab", spectra, spectra.conj()) * (2.0 / (_FS * _N))


class TestPureDelay:
    """A delayed copy has ``C_ab = S_aa exp(+2 pi i f tau)``."""

    def test_analytic_two_channel_covariance(self) -> None:
        """The package's analytic joint covariance of a co-located delayed pair carries ``exp(+i w tau)``."""
        frequencies = _grid()[_interior()]
        witness = joint_covariance(frequencies, _config(), _delayed_pair()).witness_block()
        expected_phase = np.exp(2j * np.pi * frequencies * _TAU)
        np.testing.assert_allclose(witness[:, 0, 1], witness[:, 0, 0] * expected_phase, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(witness[:, 1, 0], witness[:, 0, 0] * np.conj(expected_phase), rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(witness[:, 0, 0], witness[:, 1, 1], rtol=1e-12, atol=0.0)

    def test_seeded_realizations_reproduce_the_delay_phase(self) -> None:
        """Seeded realizations, estimated with averaged ``rfft`` products, have the analytic delay phase.

        The two channels are exactly coherent and share every mode amplitude, and the field
        sits on the ``rfft`` grid, so the cross-periodogram of even one realization has the
        analytic phase to rounding error; the tolerance is therefore ``1e-9`` rad, and the
        average over seeds only guards against a seed-dependent sign.
        """
        config = _config()
        array = _delayed_pair()
        frequencies = _grid()
        responses = joint_mode_responses(frequencies, config, array)
        accumulator = np.zeros((frequencies.size, 5, 5), dtype=complex)
        order = (*config.layout.geometry.names, *array.channel_names)
        for seed in range(4):
            signals = synthesize_joint(responses, config, array, _DURATION, _FS, seed)
            accumulator += _periodogram(np.array([np.fft.rfft(signals[name]) for name in order]))
        empirical = accumulator / 4.0
        interior = _interior()
        measured = np.angle(empirical[interior, 3, 4] / np.abs(empirical[interior, 3, 4]))
        expected = np.angle(np.exp(2j * np.pi * frequencies[interior] * _TAU))
        np.testing.assert_allclose(np.exp(1j * measured), np.exp(1j * expected), atol=1e-9)

    @pytest.mark.parametrize("path", ["witness", "family"])
    def test_noise_synthesis_reproduces_a_complex_covariance(self, path: str) -> None:
        """Seeded synthesis of an explicit complex noise covariance reproduces it as ``E[X_a conj(X_b)]``.

        Runs through both synthesis paths (:func:`synthesize_joint` and
        :func:`synthesize_family_joint`). With coherence ``g = 0.8`` and ``K``
        realizations the cross phase has standard error ``sqrt((1 - g^2) / (2 K g^2))``;
        every interior bin must be within ``_SIGMAS`` of the analytic delay phase.
        """
        coherence = 0.8
        realizations = 400

        def covariance(frequency: float) -> np.ndarray:
            phase = np.exp(2j * np.pi * frequency * _TAU)
            return np.array([[1.0, coherence * phase], [coherence * np.conj(phase), 1.0]])

        array = WitnessArray(
            sensors=(
                WitnessSensor(name="A", position=(0.0, 0.0, 0.0)),
                WitnessSensor(name="B", position=(0.0, 0.0, 0.0)),
            ),
            noise=ExplicitNoise(channel_order=("A", "B"), covariance_callable=covariance),
        )
        config = _config(surface_displacement_psd=np.zeros_like)
        frequencies = _grid()
        order = (*config.layout.geometry.names, *array.channel_names)
        if path == "witness":
            responses = joint_mode_responses(frequencies, config, array)

            def realize(seed: int) -> dict[str, np.ndarray]:
                return synthesize_joint(responses, config, array, _DURATION, _FS, seed)

        else:
            family = RayleighFamily(field=config.field, n_depth=8)
            model = FamilyJointModel(family=family, layout=config.layout, array=array, cavity=None)
            family_responses, power = family_joint_mode_responses(frequencies, model)

            def realize(seed: int) -> dict[str, np.ndarray]:
                return synthesize_family_joint(family_responses, power, model, _DURATION, _FS, seed)

        accumulator = np.zeros((frequencies.size, 5, 5), dtype=complex)
        for seed in range(realizations):
            signals = realize(seed)
            accumulator += _periodogram(np.array([np.fft.rfft(signals[name]) for name in order]))
        empirical = (accumulator / realizations)[:, 3:, 3:]
        interior = _interior()
        phase_error = np.abs(np.angle(empirical[interior, 0, 1] * np.exp(-2j * np.pi * frequencies[interior] * _TAU)))
        sigma = np.sqrt((1.0 - coherence**2) / (2.0 * realizations * coherence**2))
        assert float(np.max(phase_error)) < _SIGMAS * sigma


class TestConventionProperties:
    """Hermitian symmetry, realness of isotropic cases and the scipy relation."""

    def test_joint_covariance_is_hermitian(self) -> None:
        """Every slice of the analytic joint matrix equals its conjugate transpose.

        The strain-witness entries are ~1e-28 against ~1e-22 on the diagonal, so the
        tolerance is relative to the largest entry of each slice: summation order
        differs between platforms (macOS CI) and leaves rounding noise at that scale.
        """
        matrix = joint_covariance(_grid()[_interior()], _config(), _delayed_pair()).matrix
        scale = np.max(np.abs(matrix), axis=(1, 2), keepdims=True)
        asymmetry = np.abs(matrix - np.conj(np.swapaxes(matrix, 1, 2)))
        assert np.all(asymmetry <= 1e-12 * scale), float(np.max(asymmetry / scale))

    def test_isotropic_strain_covariance_is_real(self) -> None:
        """The isotropic detector strain matrix is real, hence unchanged by the convention."""
        frequencies = np.array([0.5, 2.0, 5.0])
        matrix = strain_covariance(frequencies, _config()).matrix
        np.testing.assert_allclose(matrix.imag, 0.0, atol=1e-12 * np.max(np.abs(matrix)))

    def test_isotropic_field_covariance_is_real(self) -> None:
        """An isotropic vertical field pair has a real cross-spectrum (J0), whatever the convention."""
        positions = [(0.0, 0.0, 0.0), (20.0, 0.0, 0.0)]
        matrix = analytic_covariance(positions, np.array([2.0, 5.0]), _field(), components=("z",))
        np.testing.assert_allclose(matrix.imag, 0.0, atol=1e-12)

    def test_scipy_csd_is_the_conjugate(self) -> None:
        """``scipy.signal.csd(x_a, x_b)`` equals ``C_ba`` here, and a circular delay gives ``exp(+2 pi i f tau)``."""
        shift = 4
        x_a = np.random.default_rng(5).standard_normal(_N)
        x_b = np.roll(x_a, shift)  # x_b(t) = x_a(t - shift / fs), exact on the DFT grid
        ours = _periodogram(np.fft.rfft(np.stack([x_a, x_b]), axis=1))
        _, reference = scipy.signal.csd(x_a, x_b, fs=_FS, window="boxcar", nperseg=_N, detrend=False)
        inner = slice(1, -1)
        np.testing.assert_allclose(ours[inner, 1, 0], reference[inner], rtol=1e-9, atol=0.0)
        np.testing.assert_allclose(ours[inner, 0, 1], np.conj(reference[inner]), rtol=1e-9, atol=0.0)
        frequencies = _grid()[inner]
        np.testing.assert_allclose(
            ours[inner, 0, 1],
            ours[inner, 0, 0] * np.exp(2j * np.pi * frequencies * shift / _FS),
            rtol=1e-9,
            atol=1e-12,
        )
