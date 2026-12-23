"""Tutorial: seismometers that observe the same Rayleigh-wave field as the detector (``newtonian_rayleigh``).

It places witness sensors and nested arrays, gives them self-noise, computes the joint strain and witness covariance
and the strain-witness coherence, derives an upper bound on a linear subtraction from that covariance, and draws a
seeded realization. Every value is illustrative, not a site or an instrument. Run it with
``python docs/examples/tutorial_seismometers.py``; the output is shown on ``docs/tutorials/seismometers.md``.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from gwmock_newtonian_noise.detector import DetectorResponseConfig, equilateral_triangle, shared_vertex_layout
from gwmock_newtonian_noise.joint import NewtonianJointSimulator
from gwmock_newtonian_noise.seismic import (
    ElasticHalfSpace,
    RayleighWaveFieldConfig,
    power_law_psd,
    uniform_directional_density,
)
from gwmock_newtonian_noise.witness import (
    CorrelatedNoise,
    DiagonalNoise,
    NestedArrayMode,
    SensorQuantity,
    WitnessArray,
    WitnessSensor,
    constant_response,
    effective_rank,
    joint_covariance,
    nested_disk_array,
    participation_ratio,
)

SAMPLING_FREQUENCY = 8.0  # Hz
SEGMENT_DURATION = 4.0  # s

# 1. The seismic field and the detector. Every value is illustrative. Speeds in m/s, density in kg/m^3, lengths in m,
#    the PSD of the vertical surface displacement in m^2/Hz. ``n_azimuth`` must be clearly larger than the
#    phase 2 pi f L / c_R across the 10 km triangle at the highest frequency.
geometry = equilateral_triangle(10_000.0)
field = RayleighWaveFieldConfig(
    medium=ElasticHalfSpace(p_wave_speed=4000.0, s_wave_speed=2300.0, density=2500.0),
    surface_displacement_psd=power_law_psd(reference_frequency=1.0, reference_psd=1e-16, exponent=4.0),
    directional_density=uniform_directional_density,
    n_azimuth=160,
)
detector = DetectorResponseConfig(field=field, layout=shared_vertex_layout(geometry, test_mass_depth=100.0), n_depth=48)
speed = field.medium.rayleigh_phase_velocity
phase = np.pi * SAMPLING_FREQUENCY * geometry.arm_length / speed
print("== field")
print(f"Rayleigh speed: {speed:.0f} m/s, wavelength at 2 Hz: {speed / 2.0:.0f} m")
print(f"phase across an arm at {SAMPLING_FREQUENCY / 2.0:g} Hz: {phase:.0f} rad, azimuths: {field.n_azimuth}")

# 2. Three sensors on the surface above the test mass of ET1's vertex: position (x, y, z) with z positive downward,
#    sensing axis, measured quantity. ``response`` multiplies the measured quantity (here a constant, in counts per
#    m/s^2), ``self_noise_psd`` is in output units squared per hertz.
x0, y0, _ = geometry.vertices[0]
arm_a, arm_b = geometry.outward_arm_vectors(0)


def displacement_noise(frequency: float) -> float:
    """Return an illustrative self-noise PSD in m^2/Hz, 1 % of the vertical surface displacement PSD."""
    return 1e-18 * frequency**-4


def velocity_noise(frequency: float) -> float:
    """Return the same self-noise as a velocity PSD, in (m/s)^2/Hz."""
    return (2.0 * np.pi * frequency) ** 2 * displacement_noise(frequency)


def counts_noise(frequency: float) -> float:
    """Return the same self-noise for an accelerometer with 1e6 counts per m/s^2, in counts^2/Hz."""
    return 1e12 * (2.0 * np.pi * frequency) ** 4 * displacement_noise(frequency)


vertical = WitnessSensor("VERTICAL", (x0, y0, 0.0), self_noise_psd=displacement_noise)
horizontal = WitnessSensor(
    "HORIZONTAL",
    (x0, y0, 0.0),
    orientation=tuple(arm_a - arm_b),
    quantity=SensorQuantity.VELOCITY,
    self_noise_psd=velocity_noise,
)
counts = WitnessSensor(
    "COUNTS",
    (x0 + 300.0, y0, 0.0),
    quantity=SensorQuantity.ACCELERATION,
    response=constant_response(1e6),
    self_noise_psd=counts_noise,
    output_unit="counts",
)
print("== sensors")
for sensor in (vertical, horizontal, counts):
    axis = ", ".join(f"{value + 0.0:.1f}" for value in sensor.unit_orientation)
    print(
        f"{sensor.name}: {sensor.quantity}, axis ({axis}), |transfer| at 2 Hz {abs(sensor.transfer(2.0)):.3g}", end=""
    )
    print(f" ({sensor.unit}) per m")

# 3. Nested arrays: the first N of eight fixed sites in a disk of radius 400 m around the vertex. With the
#    FIXED_APERTURE order, N changes the density of the array but not its radius.
arrays = [
    nested_disk_array(
        8,
        aperture=400.0,
        max_sensors=8,
        mode=NestedArrayMode.FIXED_APERTURE,
        center=(float(vertex[0]), float(vertex[1])),
        orientation=(0.0, 0.0, 1.0),
        self_noise_psd=displacement_noise,
        name_prefix=f"V{corner}_",
    )
    for corner, vertex in enumerate(geometry.vertices, start=1)
]
print("== nested array")
for n_sensors in (2, 4, 8):
    member = nested_disk_array(
        n_sensors, aperture=400.0, max_sensors=8, mode=NestedArrayMode.FIXED_APERTURE, center=(float(x0), float(y0))
    )
    nested = member.positions() == arrays[0].positions()[:n_sensors]
    print(f"N = {n_sensors}: realized radius {member.realized_radius():.1f} m, first N sites of N = 8: {nested}")

# 4. Noise models. The self-noise PSD belongs to a sensor, its correlation between sensors to the array. The manifest
#    records the geometry, the calibration and the effective rank of the noise covariance.
print("== noise models (8 sensors, at 2 Hz)")
for label, model in (
    ("independent", DiagonalNoise()),
    ("correlated over 300 m", CorrelatedNoise(correlation_length=300.0)),
    ("fully correlated", CorrelatedNoise(correlation_length=1e9)),
):
    noise = replace(arrays[0], noise=model).noise_covariance(2.0)
    print(f"{label}: effective rank {effective_rank(noise)}, participation ratio {participation_ratio(noise):.2f}")
manifest = arrays[0].manifest(reference_frequency=2.0)
print(f"manifest: mode {manifest.mode}, {manifest.active_sensor_count} of {manifest.raw_sensor_count} sensors active")
print(f"manifest: aperture {manifest.aperture:g} m, noise effective rank {manifest.noise_effective_rank}")
without_one = arrays[0].with_missing(("V1_3",)).manifest(reference_frequency=2.0)
print(f"one channel missing: {without_one.active_sensor_count} of {without_one.raw_sensor_count} sensors active")

# 5. The joint covariance of the three strains and all witnesses: the three single sensors and one array per vertex.
#    Only the sensors are joined: a ``noise`` model or ``missing`` mask of the arrays would have to be passed again.
witnesses = WitnessArray(
    sensors=(vertical, horizontal, counts, *(sensor for array in arrays for sensor in array.sensors))
)
simulator = NewtonianJointSimulator(
    detector, witnesses, sampling_frequency=SAMPLING_FREQUENCY, segment_duration=SEGMENT_DURATION, seed=7
)
covariance = simulator.covariance()
order = covariance.channel_order
print("== joint covariance")
print(f"matrix: shape {covariance.matrix.shape}, frequencies 0 to {covariance.frequencies[-1]:g} Hz")
print(f"channel order: {', '.join(order[:7])}, ..., {order[-1]}")
units = {name: simulator.channel_metadata[name].unit for name in order[:6]}
print("units: " + ", ".join(f"{name} {unit}" for name, unit in units.items()))

# 6. Coherence. Dividing by the square roots of the diagonal removes the units. The zero-frequency bin is empty.
matrix = covariance.matrix[1:]
frequencies = covariance.frequencies[1:]
scale = np.sqrt(np.real(np.einsum("faa->fa", matrix)))
coherence = matrix / (scale[:, :, None] * scale[:, None, :])
shown = [int(np.argmin(np.abs(frequencies - f))) for f in (1.0, 2.0, 3.0)]
print("== |coherence| of ET1 with one sensor")
print("f [Hz]  strain ASD [1/sqrt(Hz)]  VERTICAL  HORIZONTAL  COUNTS")
for k in shown:
    values = np.abs(coherence[k, 0, 3:6])
    print(f"{frequencies[k]:6.1f}  {scale[k, 0]:23.3e}  {values[0]:8.3f}  {values[1]:10.3f}  {values[2]:6.3f}")


# 7. The bound on a linear subtraction: the squared multiple coherence between one strain and a set of witnesses is
#    the largest fraction of the strain PSD that any linear combination of these witnesses can remove. It is plain
#    numpy on the covariance; the package has no subtraction tools.
def removable_fraction(coherence_matrix: np.ndarray, strain: str, names: list[str]) -> float:
    """Return the squared multiple coherence of ``strain`` with the witnesses ``names`` at one frequency."""
    row, columns = order.index(strain), [order.index(name) for name in names]
    cross = coherence_matrix[row, columns]
    block = coherence_matrix[np.ix_(columns, columns)]
    return float(np.real(cross @ np.linalg.solve(block, cross.conj())))


sets = {
    "1 vertex, N = 8": [f"V1_{i}" for i in range(8)],
    "3 vertices, N = 2": [f"V{corner}_{i}" for corner in (1, 2, 3) for i in range(2)],
    "3 vertices, N = 4": [f"V{corner}_{i}" for corner in (1, 2, 3) for i in range(4)],
    "3 vertices, N = 8": [f"V{corner}_{i}" for corner in (1, 2, 3) for i in range(8)],
}
print("== upper bound on the removable fraction of the ET1 strain PSD")
print("witnesses           " + "".join(f"{frequencies[k]:6.1f} Hz" for k in shown))
for label, names in sets.items():
    print(f"{label:20s}" + "".join(f"{removable_fraction(coherence[k], 'ET1', names):9.3f}" for k in shown))

# The same bound with too few azimuths: 64 do not resolve the phase between distant vertices, so their correlation is
# wrong.
for n_azimuth in (64, 160, 320):
    check = joint_covariance(
        np.array([3.75]), replace(detector, field=replace(field, n_azimuth=n_azimuth)), witnesses
    ).matrix[0]
    level = np.sqrt(np.real(np.diag(check)))
    bound = removable_fraction(check / np.outer(level, level), "ET1", sets["1 vertex, N = 8"])
    print(f"n_azimuth = {n_azimuth}: 1 vertex, N = 8 at 3.75 Hz: {bound:.3f}")

# 8. A seeded realization. The process is a sequence of independent segments of ``segment_duration`` seconds, so
#    spectra are estimated on windows that coincide with the segments.
N_SEGMENTS = 512
detectors, channels = list(simulator.detectors), list(simulator.witnesses)
realization = simulator.generate_joint(N_SEGMENTS * SEGMENT_DURATION, SAMPLING_FREQUENCY, detectors, channels)
print("== realization")
print(f"strain channels: {len(realization.strain)}, witness channels: {len(realization.witness)}")
print(f"samples per channel: {realization.strain['ET1'].size}")
short = simulator.generate_joint(SEGMENT_DURATION, SAMPLING_FREQUENCY, detectors, channels, seed=7)
print(f"same seed, same samples: {np.array_equal(short.strain['ET1'], realization.strain['ET1'][:32])}")
other = simulator.generate_joint(SEGMENT_DURATION, SAMPLING_FREQUENCY, detectors, channels, seed=8)
print(f"another seed, other samples: {not np.array_equal(other.strain['ET1'], short.strain['ET1'])}")

window = simulator.segment_samples
pair = np.stack([realization.strain["ET1"], realization.witness["HORIZONTAL"]])
k = shown[1] + 1  # the 2 Hz bin, counted from zero frequency
model = covariance.matrix[k]
column = order.index("HORIZONTAL")
print("at 2 Hz              PSD ET1 / model  |coherence| ET1-HORIZONTAL")
print(f"{'model':20s} {1.0:15.2g}  {abs(coherence[shown[1], 0, column]):26.2f}")
for label, start in (("aligned windows", 0), ("shifted by half", window // 2)):
    n_windows = (pair.shape[1] - start) // window
    spectra = np.fft.rfft(pair[:, start : start + n_windows * window].reshape(2, n_windows, window), axis=-1)[..., k]
    estimate = 2.0 / (SAMPLING_FREQUENCY * window) * (spectra @ spectra.conj().T) / n_windows
    ratio = estimate[0, 0].real / model[0, 0].real
    value = abs(estimate[0, 1]) / np.sqrt(estimate[0, 0].real * estimate[1, 1].real)
    print(f"{label:20s} {ratio:15.2g}  {value:26.2f}")
