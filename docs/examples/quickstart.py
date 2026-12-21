"""Quick start: the twelve-test-mass covariance of the three interferometers, then a short strain series.

All numbers here are illustrative: the preset is provisional and the seismic spectrum is a flat placeholder, not
a site measurement. Run it with ``python docs/examples/quickstart.py``; the output is shown on
``docs/quickstart.md``.
"""

from __future__ import annotations

import warnings

import numpy as np

from gwmock_newtonian_noise.twelve import (
    TwelveTestMassConfig,
    TwelveTestMassJointSimulator,
    compute_twelve_tm_covariance,
)

# 1. Configuration. The preset supplies the geometry and the medium; the seismic spectrum is always your input.
#    Here it is a flat, illustrative one-axis PSD of the incoming body-wave field, in m^2/Hz.
config = TwelveTestMassConfig.model_validate({"preset": "et_lf_triangle", "field": {"spectrum": 1e-12, "p": 1.0 / 3.0}})

# 2. Covariance at a few frequencies. A preset is provisional, so the model warns once; the warning is recorded
#    here so that the output stays readable.
frequencies = np.array([1.0, 2.0, 5.0, 10.0])
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    result = compute_twelve_tm_covariance(config, frequencies)
print(f"warnings: {len(caught)} ({caught[0].category.__name__}: the preset is provisional)")

matrix = result.channel_matrix  # shape (frequencies, 3, 3): the strain cross-spectral matrix in 1/Hz
print(f"channel matrix: shape {matrix.shape}")
print("f [Hz]  strain ASD, IFO 1 [1/sqrt(Hz)]  coherence, IFOs 1-2")
for frequency, row in zip(frequencies, matrix, strict=True):
    asd = np.sqrt(row[0, 0].real)
    coherence = (row[0, 1] / np.sqrt(row[0, 0].real * row[1, 1].real)).real
    print(f"{frequency:6.1f}  {asd:29.3e}  {coherence:+21.3f}")

# 3. A short correlated strain series from the same configuration (the ``newtonian_body12`` backend). A low
#    sampling rate keeps the covariance step fast: the model is evaluated at every frequency bin of a segment.
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # the same provisional-preset warning as above
    simulator = TwelveTestMassJointSimulator(config, sampling_frequency=16.0, segment_duration=8.0, seed=42)
covariance = simulator.covariance()  # the matrix the samples follow, on the segment's frequency grid
detectors = list(simulator.detectors)
print(f"segment covariance: {covariance.frequencies.size} frequencies, {covariance.frequencies[-1]:g} Hz at the top")
realization = simulator.generate_joint(8.0, 16.0, detectors, [], seed=42)
print(f"detectors: {', '.join(detectors)}")
for name, series in realization.strain.items():
    print(f"{name}: {series.size} samples, dtype {series.dtype}")
again = simulator.generate_joint(8.0, 16.0, detectors, [], seed=42)
same = all(np.array_equal(realization.strain[name], again.strain[name]) for name in detectors)
print(f"same seed, same samples: {same}")
