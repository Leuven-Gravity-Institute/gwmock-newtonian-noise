"""Tutorial: the Newtonian noise of the twelve test masses alone, from configuration to a seeded strain series.

It configures the model from a mapping and from a YAML file, reads the channel matrix, the coherence and the two
normalisations, splits a spectrum by wave type, saves and loads a result, and draws a seamless ``newtonian_body12``
series. Every value is illustrative, not a site. Run it with ``python docs/examples/tutorial_newtonian_noise.py``;
the output is shown on ``docs/tutorials/newtonian_noise.md``.
"""

from __future__ import annotations

import tempfile
import warnings
from pathlib import Path

import numpy as np

from gwmock_newtonian_noise.twelve import (
    TwelveTestMassConfig,
    TwelveTestMassJointSimulator,
    compute_twelve_tm_covariance,
    list_presets,
    load_twelve_result,
    p_equipartition,
    per_type_psd,
    save_twelve_result,
)

# 1. Configuration from a mapping. Every value is illustrative. Speeds in m/s, density in kg/m^3, lengths in m.
#    The seismic spectrum is a table (frequencies in Hz, one-axis PSD of the incoming field in m^2/Hz),
#    interpolated in log-log; the model frequencies must stay inside it.
settings = {
    "medium": {"c_p": 5000.0, "c_s": 2500.0, "density": 2700.0},
    "geometry": {
        "d_itm": 64.0,
        "d_etm": 536.0,
        "cavity_length": 10_000.0,
        "tube_spacing": 4.0,
        "inner_arm": "positive",
        "depth": 300.0,
    },
    "cavern_radius": 10.0,
    "field": {
        "spectrum": {"frequencies": [1.0, 10.0, 100.0], "values": [1e-12, 1e-14, 1e-16]},
        "p": 1.0 / 3.0,
    },
}
config = TwelveTestMassConfig.model_validate(settings)
print("== configuration")
print(f"engine: {config.numerics.engine}, normalisation: {config.normalisation.mode}")
print(f"corners: {len(config.fields)}, same field at every corner: {len(set(config.fields)) == 1}")

# 2. The same configuration as a YAML file, with the spectrum in a two-column CSV file next to it. The table is
#    read once and stored in the configuration, so both spellings give the same configuration and hash.
yaml_text = """\
medium: {c_p: 5000.0, c_s: 2500.0, density: 2700.0}
geometry:
  d_itm: 64.0
  d_etm: 536.0
  cavity_length: 10000.0
  tube_spacing: 4.0
  inner_arm: positive
  depth: 300.0
cavern_radius: 10.0
field:
  spectrum: {path: spectrum.csv}
  p: 0.3333333333333333
"""
csv_text = "frequency, psd\n1, 1e-12\n10, 1e-14\n100, 1e-16\n"
with tempfile.TemporaryDirectory() as folder:
    (Path(folder) / "spectrum.csv").write_text(csv_text, encoding="utf-8")
    (Path(folder) / "site.yaml").write_text(yaml_text, encoding="utf-8")
    from_yaml = TwelveTestMassConfig.from_yaml_file(Path(folder) / "site.yaml")
print(f"YAML file gives the same configuration: {from_yaml.config_hash == config.config_hash}")

# 3. A preset fills the site parameters (not the spectrum). Presets are provisional, so using one warns.
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    compute_twelve_tm_covariance(
        TwelveTestMassConfig.model_validate({"preset": "et_lf_triangle", "field": {"spectrum": 1e-12}}), [5.0]
    )
print(f"presets: {', '.join(list_presets())}")
print(f"a preset warns: {caught[0].category.__name__}")

# 4. Covariance. ``channel_matrix`` is the strain cross-spectral matrix of the three interferometers, shape
#    (frequencies, 3, 3), in 1/Hz. Its diagonal gives the strain PSD of each interferometer, its normalised
#    off-diagonal entries the coherence between two of them.
frequencies = np.array([2.0, 5.0, 10.0, 20.0])
result = compute_twelve_tm_covariance(config, frequencies)
matrix = result.channel_matrix
psd = np.real(np.einsum("fkk->fk", matrix))
coherence_12 = matrix[:, 0, 1] / np.sqrt(psd[:, 0] * psd[:, 1])
print("== covariance")
print(f"channel matrix: shape {matrix.shape}, test-mass blocks: shape {result.corner_blocks.shape}")
print("f [Hz]  strain ASD, IFO 1 [1/sqrt(Hz)]  coherence 1-2")
for f, asd, value in zip(frequencies, np.sqrt(psd[:, 0]), coherence_12.real, strict=True):
    print(f"{f:6.1f}  {asd:29.3e}  {value:+13.3f}")
print(f"coherence is real here (identical corners): {np.allclose(coherence_12.imag, 0.0)}")
print(f"identical corners give identical channels: {np.allclose(psd, psd[:, :1], rtol=1e-9, atol=0.0)}")
print(f"provisional: {result.metadata['provisional']}, engine: {result.metadata['engine']}")

# 5. Normalisations rescale the level to a target curve in 1/Hz (illustrative here). ``test_mass``: the mean
#    single-test-mass strain PSD of every corner equals the target (one factor per corner and frequency).
#    ``channel_mean``: the mean of the three channel PSDs equals the target (one factor per frequency), so the
#    coherence does not change. With identical corners the ``test_mass`` factors are equal too.
print("== normalisations")
normalised = {
    "test_mass": {"frequencies": [1.0, 100.0], "values": [1e-37, 1e-47]},
    "channel_mean": {"frequencies": [1.0, 100.0], "values": [1e-36, 1e-46]},
}
for mode, target in normalised.items():
    rescaled = compute_twelve_tm_covariance(
        TwelveTestMassConfig.model_validate(
            {**settings, "normalisation": {"mode": mode, "target": target, "provenance": "illustrative target"}}
        ),
        frequencies,
    )
    channel = np.real(np.einsum("fkk->fk", rescaled.channel_matrix))
    same = np.allclose(rescaled.channel_matrix[:, 0, 1] / np.sqrt(channel[:, 0] * channel[:, 1]), coherence_12)
    print(f"{mode}: strain ASD of IFO 1 at 2 Hz {np.sqrt(channel[0, 0]):.3e}, coherence unchanged: {same}")

# 6. The P fraction ``p`` splits the one-axis PSD S of the incoming field into one PSD per wave type:
#    P = 3 p S and SV = SH = 1.5 (1 - p) S. ``p_equipartition`` is the P fraction of a fully diffuse field.
p_diffuse = p_equipartition(5000.0, 2500.0)
types = per_type_psd(1e-12, p_diffuse)
print("== wave types")
print(f"p of an equipartitioned field: {p_diffuse:.4f}")
print("per-type PSD [m^2/Hz] for S = 1e-12: " + ", ".join(f"{k} {float(v):.3e}" for k, v in types.items()))

# 7. Save a result to one .npz file and read it back: arrays and metadata (with the configuration as YAML)
#    come back unchanged.
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "covariance.npz"
    save_twelve_result(result, path)
    loaded = load_twelve_result(path)
print("== save and load")
print(f"same channel matrix: {np.array_equal(loaded.channel_matrix, result.channel_matrix)}")
print(f"configuration from the file: {TwelveTestMassConfig.from_yaml(loaded.metadata['config_yaml']) == config}")

# 8. A seeded strain series. ``synthesis="seamless"`` draws one stationary process (no joins between segments);
#    the spectrum is zero below ``low_frequency_cutoff``, and the model is evaluated on the frequency grid of a
#    64 s block, so a low sampling rate keeps the constructor fast.
simulator = TwelveTestMassJointSimulator(
    config, sampling_frequency=16.0, synthesis="seamless", low_frequency_cutoff=1.0, seed=7
)
detectors = list(simulator.detectors)
realization = simulator.generate_joint(128.0, 16.0, detectors, [])
print("== strain series")
print(f"channel order: {', '.join(detectors)}")
print(f"one series per channel: {[series.shape for series in realization.strain.values()]}")
again = TwelveTestMassJointSimulator(
    config, sampling_frequency=16.0, synthesis="seamless", low_frequency_cutoff=1.0, seed=7
).generate_joint(128.0, 16.0, detectors, [])
same = all(np.array_equal(realization.strain[name], again.strain[name]) for name in detectors)
print(f"same seed, same samples: {same}")
other = simulator.generate_joint(128.0, 16.0, detectors, [], seed=8)
print(f"another seed, other samples: {not np.array_equal(other.strain['ET1'], realization.strain['ET1'])}")
