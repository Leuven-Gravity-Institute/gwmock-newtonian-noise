---
title: Newtonian noise alone
description:
    Configure the twelve-test-mass model, read its channel matrix, coherence and
    normalisations, save a result, and draw a seeded strain series, without
    gwmock.
---

This tutorial shows how to use the twelve-test-mass model on its own. You write
a configuration as a Python mapping and as a YAML file, compute the strain
cross-spectral matrix of the three interferometers, read the strain amplitude
and the coherence from it, rescale it to a target with a normalisation, split a
seismic spectrum by wave type, save and load a result, and draw a correlated
strain series with a fixed seed.

## Prerequisites

- The package is installed (`pip install gwmock-newtonian-noise`, Python 3.13 or
  later).
- You have run the [quick start](../quickstart.md). This page assumes you know
  what the channel matrix and the coherence are.

## The script

The script is
[`docs/examples/tutorial_newtonian_noise.py`](https://github.com/Leuven-Gravity-Institute/gwmock-newtonian-noise/blob/main/docs/examples/tutorial_newtonian_noise.py).
Run it with `python docs/examples/tutorial_newtonian_noise.py`; it takes a few
seconds. Every value in it is illustrative, not a measured site.

<!-- fmt:off -->
<!-- prettier-ignore -->
```python
--8<-- "docs/examples/tutorial_newtonian_noise.py"
```

<!-- fmt:on -->

The numbered comments in the script match the steps below.

### 1. Configuration from a mapping

`TwelveTestMassConfig.model_validate` takes a nested mapping:

- `medium`: the homogeneous half-space, `c_p` and `c_s` in m/s and `density` in
  kg/m³.
- `geometry`: the twelve test masses. `d_itm` and `d_etm` are the distances of
  the input and end masses from their vertex along the arm line, `cavity_length`
  is the arm cavity, `tube_spacing` the distance between the two beam tubes of a
  tunnel, `inner_arm` which arm uses the inner tube, and `depth` the depth of
  every mass, all in metres.
- `cavern_radius`: the cavern around every mass in metres, or `null` for none.
- `field`: the seismic field. `spectrum` is the one-axis PSD of the incoming
  field in m²/Hz, a constant or a table (`frequencies` in Hz and `values`,
  interpolated in log-log). The model frequencies must lie inside the table. `p`
  is the P-wave fraction of that spectrum. One `field` is shared by the three
  corners; a list of three gives each corner its own field.

`numerics` (the engine, quadrature by default) and `normalisation` (none by
default) are optional. There are no site defaults: either you give every site
value or you name a preset.

### 2. The same configuration as a YAML file

`TwelveTestMassConfig.from_yaml_file` reads the same keys from a YAML file. A
table can come from a two-column CSV file, `spectrum: {path: spectrum.csv}`; a
relative path refers to the YAML file's folder. The file is read once and its
table is stored in the configuration, so the configuration does not depend on
the file any more. Both spellings give the same configuration, and therefore the
same `config_hash`. `config.to_yaml()` writes a configuration back as YAML.

### 3. Presets

A preset (`preset: et_lf_triangle` or `simplified_400m`) fills the medium, the
geometry, the cavern and `p`; values you give override it. The spectrum is never
part of a preset. `list_presets()` returns the names of the presets. The presets
are **provisional**: using one emits a `UserWarning` and the result has
`metadata["provisional"] == True`. Use your own values for anything you publish.
The values of each preset are listed on the
[model page](../twelve_test_mass_model.md#presets-provisional).

### 4. Covariance

`compute_twelve_tm_covariance(config, frequencies)` evaluates the model at the
frequencies you give (Hz, positive). The result holds:

- `channel_matrix`: the strain cross-spectral matrix of the three
  interferometers, shape `(frequencies, 3, 3)`, in 1/Hz. Its diagonal is the
  strain PSD of each interferometer; the square root is the amplitude spectral
  density.
- `corner_blocks`: the displacement cross-spectral matrix of the four test
  masses of each corner, shape `(3, frequencies, 4, 4)`, in m²/Hz.
- `metadata`: the provenance of the run (package version, configuration and its
  hash, engine, preset, normalisation).

The coherence of interferometers $k$ and $l$ is $C_{kl} / \sqrt{C_{kk} C_{ll}}$.
It is complex in general; with identical corners it is real. Its sign and the
cross-spectrum convention are defined on the
[model page](../twelve_test_mass_model.md#notation-and-conventions).

### 5. Normalisations

A normalisation rescales the level of the model so that one output equals a
target curve in 1/Hz. You add it to the configuration as
`normalisation: {mode, target, provenance}`; `provenance` says where the target
comes from and is stored in the metadata.

- `test_mass`: the mean single-test-mass strain PSD of each corner equals the
  target. You can give one target, or a list of three (one per corner).
- `channel_mean`: the mean of the three channel PSDs equals the target.

`channel_mean` multiplies every channel by the same factor at each frequency, so
the coherence does not change. `test_mass` has one factor per corner, which are
equal when the corners are identical, as here. The
[model page](../twelve_test_mass_model.md#normalisations) gives the formulas.

### 6. Wave types

`per_type_psd(S, p)` splits a one-axis PSD into the PSDs of the P, SV and SH
waves: `P = 3 p S` and `SV = SH = 1.5 (1 - p) S`. `p_equipartition(c_p, c_s)`
returns the P fraction of a fully diffuse field, where every mode carries the
same energy; use it if you have no better estimate of `p`.

### 7. Save and load

`save_twelve_result(result, path)` writes a result to one `.npz` file and
`load_twelve_result(path)` reads it back unchanged. The metadata in the file
include the configuration as YAML (`metadata["config_yaml"]`), so you can
rebuild the configuration with `TwelveTestMassConfig.from_yaml`.

### 8. A seeded strain series

`TwelveTestMassJointSimulator` (the `newtonian_body12` backend) draws Gaussian
strain series of the three interferometers that follow the channel matrix. Its
constructor evaluates the model at every frequency of its grid, so a low
sampling rate keeps it fast.
`generate_joint(duration, sampling_frequency, detectors, [])` returns one series
per interferometer in `strain`, in the order of `simulator.detectors`. The same
seed gives the same samples; another seed gives other samples.

There are two ways to draw a series. The default, `synthesis="segmented"`, draws
independent segments of `segment_duration` seconds, so there is a join at every
segment boundary. `synthesis="seamless"` draws one stationary series without
joins; its spectrum is zero below `low_frequency_cutoff` and rises over the next
hertz, and the model is evaluated on the grid of a block of `block_duration`
seconds (64 s by default). Use the seamless series when you estimate spectra or
correlations over long stretches.

## Output

<!-- output:tutorial_newtonian_noise:start -->

```text
== configuration
engine: quadrature, normalisation: none
corners: 3, same field at every corner: True
YAML file gives the same configuration: True
presets: et_lf_triangle, simplified_400m
a preset warns: UserWarning
== covariance
channel matrix: shape (4, 3, 3), test-mass blocks: shape (3, 4, 4, 4)
f [Hz]  strain ASD, IFO 1 [1/sqrt(Hz)]  coherence 1-2
   2.0                      5.909e-19         -0.237
   5.0                      4.702e-20         +0.029
  10.0                      6.584e-21         +0.078
  20.0                      8.107e-22         +0.079
coherence is real here (identical corners): True
identical corners give identical channels: True
provisional: False, engine: quadrature
== normalisations
test_mass: strain ASD of IFO 1 at 2 Hz 9.719e-20, coherence unchanged: True
channel_mean: strain ASD of IFO 1 at 2 Hz 1.768e-19, coherence unchanged: True
== wave types
p of an equipartitioned field: 0.0588
per-type PSD [m^2/Hz] for S = 1e-12: P 1.765e-13, SV 1.412e-12, SH 1.412e-12
== save and load
same channel matrix: True
configuration from the file: True
== strain series
channel order: ET1, ET2, ET3
one series per channel: [(2048,), (2048,), (2048,)]
same seed, same samples: True
another seed, other samples: True
```

<!-- output:tutorial_newtonian_noise:end -->

## Next steps

- [Choosing parameters](../guides/choosing_parameters.md): what to put in each
  field for your own study.
- [Newtonian noise in gwmock](gwmock.md): add this noise to a gwmock simulation,
  together with the instrument noise, with `newtonian_body12_et`.
- [Twelve-test-mass model](../twelve_test_mass_model.md): the equations, the
  engines, the presets and the limits of the model.
- [API: twelve test masses](../api/twelve.md): every class and function used
  here.
