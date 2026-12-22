---
title: Choosing parameters
description:
    What to put in each field of the twelve-test-mass model and of its
    simulators, with units, allowed values, defaults and advice.
---

This guide answers one question for every input of the twelve-test-mass model:
what do I put here? It covers the configuration (`TwelveTestMassConfig`) and the
arguments of the three entry points that use it:

- `compute_twelve_tm_covariance(config, frequencies)`: the matrix, no samples;
- `TwelveTestMassJointSimulator` (`newtonian_body12`): strain series;
- `NewtonianNoiseWithInstrument` (`newtonian_body12_et`): strain series with
  instrument noise, for gwmock.

If you have not used the model yet, start with the
[first tutorial](../tutorials/newtonian_noise.md). The equations are on the
[model page](../twelve_test_mass_model.md).

In the tables, "required" means that there is no default and "none" that the
option is off. Numbers used as examples are illustrative, not a site.

## Before you start

- **Site values have no defaults.** The medium, the layout, the depth, the
  cavern radius, the seismic spectrum and its P fraction describe your site. You
  give them, or you name a preset and accept its provisional values.
- **Everything else has a default that you can keep** for a first run: the
  engine, the normalisation and most sampling options.
- **Build a configuration from a mapping or a YAML file**
  (`TwelveTestMassConfig.model_validate`, `from_yaml_file`). To change a value,
  change the mapping and validate it again. `model_copy(update=...)` does not
  check the new values.

## The configuration

| Field           | Meaning                               | Default   |
| --------------- | ------------------------------------- | --------- |
| `preset`        | name of a provisional set of values   | none      |
| `medium`        | the rock                              | required  |
| `geometry`      | the positions of the test masses      | required  |
| `cavern_radius` | the cavern around every mass          | required  |
| `field`         | the seismic field, shared or 3 fields | required  |
| `numerics`      | the engine and its options            | see below |
| `normalisation` | rescaling to a target curve           | none      |

### `preset`

A preset fills `medium`, `geometry`, `cavern_radius` and `p`; every value you
give overrides it. It never fills the spectrum. The presets `et_lf_triangle` and
`simplified_400m` are **provisional**: using one emits a warning and marks the
result. Use them to try the package, not for results you publish. Their values
are in the [preset table](../twelve_test_mass_model.md#presets-provisional).

### `medium`

One homogeneous half-space.

| Field     | Unit  | Allowed | Default  | Meaning      |
| --------- | ----- | ------- | -------- | ------------ |
| `c_p`     | m/s   | > `c_s` | required | P-wave speed |
| `c_s`     | m/s   | > 0     | required | S-wave speed |
| `density` | kg/m³ | > 0     | required | mass density |

Take the values of the rock around the test masses, averaged over about one
wavelength (`c_s / f`) at the frequencies you care about. The model has no
layers: if the speeds change strongly with depth, run it with two or three
plausible media and use the spread as an uncertainty. The speeds set where the
coherence changes sign in frequency; the density scales the amplitude.

### `geometry`

The twelve test masses of the triangle. All lengths are along or across the arm
line, in the horizontal plane.

| Field           | Unit | Allowed                | Default  | Meaning                           |
| --------------- | ---- | ---------------------- | -------- | --------------------------------- |
| `d_itm`         | m    | ≥ 0                    | required | vertex to input mass              |
| `d_etm`         | m    | ≥ 0                    | required | far vertex to end mass            |
| `cavity_length` | m    | > 0                    | required | input mass to end mass            |
| `tube_spacing`  | m    | ≥ 0                    | required | between the two tubes of a tunnel |
| `inner_arm`     |      | `positive`, `negative` | required | the arm that uses the inner tube  |
| `depth`         | m    | ≥ 0                    | required | depth of every mass               |
| `orientation`   | rad  | any finite value       | 0        | rotation of the whole triangle    |

- `d_itm` and `d_etm` decide which masses of different interferometers are close
  to each other, so they strongly affect the coherence. Take them from your
  layout, measured from the vertex where the arm lines cross.
- `tube_spacing` and `inner_arm` place the two beams of one tunnel. Set
  `tube_spacing: 0` if your layout does not distinguish the tubes; `inner_arm`
  then has no effect but is still required.
- `depth` is common to all masses. It must be larger than `cavern_radius`.
- `orientation` changes nothing, because the field is the same from every
  horizontal direction. Leave it at 0.

### `cavern_radius`

The radius in metres of a spherical cavern around every test mass, larger than 0
and smaller than `depth`, or `null` for no cavern. It is required, so that
leaving the cavern out is a decision.

For test masses in underground halls, give a radius comparable to the hall. The
result does **not** depend on its value: at leading order the cavern term is the
same for every small sphere. Whether there is a cavern does matter, because
shear waves reach the test masses deep in the rock mainly through it. Use the
radius to check the [validity limit](#validity-limits).

### `field`

The incoming body-wave field at the test masses, before the reflections at the
surface.

| Field            | Unit  | Allowed   | Default  | Meaning                             |
| ---------------- | ----- | --------- | -------- | ----------------------------------- |
| `spectrum`       | m²/Hz | ≥ 0       | required | one-axis displacement PSD           |
| `p`              |       | 0 ≤ x ≤ 1 | required | P-wave fraction of the spectrum     |
| `rayleigh_share` |       | 0 ≤ x < 1 | 0        | Rayleigh share of horizontal PSD    |
| `level_factor`   |       | ≥ 0       | 1        | factor on the level, for mitigation |

`spectrum`, `p` and `rayleigh_share` are each a number or a table. A table is
`{frequencies: [...], values: [...]}` or `{path: file.csv}` with two columns,
needs at least two rows and positive values, and is interpolated in log-log.

- `spectrum` is a **power** spectral density of **displacement** along one axis.
  From an amplitude spectral density, square it; from a velocity PSD, divide by
  `(2πf)²`; from an acceleration PSD, divide by `(2πf)⁴`. Use a number only for
  tests or together with a normalisation: real spectra fall steeply. The table
  must cover every frequency at which the model is evaluated, see
  [frequency coverage](#frequency-coverage). The incoming field is not the total
  motion that a buried seismometer records, which includes the reflected waves;
  the
  [model page](../twelve_test_mass_model.md#field-parameters-level-p-fraction-and-level-factor)
  relates the two.
- `p` is rarely known. `p_equipartition(c_p, c_s)` returns the value of a fully
  diffuse field and is a sensible reference. Run your study for that value and
  for a clearly larger one, such as 1/3, and report both: `p` changes the level
  and the coherence.
- `rayleigh_share` adds an independent surface-wave field that carries this
  fraction of the total horizontal PSD at the depth of the masses. Keep 0 unless
  you want to check how much surface waves matter at your depth.
- `level_factor` is `1 / kappa²` for a field whose amplitude is reduced by
  `kappa`. In a gwmock run use the argument `kappa` instead, never both; see
  [mitigation](../tutorials/mitigation_lfhf.md#2-mitigation-with-kappa).

**One field per corner.** `field` can be a list of exactly three fields, one per
corner of the triangle, for sites that differ in level, `p` or mitigation. Start
with one shared field: the three interferometers are then equivalent, which
makes the result easy to check.

### `normalisation`

Rescales the result so that one output equals a target curve in 1/Hz.

| Field        | Allowed                             | Default | Meaning                     |
| ------------ | ----------------------------------- | ------- | --------------------------- |
| `mode`       | `none`, `test_mass`, `channel_mean` | `none`  | the output that is matched  |
| `target`     | a table; `test_mass`: also three    | none    | the target curve            |
| `provenance` | any text                            | none    | where the target comes from |

- Keep `none` if you know the seismic spectrum.
- Use `test_mass` if you have a Newtonian-noise curve of a **single** test mass.
  Mitigation then belongs in the target.
- Use `channel_mean` if you have a curve for the noise of an interferometer, or
  to compare cases that should differ only in their coherence.

With `test_mass` or `channel_mean`, `target` and `provenance` are required, the
seismic level cancels, and `kappa` is refused. The
[model page](../twelve_test_mass_model.md#normalisations) defines both.

## Numerics

Keep the defaults, `numerics: {}`, unless you want a cross-check.

| Field                | Engine            | Allowed                             | Default      |
| -------------------- | ----------------- | ----------------------------------- | ------------ |
| `engine`             |                   | `quadrature`, `grid`, `closed_form` | `quadrature` |
| `tolerance`          | `quadrature`      | > 0                                 | 1e-6         |
| `n_theta`            | `quadrature`      | ≥ 1                                 | automatic    |
| `n_polar`            | `grid`            | ≥ 2                                 | 8            |
| `n_azimuth`          | `grid`            | ≥ 2, even                           | 12           |
| `rayleigh_n_azimuth` | not `closed_form` | ≥ 4                                 | 64           |

- `engine`: `quadrature` integrates over the incidence angle and controls its
  own node count. `grid` sums over a grid of directions; use it only as an
  independent check. Its default grid is coarse, so raise `n_polar` and
  `n_azimuth` until the result stops changing. `closed_form` describes a full
  space without a surface; use it to see what the surface changes, not for a
  site.
- `tolerance` is the relative change at which the node count is accepted. It is
  far below the uncertainty of any seismic input. A much smaller value can make
  the engine stop with an error because it runs out of nodes.
- `n_theta` fixes the node count and switches the control off. Leave it out.
- `rayleigh_n_azimuth` is the number of directions of the Rayleigh field, used
  only with a positive `rayleigh_share`. Raise it if the result changes when you
  double it.

An option that belongs to another engine is refused.

## Sampling and synthesis

### `compute_twelve_tm_covariance`

`config` and `frequencies` are both required. `frequencies` are in Hz, positive,
in any spacing. You need no sampling choice at all if a matrix is enough for
your study.

### `TwelveTestMassJointSimulator`

| Argument                | Unit | Allowed                  | Default     | Used by   |
| ----------------------- | ---- | ------------------------ | ----------- | --------- |
| `config`                |      | configuration, YAML path | required    | both      |
| `sampling_frequency`    | Hz   | > 0                      | required    | both      |
| `synthesis`             |      | `segmented`, `seamless`  | `segmented` | both      |
| `segment_duration`      | s    | at least two samples     | none        | segmented |
| `block_duration`        | s    | ≥ 64                     | 64          | seamless  |
| `low_frequency_cutoff`  | Hz   | ≥ 0                      | 1           | seamless  |
| `high_frequency_cutoff` | Hz   | see below                | none        | both      |
| `n_grid_points`         |      | ≥ 4                      | none        | both      |
| `detectors`             |      | three different names    | ET1 to ET3  | both      |
| `seed`                  |      | an integer               | none        | both      |

- `sampling_frequency`: at least twice the highest frequency you analyse, with
  some margin. The model is evaluated up to half of it, so a low rate is much
  faster to build. Newtonian noise falls steeply with frequency; a low rate is
  enough unless the series must match other data.
- `synthesis`: `segmented` draws independent segments of `segment_duration`
  seconds, which is then required. Use it when you analyse segments one by one,
  with windows equal to the segments. `seamless` draws one stationary series.
  Use it for long series, for overlapping windows and whenever you are unsure.
- `segment_duration` and `block_duration` set the frequency resolution, one over
  the duration. A longer one resolves finer structure and evaluates the model at
  more frequencies. The default block resolves the smooth spectra of this model.
- `low_frequency_cutoff`: the spectrum is zero below it and rises over the next
  hertz. Take it at least 1 Hz below the lowest frequency you analyse.
- `high_frequency_cutoff`: the Newtonian noise is zero from here up and fades
  over the hertz below. It must be more than 2 Hz above `low_frequency_cutoff`
  (above 0 Hz for `segmented`) and at most half the sampling frequency. Leave it
  out at low rates.
- `n_grid_points`: evaluate the model at this many log-spaced frequencies and
  interpolate. Leave it out until the build is too slow, see
  [high sampling rates](#high-sampling-rates).
- `seed`: give one to make the samples reproducible. Without it every run is
  different; the seed that was drawn is stored in the provenance.
- `detectors`: the names of the three output channels. The order matters: the
  first name is the first interferometer, at the first corner of the triangle.

### `NewtonianNoiseWithInstrument`

Always seamless. These arguments become `orchestration.noise.arguments` in a
gwmock file.

| Argument                   | Unit | Allowed                      | Default  |
| -------------------------- | ---- | ---------------------------- | -------- |
| `nn_config`                |      | configuration, mapping, path | required |
| `instrument_psd_files`     | 1/Hz | one file per detector        | required |
| `detectors`                |      | three different names        | required |
| `duration`                 | s    | > 0                          | required |
| `sampling_frequency`       | Hz   | > 0                          | required |
| `seed`                     |      | an integer                   | none     |
| `low_frequency_cutoff`     | Hz   | ≥ 0; `lfhf`: > 0             | 1        |
| `block_duration`           | s    | ≥ 64                         | 64       |
| `mode`                     |      | `lf`, `lfhf`                 | `lf`     |
| `hf_psd_files`             | 1/Hz | one file per detector        | none     |
| `cavern_psd_files`         | 1/Hz | one file per detector        | none     |
| `a_ac`                     |      | ≥ 0                          | 0        |
| `kappa`                    |      | > 0, one or three numbers    | none     |
| `nn_high_frequency_cutoff` | Hz   | as `high_frequency_cutoff`   | none     |
| `n_grid_points`            |      | ≥ 4                          | none     |

- `nn_config` is the configuration described above.
- `instrument_psd_files` maps each detector name to a two-column file (Hz,
  strain PSD in 1/Hz). The curves must **not** contain the Newtonian noise.
- `detectors` gives the channel names, in the order of the interferometers. The
  first name belongs to the first corner, also for three fields or three `kappa`
  values. The PSD files use the same names as keys. In gwmock, use names that it
  knows, such as `E1`, `E2`, `E3`.
- `duration` and `sampling_frequency` repeat the values of the gwmock run. A
  `duration` that is a multiple of 32 s makes the samples independent of how the
  run is cut into files.
- `seed`: always give one. Without it the run cannot be repeated, because this
  backend does not store the seed that was drawn.
- `sampling_frequency`, `low_frequency_cutoff`, `block_duration` and
  `n_grid_points` are chosen as for the simulator above.
  `nn_high_frequency_cutoff` is its `high_frequency_cutoff`; the instrument
  noise keeps the full band.
- `mode="lfhf"` adds a second, high-frequency detector stream and needs
  `hf_psd_files`. `cavern_psd_files` and `a_ac` add a cavern-acoustic term to
  it. Keep `lf` for a single detector.
- `kappa` is the factor by which the amplitude of the seismic field is reduced,
  one number or one per corner. The default is no mitigation.

The tutorials [Newtonian noise in gwmock](../tutorials/gwmock.md) and
[Mitigation and LF/HF combination](../tutorials/mitigation_lfhf.md) use all of
them.

### Frequency coverage

A table is never extrapolated. The tables of the seismic field and of a
normalisation target must cover the frequencies at which the model is evaluated:

- `compute_twelve_tm_covariance`: the `frequencies` you pass;
- `segmented`: from `1 / segment_duration` up;
- `seamless` and gwmock: from `low_frequency_cutoff` up.

The upper end is half the sampling frequency, or the high-frequency cutoff if
you set one. The instrument, HF and cavern curves must cover
`low_frequency_cutoff` to half the sampling frequency in every case.

Check the instrument curves yourself: with `mode="lf"` a curve that is too short
gives no error, and the instrument noise is missing outside its range. With
`mode="lfhf"` it is refused.

### High sampling rates

The simulators evaluate the model once, when they are built, at every frequency
of a segment or block. The number of frequencies grows with the sampling rate
and with the segment or block duration, and each one costs more the higher it
is. At some kilohertz the quadrature no longer converges, and the simulator
stops with an error that names the frequency. Use both options:

1. Set the high-frequency cutoff where the Newtonian noise is far below the
   instrument noise. The model is then evaluated only below it. This is required
   when half the sampling frequency is beyond the reach of the model.
2. Set `n_grid_points` when many frequencies remain. The simulators warn above
   10 000 evaluations.

`n_grid_points` must resolve the spectrum. Reflections at the surface make it
oscillate with a period of about `c_s / (2 depth)` in frequency. The grid is
logarithmic, so its widest step is at the top:

$$
\Delta f \approx f_\mathrm{max}\,
\frac{\ln(f_\mathrm{max} / f_\mathrm{min})}{n_\mathrm{grid} - 1}
\ll \frac{c_S}{2\,\mathrm{depth}} .
$$

Then check the choice once for your configuration: double `n_grid_points`, or
leave it out, and compare the `covariance()` of two `newtonian_body12`
simulators. This check does not need the full sampling rate: half the rate only
has to reach the cutoff.

## Typical settings

Starting points, not recommendations for a site.

**A matrix or a coherence.** Use `compute_twelve_tm_covariance` with the
frequencies you want to plot. No other option is needed.

**A low-frequency study of strain series**, for example at 32 Hz:

```python
TwelveTestMassJointSimulator(
    config,
    sampling_frequency=32.0,
    synthesis="seamless",
    low_frequency_cutoff=1.0,
    seed=1,
)
```

**A gwmock run at 4096 or 8192 Hz.** Add to `orchestration.noise.arguments`, and
make the instrument curves reach half the sampling frequency:

```yaml
sampling_frequency: 4096.0
nn_high_frequency_cutoff: 200.0
n_grid_points: 1024
```

**A first gwmock test.** Use a low rate such as 64 Hz and neither option, as in
the [gwmock tutorial](../tutorials/gwmock.md).

## Validity limits

- **Frequency, lower end.** The mirrors are treated as free masses, which holds
  above the resonances of their suspensions.
- **Frequency, upper end.** The cavern must be small compared with the
  wavelength: `kR = 2πf R / c_s ≪ 1`, with `R` the cavern radius. For a radius
  of 10 m and `c_s` = 2500 m/s, `kR` reaches 1 at about 40 Hz. The model still
  returns values above that, but do not rely on them; choose the high-frequency
  cutoff so that they do not matter for your study.
- **Depth.** All masses have one depth, and it must exceed the cavern radius.
  The medium is the same from the surface to below the masses.
- **Corners.** The corners of the triangle are independent, because they are
  about 10 km apart. Do not use the model for a layout whose corners are only a
  few wavelengths apart.
- **Not modelled:** layers, attenuation, topography, scattering of the seismic
  waves by the cavern, halls and tunnels of other shapes, and transient sources.

The [limitations](../twelve_test_mass_model.md#limitations) on the model page
give the full list, and
[gravity at a test mass](../twelve_test_mass_model.md#gravity-at-a-test-mass)
derives the cavern term.

## Next steps

- [Newtonian noise alone](../tutorials/newtonian_noise.md): use a configuration.
- [Newtonian noise in gwmock](../tutorials/gwmock.md): use it in a simulation.
- [API: twelve test masses](../api/twelve.md) and
  [gwmock noise backend](../api/gwmock.md): the reference.
