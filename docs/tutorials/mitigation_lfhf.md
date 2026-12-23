---
title: Mitigation and LF/HF combination
description:
    Reduce the seismic field with kappa, combine a low-frequency and a
    high-frequency detector stream with a cavern-acoustic term, and read the
    spectrum to expect.
---

This tutorial shows how to extend the noise of the [gwmock tutorial](gwmock.md).
You reduce the seismic field with the mitigation factor `kappa`, combine a
low-frequency (LF) and a high-frequency (HF) detector stream with inverse-noise
weights, add a cavern-acoustic term, and read the spectrum that the output
should have. At the end you compute the same spectrum from arrays, without a
simulator, for a quick study.

## Prerequisites

- The tutorial [Newtonian noise in gwmock](gwmock.md): this page uses its
  instrument curves and its backend arguments.
- The package (`pip install gwmock-newtonian-noise`, Python 3.13 or later). The
  script does not need gwmock; to use the options in a gwmock run, install the
  extra as in that tutorial.

## The script

The script is
[`docs/examples/tutorial_mitigation_lfhf.py`](https://github.com/Leuven-Gravity-Institute/gwmock-newtonian-noise/blob/main/docs/examples/tutorial_mitigation_lfhf.py).
It reads `tutorial_gwmock.yaml` and `tutorial_gwmock.py` from the same folder.
Run it with `python docs/examples/tutorial_mitigation_lfhf.py`; it takes a few
seconds. Every value and every curve in it is illustrative, not a measured site
and not a detector curve.

<!-- fmt:off -->
<!-- prettier-ignore -->
```python
--8<-- "docs/examples/tutorial_mitigation_lfhf.py"
```

<!-- fmt:on -->

The numbered comments in the script match the steps below.

### 1. The curves

There are three PSD files per interferometer, all with the frequency in Hz and
the strain PSD in 1/Hz:

- the **LF instrument noise**: the curve of the gwmock tutorial. As there, it
  must not contain the Newtonian noise;
- the **HF noise**: the total noise of the HF detector;
- the **cavern-acoustic strain noise**: with its own mitigation already applied,
  because `kappa` does not act on it.

The HF and cavern curves must be positive and, like the instrument curve, cover
the range from `low_frequency_cutoff` to the Nyquist frequency. The script uses
a lower seismic level than the gwmock tutorial, so that the Newtonian noise and
the instrument noise both matter.

### 2. Mitigation with `kappa`

`kappa` is an amplitude factor on the seismic field: the ground motion is
`kappa` times smaller, so the Newtonian-noise amplitude is divided by `kappa`
and its PSD by `kappa²`. It is not a subtraction: no sensor data are used, and
the instrument noise does not change. The default is no mitigation.

Give one number for all corners of the triangle, or three numbers, one per
corner, in the order of `detectors`: the first is the corner of the first
interferometer. The backend applies the factor once, as the `level_factor`
`1 / kappa²` of the seismic field at that corner, and records both in its
metadata.

With one number the whole channel matrix is divided by `kappa²` and the
coherence does not change. With `(3, 1, 1)` only one corner is quieter, and all
three channels improve only a little: each interferometer has test masses at all
three corners.

### 3. Conflicts

The backend refuses `kappa` when the configuration already fixes the level:

- a corner with a `level_factor` other than one would be mitigated twice;
- a `normalisation` rescales the result to its target last, so `kappa` would
  have no effect.

Keep one of the two.

### 4. The LF/HF combination

`mode="lfhf"` needs `hf_psd_files`. The LF stream is the sum of the LF
instrument noise, the Newtonian noise and the acoustic term; the HF stream is
independent of it. For each interferometer and frequency the backend adds the
two streams with the weights

$$
w_\mathrm{LF} = \frac{S_\mathrm{HF}}{S_\mathrm{HF} + S_\mathrm{LF}},
\qquad
w_\mathrm{HF} = \frac{S_\mathrm{LF}}{S_\mathrm{HF} + S_\mathrm{LF}},
$$

so the quieter stream counts more and the weights add up to one. They are
computed once, from the spectra of this run, so they change when `kappa`, `a_ac`
or a curve changes. `weights()` returns the frequencies and the two weights, one
column per interferometer. Here the LF stream dominates at low frequency and the
HF stream from about 10 Hz up.

### 5. The spectrum to expect

`combined_covariance()` returns the frequencies and the analytic channel matrix
of the output. Its diagonal is the PSD of each channel. Only the Newtonian noise
is correlated between interferometers, so it alone sets the off-diagonal
entries, reduced by the LF weights. Use this matrix, not the input curves, as
the reference for the output. It holds from 1 Hz above `low_frequency_cutoff` to
1 Hz below the Nyquist frequency, because the noise fades in and out at the
edges.

### 6. Samples and the start-up transient

`generate` and `generate_stream` work as in the gwmock tutorial. The weights are
applied as a filter that is one block long (`block_duration`, 64 s by default)
and has no input before the first sample. The **first half block** (32 s by
default) is therefore a start-up transient: leave it out when you estimate
spectra. It occurs once per run, not at the start of every chunk of a stream.

### 7. The cavern-acoustic term

`a_ac` scales the amplitude of the acoustic term, so its PSD is `a_ac²` times
the curve in `cavern_psd_files`. The term is independent between interferometers
and of all other noises. `a_ac = 0`, the default, switches it off and gives
exactly the samples of a run without the files. The weights take the term into
account: where it is large, the HF stream counts more.

### 8. Without a simulator

`gwmock_newtonian_noise.combination` holds the formulas as functions on arrays:

- `interpolate_psd` reads a curve at your frequencies;
- `lf_total_psd` adds up the LF stream;
- `lfhf_weights` returns the two weights;
- `combined_covariance` returns the channel matrix of the combination.

This is enough for a parameter study, because no samples are drawn. The scan
over `kappa` evaluates the Newtonian-noise model once and divides the matrix by
`kappa²`. The gain from more mitigation is limited: once the Newtonian noise is
below the instrument and acoustic noise, a larger `kappa` hardly changes the
output.

## Output

<!-- output:tutorial_mitigation_lfhf:start -->

```text
== mitigation
kappa 3.0: level_factor 0.111, 0.111, 0.111
kappa (3.0, 1.0, 1.0): level_factor 0.111, 1.000, 1.000
Newtonian-noise ASD [1/sqrt(Hz)]
f [Hz]                             3         5        10        20
no mitigation, E1           1.94e-22  7.43e-23  2.08e-23  5.13e-24
kappa 3, E1                 6.48e-23  2.48e-23  6.94e-24  1.71e-24
kappa (3, 1, 1), E1         1.62e-22  6.18e-23  1.70e-23  3.99e-24
kappa (3, 1, 1), E2         1.63e-22  6.26e-23  1.77e-23  4.45e-24
kappa (3, 1, 1), E3         1.63e-22  6.26e-23  1.77e-23  4.45e-24
== conflicts
ValueError: kappa would be applied twice for corner 0: the configuration already has level_factor=0.25 and kappa=3.0.
ValueError: kappa has no effect with a normalisation (it rescales the level last); remove one of them.
== LF/HF combination
components: instrument, newtonian_body12, instrument_hf, cavern_acoustic
f [Hz]                             3         5        10        20
weight LF, E1                  0.978     0.905     0.338     0.071
weight HF, E1                  0.022     0.095     0.662     0.929
ASD of the output, E1       4.65e-22  7.48e-23  6.23e-24  9.91e-25
coherence E1-E2               -0.003    +0.003    +0.011    +0.001
== samples
channels: E1, E2, E3, 8192 samples each
start-up transient: 32 s, samples to analyse: 6144
== cavern-acoustic term
a_ac = 0 equals no cavern files: True
ASD, a_ac = 0, E1           3.93e-22  5.50e-23  5.62e-24  9.89e-25
ASD, a_ac = 1, E1           4.65e-22  7.48e-23  6.23e-24  9.91e-25
== without a simulator
f [Hz]                             3         5        10        20
kappa 1: weight LF, E1         0.975     0.842     0.105     0.028
kappa 1: ASD, E1            4.98e-22  9.67e-23  7.25e-24  1.01e-24
kappa 3: weight LF, E1         0.978     0.905     0.338     0.071
kappa 3: ASD, E1            4.65e-22  7.48e-23  6.23e-24  9.91e-25
kappa 10: weight LF, E1        0.978     0.913     0.452     0.087
kappa 10: ASD, E1           4.61e-22  7.17e-23  5.67e-24  9.82e-25
```

<!-- output:tutorial_mitigation_lfhf:end -->

## The same options in a gwmock file

The script writes all the PSD files for a gwmock run with its `--write-psd`
option. Copy the [gwmock tutorial's file](gwmock.md#the-configuration-file) into
the same folder:

```bash
python docs/examples/tutorial_mitigation_lfhf.py --write-psd my_run
cp docs/examples/tutorial_gwmock.yaml my_run/
```

Add the options to `orchestration.noise.arguments` in the copy:

```yaml
kappa: 3.0 # or one number per corner: [3.0, 1.0, 1.0]
mode: lfhf
hf_psd_files: { E1: psd/hf_E1.txt, E2: psd/hf_E2.txt, E3: psd/hf_E3.txt }
cavern_psd_files: { E1: psd/cav_E1.txt, E2: psd/cav_E2.txt, E3: psd/cav_E3.txt }
a_ac: 1.0
```

To get the seismic level of this page, also set `nn_config.field.spectrum` to
`1.0e-19`. Then run gwmock in that folder, because the PSD paths are relative to
it:

```bash
cd my_run
gwmock simulate tutorial_gwmock.yaml
```

The start-up transient is the first 32 s of the first output file of each
interferometer. The reference configuration
[`docs/examples/gwmock_newtonian_noise.yaml`](https://github.com/Leuven-Gravity-Institute/gwmock-newtonian-noise/blob/main/docs/examples/gwmock_newtonian_noise.yaml)
explains every option.

## Next steps

- [LF/HF combination](../api/combination.md): the formulas and every function of
  the module.
- [gwmock noise backend](../api/gwmock.md): every argument of
  `NewtonianNoiseWithInstrument`.
- [Twelve-test-mass model](../twelve_test_mass_model.md): the Newtonian-noise
  model behind `nn_config`.
