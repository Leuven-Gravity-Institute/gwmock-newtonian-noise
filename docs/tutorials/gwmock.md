---
title: Newtonian noise in gwmock
description:
    Add the correlated Newtonian noise of the twelve test masses to your
    instrument noise in a gwmock simulation, with the newtonian_body12_et
    backend.
---

This tutorial shows how to add the Newtonian noise to a gwmock simulation. You
write the instrument noise curves, put them in one gwmock configuration file
together with the Newtonian-noise model, run `gwmock simulate`, and find the
strain files it writes. A script builds the same backend in Python, without
gwmock, so that you can try the options quickly. The last section explains the
options for high sampling rates.

## Prerequisites

- The [quick start](../quickstart.md) and the tutorial
  [Newtonian noise alone](newtonian_noise.md), which explains the `nn_config`
  part of the file.
- gwmock, installed with the extra of this package:

    ```bash
    pip install "gwmock-newtonian-noise[gwmock]"
    ```

    The package itself does not need gwmock; the extra is only needed to run the
    backend from a gwmock configuration file.

## Instrument noise curves

The backend `newtonian_body12_et` adds two noises on one sample grid:

- the instrument noise of each interferometer, Gaussian and independent between
  interferometers, from one PSD file per interferometer, and
- the correlated Newtonian noise of the twelve test masses, from the model.

Each PSD file has two columns: the frequency in Hz and the strain PSD in 1/Hz.
It must cover the range from `low_frequency_cutoff` (1 Hz by default) to the
Nyquist frequency. **The curves must not contain the Newtonian noise** that the
model computes; otherwise it is counted twice. If your noise budget includes a
Newtonian-noise term, take it out of the curves first.

The script below writes three such files with an illustrative curve, not a
detector curve. To write them for a gwmock run, use its `--write-psd` option:

```bash
python docs/examples/tutorial_gwmock.py --write-psd my_run
```

This writes `my_run/psd/instrument_E1.txt`, `instrument_E2.txt` and
`instrument_E3.txt`. Copy the configuration file below into `my_run` too:

```bash
cp docs/examples/tutorial_gwmock.yaml my_run/
```

## The configuration file

The file is
[`docs/examples/tutorial_gwmock.yaml`](https://github.com/Leuven-Gravity-Institute/gwmock-newtonian-noise/blob/main/docs/examples/tutorial_gwmock.yaml).
Every value in it is illustrative.

```yaml
--8<-- "docs/examples/tutorial_gwmock.yaml"
```

- `globals.simulator-arguments` sets the run: `sampling-frequency` in Hz, the
  `duration` of one output file in seconds, the `total-duration` of the run and
  the GPS `start-time`.
- `orchestration.noise.backend` names this package's backend,
  `newtonian_body12_et`.
- `orchestration.noise.arguments` are the keyword arguments of the backend,
  `NewtonianNoiseWithInstrument`. `nn_config` is the Newtonian-noise model, as
  in [Newtonian noise alone](newtonian_noise.md); it can also be the path of a
  YAML file. `instrument_psd_files` maps each channel name to its PSD file;
  relative paths refer to the folder you run gwmock in. `detectors` gives the
  three channel names in the order of the model's interferometers. `duration`
  and `sampling_frequency` must repeat the values of `globals`, because the
  backend is built from these arguments alone. `seed` fixes the noise.
- `orchestration.noise.output` sets the folder and the file names.

This file is a minimal version of the reference configuration
[`docs/examples/gwmock_newtonian_noise.yaml`](https://github.com/Leuven-Gravity-Institute/gwmock-newtonian-noise/blob/main/docs/examples/gwmock_newtonian_noise.yaml),
which lists and explains every option of the backend: `low_frequency_cutoff`,
`block_duration`, `kappa`, the LF/HF combination (`mode: lfhf`) and the
cavern-acoustic term, and the high-rate options below.

## Run it with gwmock

From the folder that holds the configuration file and `psd/` (`my_run` above):

```bash
gwmock simulate tutorial_gwmock.yaml
```

gwmock first builds the backend, which computes the Newtonian-noise covariance
and logs its progress; then it writes the noise one output file at a time. With
the file above it writes two 64 s files per interferometer to `output/noise/`,
named from `file_name`:

```text
output/noise/E-E1_STRAIN_NOISE-1577491218-64.hdf5
output/noise/E-E1_STRAIN_NOISE-1577491282-64.hdf5
output/noise/E-E2_STRAIN_NOISE-1577491218-64.hdf5
...
```

Each file holds one strain time series, named after the channel (`E1:STRAIN`),
with its start time and sampling interval. gwmock-data, which gwmock installs,
reads it:

```python
from gwmock_data.io import read_hdf5

series = read_hdf5("output/noise/E-E1_STRAIN_NOISE-1577491218-64.hdf5")["E1:STRAIN"]
print(series.t0, series.dt, series.data.size)
```

gwmock also writes the metadata of each output file to `metadata/`; with them it
can reproduce any single file (`gwmock simulate --help`).

## The script

The script is
[`docs/examples/tutorial_gwmock.py`](https://github.com/Leuven-Gravity-Institute/gwmock-newtonian-noise/blob/main/docs/examples/tutorial_gwmock.py).
It does not run gwmock: it reads `orchestration.noise.arguments` from the
configuration file and builds the backend with them in Python, as gwmock does.
It shows the channels, sizes and options of a run, not the samples of the files:
gwmock drives the backend itself, so its files hold other samples. A gwmock run
is reproduced by its seed and its metadata files. Run it with
`python docs/examples/tutorial_gwmock.py`; it takes a few seconds.

<!-- fmt:off -->
<!-- prettier-ignore -->
```python
--8<-- "docs/examples/tutorial_gwmock.py"
```

<!-- fmt:on -->

The numbered comments match these steps:

1. **PSD files.** `write_psd_files` writes the three illustrative curves.
2. **The configuration file.** The script reads the YAML file and takes the
   backend's arguments from it, the same mapping gwmock passes.
3. **The backend.** `NewtonianNoiseWithInstrument(**arguments)` builds both
   noises. `generate(duration, sampling_frequency, detectors)` returns a
   dictionary from channel name to strain array: one output file's worth of
   noise. The sampling frequency and the channels are fixed when the backend is
   built.
4. **Seeds.** The same `seed` gives the same samples, run after run; another
   seed gives other noise. One seed fixes both noises: each component derives
   its own seed from it, so changing an instrument curve leaves the
   Newtonian-noise samples unchanged.
5. **Chunks.** gwmock draws a long run as consecutive output files from one
   stream (`generate_stream`). The Newtonian noise does not depend on how the
   run is cut. The instrument noise does not either when the length of one file
   (`duration`) is a multiple of 32 s; other lengths give valid noise, but not
   the same samples as one long call.
6. **High-rate options.** The same backend with `nn_high_frequency_cutoff` and
   `n_grid_points`, explained in the next section.

## Output

<!-- output:tutorial_gwmock:start -->

```text
== configuration
backend: newtonian_body12_et
arguments: nn_config, instrument_psd_files, detectors, duration, sampling_frequency, seed
backend and globals agree on sampling frequency and duration: True
== one output file's worth of noise
channels: E1, E2, E3
E1: 4096 samples (64 s at 64 Hz), dtype float64
E2: 4096 samples (64 s at 64 Hz), dtype float64
E3: 4096 samples (64 s at 64 Hz), dtype float64
components: instrument, newtonian_body12
== seeds
same seed, same samples: True
another seed, other samples: True
== chunks
two 32 s chunks equal one 64 s call: True
== high-rate options
nn_high_frequency_cutoff: 20 Hz
n_grid_points: 64
channels: E1, E2, E3
```

<!-- output:tutorial_gwmock:end -->

## High sampling rates

Building the backend evaluates the Newtonian-noise model at every frequency of
one synthesis block (64 s by default), from `low_frequency_cutoff` up to the
Nyquist frequency. At a high sampling rate, such as 4096 or 8192 Hz, that is
many frequencies, the higher ones cost more each, and the model cannot be
evaluated above some kilohertz. Two arguments of the backend solve this:

- `nn_high_frequency_cutoff` (Hz): the Newtonian noise is zero from this
  frequency up, and fades over the hertz below it, so the model is evaluated
  only below it. The instrument noise keeps the full band. Choose a frequency
  where the Newtonian noise is far below the instrument noise; it falls steeply
  with frequency. Set it whenever the Nyquist frequency is above about 1 kHz.
- `n_grid_points`: evaluate the model at this many log-spaced frequencies
  between the two cutoffs and interpolate onto the block's frequencies, instead
  of evaluating every one. Set it when the number of frequencies below the
  cutoff is large (the backend warns above 10 000). A coarse grid can miss
  structure of the spectrum, so compare it once with the full evaluation (no
  `n_grid_points`) for your own configuration.

Add them to `orchestration.noise.arguments`:

```yaml
nn_high_frequency_cutoff: 200.0
n_grid_points: 1024
```

Without a cutoff, a run whose Nyquist frequency is beyond the reach of the model
stops at once with an error that names the frequency and this option. The guide
[Choosing parameters](../guides/choosing_parameters.md#high-sampling-rates)
explains how to choose both values and how to check them.

## Next steps

- [Mitigation and LF/HF combination](mitigation_lfhf.md): reduce the seismic
  field with `kappa` and add a high-frequency stream and a cavern-acoustic term.
- [gwmock noise backend](../api/gwmock.md): every argument of
  `NewtonianNoiseWithInstrument`, the LF/HF combination and the progress log.
- [Backends](../backends.md): the other backends of this package.
- [Twelve-test-mass model](../twelve_test_mass_model.md): the model behind
  `nn_config`.
