---
title: Quick start
description:
    Install the package, compute the twelve-test-mass covariance of the three
    interferometers and draw a short correlated strain series.
---

This page takes a few minutes. You compute the Newtonian-noise cross-spectral
matrix of the three interferometers of a triangular detector, read the strain
amplitude and the coherence between two interferometers from it, and draw a
short correlated strain series from the same configuration.

## Install

```bash
pip install gwmock-newtonian-noise
```

The package requires Python 3.13 or later.

## The script

The script is
[`docs/examples/quickstart.py`](https://github.com/Leuven-Gravity-Institute/gwmock-newtonian-noise/blob/main/docs/examples/quickstart.py).
Run it with `python docs/examples/quickstart.py`; it takes a few seconds.

<!-- fmt:off -->
<!-- prettier-ignore -->
```python
--8<-- "docs/examples/quickstart.py"
```

<!-- fmt:on -->

What it does:

1. **Configuration.** `TwelveTestMassConfig` takes a preset for the geometry and
   the medium. The seismic spectrum is always your input: here a flat one-axis
   PSD of `1e-12` m²/Hz, an illustrative value, not a site measurement. `p` is
   the P-wave fraction of the incoming field.
2. **Covariance.** `compute_twelve_tm_covariance` returns the strain
   cross-spectral matrix at the frequencies you ask for, shape
   `(frequencies, 3, 3)`, in 1/Hz. The square root of a diagonal entry is the
   strain amplitude spectral density of one interferometer; the normalised
   off-diagonal entry is the coherence of two interferometers. Both presets are
   **provisional**: using one emits a `UserWarning` and marks the result as
   provisional. Pass your own geometry and medium to avoid it.
3. **Strain series.** `TwelveTestMassJointSimulator` (the `newtonian_body12`
   backend) draws correlated strain series of the three interferometers that
   follow the same matrix. Its constructor evaluates the model at every
   frequency bin of a segment, so a low sampling rate keeps it fast. The same
   seed always gives the same samples.

## Output

<!-- output:quickstart:start -->

```text
warnings: 1 (UserWarning: the preset is provisional)
channel matrix: shape (4, 3, 3)
f [Hz]  strain ASD, IFO 1 [1/sqrt(Hz)]  coherence, IFOs 1-2
   1.0                      4.684e-18                 -0.397
   2.0                      1.182e-18                 -0.237
   5.0                      2.351e-19                 +0.029
  10.0                      6.585e-20                 +0.077
segment covariance: 65 frequencies, 8 Hz at the top
detectors: ET1, ET2, ET3
ET1: 128 samples, dtype float64
ET2: 128 samples, dtype float64
ET3: 128 samples, dtype float64
same seed, same samples: True
```

<!-- output:quickstart:end -->

## Next steps

- [Backends](backends.md): which simulator to use, its channels, and how to use
  the noise in gwmock.
- [Twelve-test-mass model](twelve_test_mass_model.md): the equations, presets
  and limits behind the numbers above.
- [API](api/index.md): every class and function.
