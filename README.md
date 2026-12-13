# gwmock-newtonian-noise

[![Python CI](https://github.com/Leuven-Gravity-Institute/gwmock-newtonian-noise/actions/workflows/ci.yml/badge.svg)](https://github.com/Leuven-Gravity-Institute/gwmock-newtonian-noise/actions/workflows/ci.yml)
[![pre-commit.ci status](https://results.pre-commit.ci/badge/github/Leuven-Gravity-Institute/gwmock-newtonian-noise/main.svg)](https://results.pre-commit.ci/latest/github/Leuven-Gravity-Institute/gwmock-newtonian-noise/main)
[![Documentation Status](https://github.com/Leuven-Gravity-Institute/gwmock-newtonian-noise/actions/workflows/documentation.yml/badge.svg)](https://leuven-gravity-institute.github.io/gwmock-newtonian-noise)
[![codecov](https://codecov.io/gh/Leuven-Gravity-Institute/gwmock-newtonian-noise/graph/badge.svg)](https://codecov.io/gh/Leuven-Gravity-Institute/gwmock-newtonian-noise)
[![PyPI Version](https://img.shields.io/pypi/v/gwmock-newtonian-noise)](https://pypi.org/project/gwmock-newtonian-noise/)
[![Python Versions](https://img.shields.io/pypi/pyversions/gwmock-newtonian-noise)](https://pypi.org/project/gwmock-newtonian-noise/)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

`gwmock-newtonian-noise` simulates Newtonian noise in triangular
gravitational-wave detectors such as the Einstein Telescope (ET): a
Rayleigh-wave seismic field, the Newtonian-noise strain response of the three ET
triangle detectors, seismic witness sensors and arrays observing the same field,
and the joint strain+witness covariance and realizations built from them. It
also provides the twelve-test-mass model of the correlated Newtonian noise of
the three interferometers (see below).

Three backends implement the optional
[`JointStrainWitnessSimulator` protocol](https://github.com/Leuven-Gravity-Institute/gwmock-noise/blob/main/src/gwmock_noise/simulators/joint_protocol.py)
from the public
[`gwmock-noise`](https://github.com/Leuven-Gravity-Institute/gwmock-noise)
package, and all register themselves as `gwmock_noise.joint_backends` entry
points, so `gwmock-noise` discovers them without importing this package
directly:

- `newtonian_rayleigh` (`gwmock_newtonian_noise.joint.NewtonianJointSimulator`)
  — the physical backend: three ET strains plus N witnesses, with a Hermitian
  positive-semidefinite one-sided joint covariance and seeded realizations of a
  declared segmented process (see the module docstring for the process and the
  cross-spectrum sign convention).
- `newtonian_body12`
  (`gwmock_newtonian_noise.twelve.backend.TwelveTestMassJointSimulator`) —
  strain only: seeded realizations of the three ET strains with the
  twelve-test-mass covariance of a `TwelveTestMassConfig` (no witness channels),
  as independent segments (default) or, with `synthesis="seamless"`, as one
  stationary series without segment joins (blocks of at least 64 s, a
  `low_frequency_cutoff` below which the spectrum is zero).
- `newtonian_scaffold`
  (`gwmock_newtonian_noise.simulator.NewtonianScaffoldSimulator`) — a
  physics-free placeholder (temporally white, fixed equicorrelation) kept for
  protocol and adapter conformance tests.

A compatibility adapter (`StrainOnlyAdapter`) lets existing `gwmock-noise`
consumers receive strain-only output from either backend.

## Use in gwmock

The `newtonian_body12_et` noise backend (entry point of the group
`gwmock.noise`,
`gwmock_newtonian_noise.gwmock_wrapper.NewtonianNoiseWithInstrument`) sums the
instrument noise of each interferometer, read from a PSD file per
interferometer, and the correlated twelve-test-mass Newtonian noise on one
sample grid, with one seed. Install `gwmock-newtonian-noise[gwmock]` and see
[`docs/examples/gwmock_newtonian_noise.yaml`](docs/examples/gwmock_newtonian_noise.yaml)
for a configuration. The instrument curves must not contain the modelled
Newtonian noise. With `mode="lfhf"` the backend also adds an independent
high-frequency stream and an optional cavern-acoustic term and combines them
with inverse-noise weights; the analytic weights and channel matrix are in
`gwmock_newtonian_noise.combination` and need no simulator.

## Installation

```bash
pip install gwmock-newtonian-noise
```

The package requires Python 3.13 or later.

## Broader Newtonian-noise families

`gwmock_newtonian_noise.families` extends the physics beyond the minimal
Rayleigh field, for out-of-family tests. Every family is a set of independent
latent modes with a displacement and a Newtonian-acceleration response, so one
generic consumer builds the strain, witness and joint covariances and
realizations for all of them, and independent families combine by mixing:

- `RayleighFamily` — the existing Rayleigh field through the family contract (it
  reproduces the existing joint covariance), plus `phase_velocity_spread`, a
  lateral-inhomogeneity proxy;
- `BodyWaveFamily` — P, SV and SH plane body waves with separate, required PSDs
  and a three-dimensional directional density, either in the infinite-medium
  limit or in a half-space with free-surface reflections;
  `equipartitioned_body_waves` is the diffuse (scattering-limit) field;
- `LoveWaveFamily` — fundamental Love waves of a layer over a half-space; they
  source no field-intrinsic gravity in this geometry but are seen by horizontal
  witnesses and reach the strain through the cavity term;
- `PointSourceFamily` — localized isotropic P-wave sources with their near
  field;
- `CavityModel` — the cavity-wall term of a test mass in an underground hall.

Sensors and test masses are placed in three dimensions (`z` is depth). No family
fixes a site: each lists its site parameters in `UNANCHORED_PARAMETERS`, none of
which has a default, and every value used in the tests is illustrative. Layered
Rayleigh modes, topography, attenuation, cavity scattering and free-surface
effects on point sources are not modelled.

## 12-test-mass correlated Newtonian noise

`gwmock_newtonian_noise.twelve` computes the correlated Newtonian noise of the
three interferometers of a triangular detector from the twelve cavity mirrors
(test masses): a homogeneous half-space body-wave field with free-surface
reflections, gravity of the bulk, the surface and the cavern, and the
four-mirror strain of each interferometer. It returns the Hermitian $3\times 3$
strain cross-spectral matrix, built from one independent $4\times 4$ block per
corner of the triangle: correlations between corners about 10 km apart are not
modelled. Site values are caller inputs; the two named presets are
**provisional** and emit a warning. The model, its equations and its limits are
described on the
[model page](https://leuven-gravity-institute.github.io/gwmock-newtonian-noise/twelve_test_mass_model/).

<!-- twelve-tm-example:start -->

```python
import warnings

import numpy as np

from gwmock_newtonian_noise.twelve import TwelveTestMassConfig, compute_twelve_tm_covariance

# The preset is provisional (it warns); the seismic spectrum is always your input.
config = TwelveTestMassConfig.model_validate({"preset": "et_lf_triangle", "field": {"spectrum": 1e-12, "p": 1.0 / 3.0}})
frequencies = np.array([1.0, 3.0, 5.0, 10.0])
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    result = compute_twelve_tm_covariance(config, frequencies)

matrix = result.channel_matrix  # (F, 3, 3), strain CSD in 1/Hz
alpha = matrix[:, 0, 1] / np.sqrt(matrix[:, 0, 0].real * matrix[:, 1, 1].real)
for frequency, value in zip(frequencies, alpha.real, strict=True):
    print(f"alpha({frequency:g} Hz) = {value:+.3f}")
```

<!-- twelve-tm-example:end -->

The strain-only backend `newtonian_body12` draws correlated realizations from
the same configuration, and `newtonian_body12_et` adds instrument noise for
gwmock (see above).

### Migrating from 0.1

Complex cross-spectra and covariances are now $S_{ab} \propto E[X_a X_b^{\ast}]$
(Harms' convention, `X = numpy.fft.rfft(x)`): a pure delay $x_b(t) = x_a(t -
\tau)$ gives $S_{ab} = S_{aa}\, e^{+2\pi i f\tau}$. Complex values computed or
stored with 0.1 must be conjugated (`np.conj`). Note that
`scipy.signal.csd(x, y)` estimates $E[X^{\ast} Y] = S_{xy}^{\ast}$ in this
convention, so compare `S_xy` with `csd(y, x)`. Real PSDs and real (untimed,
isotropic) matrices are unchanged. The convention is stated once in the
docstring of `gwmock_newtonian_noise.covariance` and checked by
`tests/core/test_csd_convention.py`.

### Limitations

Not modelled: layering, topography, attenuation, scattering by the cavern (the
cavern is a small sphere, valid for $kR \ll 1$; no non-spherical halls or
tunnels), rotations and tilt coupling, and correlations between corners (no 10
km correlations). The Rayleigh component is optional and independent of the body
waves. The presets are provisional and no site is built in.

## Development

```bash
uv sync
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

Pre-commit hooks are configured in `.pre-commit-config.yaml`
(`uv run prek install` to enable them locally). Documentation is built with
[Zensical](https://zensical.org) from `docs/`
(`uv run --group docs zensical build`).
