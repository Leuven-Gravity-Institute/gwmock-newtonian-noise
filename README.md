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

## Installation

```bash
pip install gwmock-newtonian-noise
```

The package requires Python 3.13 or later. For the gwmock noise backend, install
`gwmock-newtonian-noise[gwmock]`.

## Example

The twelve-test-mass model returns the Hermitian 3×3 strain cross-spectral
matrix of the three interferometers. Site values are caller inputs; the two
named presets are **provisional** and emit a warning. This prints the
correlation coefficient of interferometers 1 and 2:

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

## Documentation

- [Quick start](https://leuven-gravity-institute.github.io/gwmock-newtonian-noise/quickstart/):
  install, compute the covariance and draw a strain series.
- [Backends](https://leuven-gravity-institute.github.io/gwmock-newtonian-noise/backends/):
  `newtonian_rayleigh`, `newtonian_body12`, `newtonian_body12_et` (gwmock) and
  `newtonian_scaffold`, the field families and the compatibility adapter.
- [Twelve-test-mass model](https://leuven-gravity-institute.github.io/gwmock-newtonian-noise/twelve_test_mass_model/):
  equations, presets and limitations.
- [Migrating from 0.1](https://leuven-gravity-institute.github.io/gwmock-newtonian-noise/migration/):
  the cross-spectrum sign convention.
- [API reference](https://leuven-gravity-institute.github.io/gwmock-newtonian-noise/api/).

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
