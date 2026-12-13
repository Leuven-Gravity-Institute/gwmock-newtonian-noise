---
title: API Reference
description: Public API of gwmock-newtonian-noise.
icon: material/api
---

`gwmock-newtonian-noise` implements the optional
[`JointStrainWitnessSimulator`](https://github.com/Leuven-Gravity-Institute/gwmock-noise/blob/main/src/gwmock_noise/simulators/joint_protocol.py)
protocol from the public `gwmock-noise` package.

Three backends implement it: the physical `newtonian_rayleigh` backend
([Joint simulator](joint)), the strain-only `newtonian_body12` backend of the
twelve-test-mass model ([Twelve test masses](twelve); the model is described on
the [Twelve-test-mass model](../twelve_test_mass_model.md) page) and the
physics-free `newtonian_scaffold` placeholder ([Simulator](simulator)), kept for
conformance tests.

## Main Sections

- **[Configuration](config)** – validated configuration schema.
- **[RNG policy](rng)** – deterministic RNG policy.
- **[Provenance](provenance)** – machine-readable realization provenance.
- **[Covariance](covariance)** – analytic covariance API.
- **[Seismic field](seismic)** – half-space medium, Rayleigh-wave field, depth
  profiles and spectra.
- **[Detector](detector)** – triangle geometry, test-mass layouts and the strain
  response.
- **[Witness sensors](witness)** – seismic sensors, arrays and their response.
- **[Field families](families)** – Rayleigh, body-wave, Love-wave and
  point-source families, the cavern term and mixtures.
- **[Joint simulator](joint)** – the physical joint strain+witness backend.
- **[gwmock noise backend](gwmock)** – instrument noise plus the correlated
  twelve-test-mass Newtonian noise, for gwmock configuration files.
- **[LF/HF combination](combination)** – inverse-noise weights, the analytic
  combined channel matrix and the zero-phase filter that applies them.
- **[Simulator](simulator)** – the physics-free scaffold backend.
- **[Compatibility adapter](adapter)** – strain-only view for legacy
  `gwmock-noise` consumers.
- **[Utility](utils)** – logging utilities.
