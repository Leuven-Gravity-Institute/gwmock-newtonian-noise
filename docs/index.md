---
title: Home
description:
    gwmock-newtonian-noise simulates Newtonian noise in triangular
    gravitational-wave detectors.
---

`gwmock-newtonian-noise` simulates Newtonian noise in triangular
gravitational-wave detectors such as the Einstein Telescope (ET): a
Rayleigh-wave seismic field, the Newtonian-noise strain response of the three ET
triangle detectors, seismic witness sensors and arrays observing the same field,
and the joint strain+witness covariance and realizations built from them. It
also provides the twelve-test-mass model of the correlated Newtonian noise of
the three interferometers. Its backends plug into
[`gwmock-noise`](https://github.com/Leuven-Gravity-Institute/gwmock-noise) and
gwmock. No site is built in: site values are your inputs.

## Which backend to use

| You want                                                                 | Use                   |
| ------------------------------------------------------------------------ | --------------------- |
| strain and seismic witness channels of one field, with their correlation | `newtonian_rayleigh`  |
| the correlated Newtonian noise of the three interferometers              | `newtonian_body12`    |
| that noise plus instrument noise, inside a gwmock simulation             | `newtonian_body12_et` |
| a physics-free stand-in for protocol tests                               | `newtonian_scaffold`  |

[Backends](backends.md) describes each of them, its channels and the field
families behind it.

## Where to start

- [Quick start](quickstart.md): install, compute the covariance of the three
  interferometers and draw a strain series, in a few minutes.
- [Tutorials](tutorials/newtonian_noise.md): step-by-step pages; the first one
  configures the twelve-test-mass model, reads its outputs and draws a seeded
  strain series without gwmock.
- Guides: the [backends](backends.md) and how to use them in gwmock, and
  [choosing parameters](guides/choosing_parameters.md), what to put in each
  field.
- [Theory](twelve_test_mass_model.md): the twelve-test-mass model, its equations
  and its limits; [migrating from 0.1](migration.md) explains the cross-spectrum
  sign convention.
- [API](api/index.md): every public class and function.
- [Contributing](contributing.md) and [Security](security.md).
