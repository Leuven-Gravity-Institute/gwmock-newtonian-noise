---
title: Backends
description:
    The simulators of gwmock-newtonian-noise, what each models, its channels and
    when to use it.
---

The package provides four backends. All values used in the examples and tests
are illustrative: no backend fixes a site.

| Backend               | Models                                        | Channels                   |
| --------------------- | --------------------------------------------- | -------------------------- |
| `newtonian_rayleigh`  | Rayleigh-wave field, strains, witness sensors | 3 strains + N witnesses    |
| `newtonian_body12`    | twelve-test-mass model (body waves, cavern)   | 3 strains                  |
| `newtonian_body12_et` | `newtonian_body12` plus instrument noise      | 3 strains, in gwmock       |
| `newtonian_scaffold`  | no physics (white, fixed equicorrelation)     | strains + witnesses, white |

Use `newtonian_rayleigh` for joint strain and witness data, `newtonian_body12`
for the correlated Newtonian noise of the three interferometers,
`newtonian_body12_et` for that noise with instrument noise in a gwmock
simulation, and `newtonian_scaffold` only for protocol and adapter conformance
tests.

## The `gwmock-noise` joint backends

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

API: [Joint simulator](api/joint.md), [Twelve test masses](api/twelve.md),
[Simulator](api/simulator.md), [Compatibility adapter](api/adapter.md).

## Use in gwmock

The `newtonian_body12_et` noise backend (entry point of the group
`gwmock.noise`,
`gwmock_newtonian_noise.gwmock_wrapper.NewtonianNoiseWithInstrument`) sums the
instrument noise of each interferometer, read from a PSD file per
interferometer, and the correlated twelve-test-mass Newtonian noise on one
sample grid, with one seed. Install `gwmock-newtonian-noise[gwmock]` and see
[`docs/examples/gwmock_newtonian_noise.yaml`](https://github.com/Leuven-Gravity-Institute/gwmock-newtonian-noise/blob/main/docs/examples/gwmock_newtonian_noise.yaml)
for a configuration. The instrument curves must not contain the modelled
Newtonian noise. With `mode="lfhf"` the backend also adds an independent
high-frequency stream and an optional cavern-acoustic term and combines them
with inverse-noise weights; the analytic weights and channel matrix are in
`gwmock_newtonian_noise.combination` and need no simulator.

API: [gwmock noise backend](api/gwmock.md),
[LF/HF combination](api/combination.md).

## 12-test-mass correlated Newtonian noise

`gwmock_newtonian_noise.twelve` computes the correlated Newtonian noise of the
three interferometers of a triangular detector from the twelve cavity mirrors
(test masses): a homogeneous half-space body-wave field with free-surface
reflections, gravity of the bulk, the surface and the cavern, and the
four-mirror strain of each interferometer. It returns the Hermitian 3×3 strain
cross-spectral matrix, built from one independent 4×4 block per corner of the
triangle: correlations between corners about 10 km apart are not modelled. Site
values are caller inputs; the two named presets are **provisional** and emit a
warning. The model, its equations and its limits are described on the
[model page](twelve_test_mass_model.md).

The strain-only backend `newtonian_body12` draws correlated realizations from
the same configuration, and `newtonian_body12_et` adds instrument noise for
gwmock (see above). The [quick start](quickstart.md) computes the matrix and
draws a short series.

### Limitations

Not modelled: layering, topography, attenuation, scattering by the cavern (the
cavern is a small sphere, valid for kR ≪ 1; no non-spherical halls or tunnels),
rotations and tilt coupling, and correlations between corners (no 10 km
correlations). The Rayleigh component is optional and independent of the body
waves. The presets are provisional and no site is built in.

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

API: [Field families](api/families.md).
