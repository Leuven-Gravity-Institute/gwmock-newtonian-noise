---
title: Seismometers
description:
    Place witness sensors and arrays in the Rayleigh-wave field of the
    newtonian_rayleigh backend, and read how much of the strain they observe.
---

This tutorial shows how to place seismometers (witness sensors) next to the
detector, compute the joint covariance of the three strains and all sensors,
read how much of the strain the sensors observe, and draw seeded strain and
sensor series of the same seismic field.

> **Which model this is.** Witness sensors exist only in the
> `newtonian_rayleigh` backend. Its model is a Rayleigh-wave field in a
> homogeneous half-space, with one test mass per vertex of the triangle. It is a
> different and simpler model than the twelve-test-mass one: `newtonian_body12`
> and `newtonian_body12_et` have no witness channels, and results of the two
> models must not be mixed. The
> [field families](../backends.md#broader-newtonian-noise-families) extend the
> Rayleigh model to other waves and sources, for strains and witnesses.

## Prerequisites

- The package is installed (`pip install gwmock-newtonian-noise`, Python 3.13 or
  later).
- You know what a cross-spectral matrix and a coherence are; the
  [first tutorial](newtonian_noise.md) introduces both.

## The script

The script is
[`docs/examples/tutorial_seismometers.py`](https://github.com/Leuven-Gravity-Institute/gwmock-newtonian-noise/blob/main/docs/examples/tutorial_seismometers.py).
Run it with `python docs/examples/tutorial_seismometers.py`; it takes a few
seconds. Every value in it is illustrative, not a measured site or a real
instrument.

<!-- fmt:off -->
<!-- prettier-ignore -->
```python
--8<-- "docs/examples/tutorial_seismometers.py"
```

<!-- fmt:on -->

The numbered comments in the script match the steps below.

### 1. The field and the detector

`RayleighWaveFieldConfig` describes the seismic field: the half-space, the PSD
of the vertical surface displacement in m²/Hz, and the distribution of the
propagation directions. `DetectorResponseConfig` adds the detector, here a 10 km
triangle with its test masses 100 m below the surface. The sensors observe this
same field.

The field is a sum over `n_azimuth` directions. A wave with Rayleigh speed $c_R$
gains the phase $2 \pi f L / c_R$ across the arm length $L$, and the directions
must resolve it at the highest frequency. Take `n_azimuth` clearly larger than
this phase in radians (for example 1.3 times), then double it and check that the
result does not change (step 7 does this). The default of 64 is too small for
this example.

### 2. Sensors

A `WitnessSensor` has a name, a position `(x, y, z)` in metres (`z` is positive
downward), and:

- `orientation`: the sensing axis, vertical by default. Model a three-axis
  seismometer as three sensors at one position.
- `quantity`: `SensorQuantity.DISPLACEMENT` (default), `VELOCITY` or
  `ACCELERATION`.
- `response`: a function of frequency that returns the complex instrument
  response, which multiplies the measured quantity. `constant_response` makes a
  flat one. Set `output_unit` when the output is not in SI units.
- `self_noise_psd`: a function of frequency that returns the one-sided
  self-noise PSD, in output units squared per hertz. Without it the sensor is
  noiseless.

`sensor.transfer(f)` returns the full factor from ground displacement along the
axis to the output.

### 3. Nested arrays

`nested_disk_array(n_sensors, aperture=..., max_sensors=..., mode=...)` takes
the first `n_sensors` of `max_sensors` fixed sites in a disk. With
`NestedArrayMode.FIXED_APERTURE` the array radius is the same for every
`n_sensors`, so a scan over the number of sensors changes only the density. With
`GROWING_SPAN` the radius grows too. The script builds one array around each
vertex. For your own layout, pass any sensors to `WitnessArray(sensors=(...))`.

### 4. Noise models and the manifest

The self-noise PSD belongs to a sensor; its correlation between sensors belongs
to the array, as `noise`:

- `DiagonalNoise()`: independent self-noise (default).
- `CorrelatedNoise(correlation_length=...)`: correlated between nearby sensors,
  with a Gaussian dependence on their distance.

`effective_rank` counts the independent noise channels of a covariance and
`participation_ratio` is its continuous version: both are 8 for eight equal
independent sensors and 1 if all share one noise.

`array.manifest(reference_frequency=...)` records positions, axes, calibration
and the noise rank, and `manifest.to_dict()` makes it ready for JSON.
`array.with_missing(names)` returns the array with some channels switched off.

### 5. The joint covariance

`NewtonianJointSimulator` (the `newtonian_rayleigh` backend) evaluates the model
once, at every frequency of a segment of `segment_duration` seconds.
`covariance()` returns the one-sided matrix with its `frequencies` and
`channel_order`: first the three strains, then the sensors in array order. Entry
`(a, b)` is in the unit of `a` times the unit of `b` per hertz;
`channel_metadata` holds the units. Sensor noise enters only the sensor block.

The script joins its arrays by their sensors. The new `WitnessArray` does not
take over the `noise` and `missing` settings of the old ones: pass them again if
you changed them. Here all arrays use the defaults.

### 6. Strain–witness coherence

The coherence removes the units, so sensors of different types can be compared.
Here:

- The vertical sensor directly above the test mass sees nothing of the ET1
  strain. Waves arrive equally from all directions, and the vertical motion at a
  point is then uncorrelated with the horizontal force on a mass below it. The
  contributions of the two far masses cancel, because the two arms are symmetric
  about the sensor.
- The horizontal sensor at the same place, along the direction in which that
  mass changes the ET1 strain, is clearly coherent.
- A vertical sensor 300 m away is coherent too, by an amount that depends on the
  ratio of the distance to the wavelength.

### 7. How much of the strain the witnesses observe

For one strain $s$ and a set of witnesses $w$, the squared multiple coherence is

$$
\gamma^2 = \frac{C_{sw} \, C_{ww}^{-1} \, C_{ws}}{C_{ss}} .
$$

It is an **upper bound**: no linear combination of these witnesses removes a
larger fraction of the strain PSD. It assumes that the covariance is known
exactly and that the strain contains nothing but this Newtonian noise, so it is
not a prediction of what a real subtraction reaches. The package has no
subtraction tools; the script computes the bound with numpy from `covariance()`.

- Sensors around one vertex are not enough: the ET1 strain contains the noise of
  the masses at all three vertices.
- With arrays at all three vertices the bound rises with the number of sensors,
  and more sensors are needed at higher frequency, where the wavelength is
  shorter.

The last lines repeat one number with 64, 160 and 320 azimuths. With 64 the
bound is too high, because the sum does not resolve the phase between distant
vertices and gets their correlation wrong; 160 and 320 agree.

### 8. A seeded realization

`generate_joint(duration, sampling_frequency, detectors, witnesses)` returns one
series per channel, in `strain` and `witness`, from the same field. The same
seed gives the same samples.

The series is a sequence of **independent segments** of `segment_duration`
seconds, with a join at every segment boundary. Estimate spectra on windows that
coincide with the segments. The last lines show why: aligned windows recover the
model within the statistical scatter, while windows shifted by half a segment
contain a join, whose broadband power swamps the steep strain spectrum and hides
the coherence.

## Output

<!-- output:tutorial_seismometers:start -->

```text
== field
Rayleigh speed: 2116 m/s, wavelength at 2 Hz: 1058 m
phase across an arm at 4 Hz: 119 rad, azimuths: 160
== sensors
VERTICAL: displacement, axis (0.0, 0.0, 1.0), |transfer| at 2 Hz 1 (m) per m
HORIZONTAL: velocity, axis (-1.0, 0.0, 0.0), |transfer| at 2 Hz 12.6 (m/s) per m
COUNTS: acceleration, axis (0.0, 0.0, 1.0), |transfer| at 2 Hz 1.58e+08 (counts) per m
== nested array
N = 2: realized radius 387.3 m, first N sites of N = 8: True
N = 4: realized radius 387.3 m, first N sites of N = 8: True
N = 8: realized radius 387.3 m, first N sites of N = 8: True
== noise models (8 sensors, at 2 Hz)
independent: effective rank 8, participation ratio 8.00
correlated over 300 m: effective rank 8, participation ratio 2.94
fully correlated: effective rank 1, participation ratio 1.00
manifest: mode fixed_aperture, 8 of 8 sensors active
manifest: aperture 400 m, noise effective rank 8
one channel missing: 7 of 8 sensors active
== joint covariance
matrix: shape (17, 30, 30), frequencies 0 to 4 Hz
channel order: ET1, ET2, ET3, VERTICAL, HORIZONTAL, COUNTS, V1_0, ..., V3_7
units: ET1 strain, ET2 strain, ET3 strain, VERTICAL m, HORIZONTAL m/s, COUNTS counts
== |coherence| of ET1 with one sensor
f [Hz]  strain ASD [1/sqrt(Hz)]  VERTICAL  HORIZONTAL  COUNTS
   1.0                1.557e-20     0.000       0.658   0.385
   2.0                5.225e-22     0.000       0.607   0.525
   3.0                4.631e-23     0.000       0.496   0.252
== upper bound on the removable fraction of the ET1 strain PSD
witnesses              1.0 Hz   2.0 Hz   3.0 Hz
1 vertex, N = 8         0.479    0.412    0.293
3 vertices, N = 2       0.577    0.494    0.131
3 vertices, N = 4       0.955    0.883    0.524
3 vertices, N = 8       0.991    0.994    0.986
n_azimuth = 64: 1 vertex, N = 8 at 3.75 Hz: 0.450
n_azimuth = 160: 1 vertex, N = 8 at 3.75 Hz: 0.351
n_azimuth = 320: 1 vertex, N = 8 at 3.75 Hz: 0.351
== realization
strain channels: 3, witness channels: 27
samples per channel: 16384
same seed, same samples: True
another seed, other samples: True
at 2 Hz              PSD ET1 / model  |coherence| ET1-HORIZONTAL
model                              1                        0.61
aligned windows                 0.93                        0.59
shifted by half              7.6e+05                        0.04
```

<!-- output:tutorial_seismometers:end -->

## Next steps

- [Backends](../backends.md): what each backend models, and the field families
  that accept the same sensors.
- [API: witness sensors](../api/witness.md): every sensor option, noise model
  and array function.
- [API: joint simulator](../api/joint.md): the segmented process and the
  streaming interface.
