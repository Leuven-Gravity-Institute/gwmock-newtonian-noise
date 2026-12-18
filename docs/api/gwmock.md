---
title: gwmock noise backend
description:
    Instrument noise plus the correlated twelve-test-mass Newtonian noise as a
    gwmock noise backend.
---

The `newtonian_body12_et` backend (entry point of the group `gwmock.noise`) adds
the correlated Newtonian noise of the twelve test masses to the instrument noise
of each interferometer, on one sample grid and with one seed. It needs `gwmock`
only to be run from a gwmock configuration file:
`pip install "gwmock-newtonian-noise[gwmock]"`. A complete configuration is in
[`docs/examples/gwmock_newtonian_noise.yaml`](https://github.com/Leuven-Gravity-Institute/gwmock-newtonian-noise/blob/main/docs/examples/gwmock_newtonian_noise.yaml).

The instrument curves must not contain the modelled Newtonian noise. Both
components are zero below `low_frequency_cutoff` and rise over the following
hertz, and the instrument noise also falls to zero over the last hertz below the
Nyquist frequency: compare spectra in the band between those edges.

With `mode="lfhf"` the sum above is the low-frequency (LF) stream, which is
combined with an independent high-frequency (HF) stream, read from
`hf_psd_files`, and an optional uncorrelated cavern-acoustic term
(`cavern_psd_files`, amplitude `a_ac`) by inverse-noise weights computed once
per run from that run's spectra; see [LF/HF combination](combination) for the
formulas. `weights()` and `combined_covariance()` return the weights and the
analytic channel matrix of the run. The curves are interpolated log-log, must be
positive and must cover `low_frequency_cutoff` up to the Nyquist frequency. The
mitigation factor `kappa` (one number or one per corner) is applied once, as the
level factor `1 / kappa**2` of the seismic field; it cannot be combined with a
`level_factor` in the configuration. The first half block of output (32 s by
default) is a start-up transient of the weighting filter: leave it out of
spectral estimates.

## High sampling rates

Building the backend evaluates the Newtonian-noise model at every frequency bin
of one block (64 s by default) between `low_frequency_cutoff` and the Nyquist
frequency. The cost per bin grows with frequency (about 2 ms at a few hertz, 13
ms at 200 Hz, 50 ms at 1 kHz on one core), and the quadrature engine stops
converging at some kilohertz (near 1.9 kHz for the example site). At 4096 Hz
that is 131 072 bins and about two hours before the failure. Two options make
high rates affordable:

- `nn_high_frequency_cutoff` (hertz): the Newtonian noise is zero at and above
  this frequency, and its amplitude falls as `sin²` over the hertz below it (the
  mirror image of the low-frequency ramp), so the model is evaluated only below
  it. The instrument noise keeps the full band. Choose a frequency where the
  Newtonian noise is far below the instrument noise. Above the cutoff the
  channel PSD is the instrument PSD and the cross-spectra are zero; the LF/HF
  weights and `combined_covariance()` use the faded matrix.
- `n_grid_points`: evaluate the model at that many log-spaced frequencies
  between the two cutoffs and interpolate onto the block grid (the PSD in
  log-log, the complex coherence in `log f`). Without it every bin is evaluated
  exactly; more than 10 000 exact evaluations warn.

Cost and accuracy for the example site, 200 Hz cutoff, 64 s block, one core
(largest relative PSD error and largest coherence error from 2 to 199 Hz,
against the exact grid):

| `n_grid_points` | Time | PSD error | Coherence error |
| --------------- | ---- | --------- | --------------- |
| none (12 735)   | 90 s | 0         | 0               |
| 512             | 2 s  | 2e-3      | 2e-3            |
| 1024            | 5 s  | 1e-4      | 7e-5            |
| 2048            | 7 s  | 2e-6      | 3e-6            |

The recommended high-rate setting is `nn_high_frequency_cutoff: 200` and
`n_grid_points: 1024`; check a coarse grid against the exact one for your own
site, whose structure in frequency may be finer. With it, 4096 s at 8192 Hz take
under two minutes on one core. Without a cutoff, a frequency the model cannot be
evaluated at is computed first, so the run stops at once with a `ValueError`
naming the frequency and the option to set.

<!-- prettier-ignore-start -->

::: gwmock_newtonian_noise.gwmock_wrapper
    options:
        show_root_heading: false
        heading_level: 2
        inherited_members: true
        show_if_no_docstring: false
        docstring_style: google
        show_source: true

<!-- prettier-ignore-end -->
