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
