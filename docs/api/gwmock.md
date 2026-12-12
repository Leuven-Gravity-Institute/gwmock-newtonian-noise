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
