---
title: LF/HF combination
description:
    Inverse-noise combination of a low-frequency and a high-frequency detector
    stream, with an uncorrelated cavern-acoustic term.
---

The functions here work on arrays only (no simulator, no `gwmock`), so the same
weights and the same analytic channel matrix can be used for a signal-to-noise
calculation and for the generated samples. The `mode="lfhf"` option of the
[gwmock noise backend](gwmock) generates the samples.

<!-- prettier-ignore-start -->

::: gwmock_newtonian_noise.combination
    options:
        show_root_heading: false
        heading_level: 2
        inherited_members: true
        show_if_no_docstring: false
        docstring_style: google
        show_source: true

<!-- prettier-ignore-end -->
