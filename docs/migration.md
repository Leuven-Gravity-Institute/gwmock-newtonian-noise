---
title: Migrating from 0.1
description:
    The cross-spectrum sign convention and what changed for values computed with
    0.1.
---

Complex cross-spectra and covariances are now `S_ab ∝ E[X_a conj(X_b)]` (Harms'
convention, `X = numpy.fft.rfft(x)`): a pure delay `x_b(t) = x_a(t − τ)` gives
`S_ab = S_aa exp(+2πi f τ)`. Complex values computed or stored with 0.1 must be
conjugated (`np.conj`). Note that `scipy.signal.csd(x, y)` estimates
`E[conj(X) Y] = conj(S_xy)` in this convention, so compare `S_xy` with
`csd(y, x)`. Real PSDs and real (untimed, isotropic) matrices are unchanged. The
convention is stated once in the docstring of
`gwmock_newtonian_noise.covariance` and checked by
`tests/core/test_csd_convention.py`.
