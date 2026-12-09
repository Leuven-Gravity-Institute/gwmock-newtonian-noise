r"""Full-space closed-form 12-test-mass covariance: an independent benchmark of the engine.

In an infinite homogeneous isotropic medium the isotropic average over incident directions can be
done analytically. The result is a pair kernel built from the spherical Bessel functions ``j0`` and
``j2`` (Badaracco, F., 2024; the same family as the two-point kernel ``1 - j0 + 2 j2`` of Harms, J.,
2019, Living Reviews in Relativity 22, 6). It involves no direction grid, no incidence-angle quadrature and no
free surface, so it checks the engine of :mod:`gwmock_newtonian_noise.twelve.covariance` on an
independent footing (deep limit, published matrices) and it is a self-contained fallback engine that
returns the same result class.

Derivation
----------
Notation: ``n`` the unit propagation direction, ``k_P = omega / c_P`` and ``k_S = omega / c_S`` the
wavenumbers, ``r = r_n - r_m`` the separation of two masses, ``x = k r`` and ``eta_m`` the beam unit
vector of mass ``m``. Every plane wave of unit displacement amplitude produces, at mass ``m``, the
along-beam displacement of a free mass ``v_m = -eta_m . a / omega^2`` with ``a`` the total Newtonian
acceleration.

*Gravity couplings.* In the full space a P wave ``u = n exp(i K . r)`` sources the acceleration
``a = 4 pi G rho u`` and a shear wave sources none (see
:mod:`gwmock_newtonian_noise.families.gravity`). A small spherical cavern around the mass adds the
wall term ``-(4 pi / 3) G rho u`` of the free-field displacement. The total couplings per unit
displacement are therefore

    P:  (4 pi - 4 pi / 3) G rho = + (8 pi / 3) G rho         (the "+2" of the published full-space matrices),
    S:  (0 - 4 pi / 3) G rho    = - (4 pi / 3) G rho         (the "-1"),

or ``4 pi G rho`` and ``0`` without a cavern. Both are used squared in the covariance.

*Direction averages.* The unit-power block of a wave type is the average over the whole sphere of
``conj(v_m) v_n``. Two identities do all the work (``j_l`` the spherical Bessel function):

    <n_i n_j exp(i k n . r)>  = (j0 + j2) / 3 delta_ij - j2 r_hat_i r_hat_j  =: K_ij(x),
    <exp(i k n . r)>          = j0(x),

the first following from ``<exp(i k n . r)> = j0(k r)`` by two derivatives with respect to ``r``.
The pair of a P wave (polarisation ``n``) is ``c_P^2 eta_m . K(k_P r) . eta_n``; the two shear
polarisations ``e`` sum to ``delta_ij - n_i n_j``, so the pair of both is
``c_S^2 [ (eta_m . eta_n) j0(k_S r) - eta_m . K(k_S r) . eta_n ]``. The kernels are real and even in
``r``, hence the blocks are real symmetric (a Hermitian, positive semi-definite matrix, as the
isotropic engine result). With ``c_P`` and ``c_S`` the couplings above divided by ``omega^2``:

    U^P_mn = c_P^2 eta_m . K(k_P r_mn) . eta_n,
    U^S_mn = c_S^2 [ (eta_m . eta_n) j0(k_S r_mn) - eta_m . K(k_S r_mn) . eta_n ].

*Single mass.* At ``r = 0``: ``K = delta / 3`` and ``U^P = c_P^2 / 3``, ``U^S = 2 c_S^2 / 3``. With
the incoming-field map of the engine (``A_P = 3 p S``, ``A_SV = A_SH = 1.5 (1 - p) S``) and the
cavern couplings (``c_P = 2 c_S``) the single-mass PSD is ``S c_S^2 (3 p + 1)``: the factor
``3 p + 1``, equal to 2 at ``p = 1/3``.

*Result type.* A full space has one shear term, not separate SV and SH ones (their split refers to
the vertical axis of a half space). The shear block is shared equally,
``type_blocks = {"P": U^P, "SV": U^S / 2, "SH": U^S / 2}``, so that
:meth:`~gwmock_newtonian_noise.twelve.covariance.TwelveCornerCovariance.recombine` works unchanged
and the recombination ``3 p U^P + 1.5 (1 - p) (U^SV + U^SH)`` is exact. Individually the two halves
are not the SV and SH blocks of the engine; only their sum is the same.

The free surface does not exist here: the depth of the layout does not enter, and neither does the
cavern radius (the wall term is radius independent at leading order).

UNANCHORED: the medium, layout, level ``S(f)`` and ``p`` are caller inputs without defaults; values in
tests are illustrative only.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.special import spherical_jn

from gwmock_newtonian_noise.detector.geometry import N_DETECTORS
from gwmock_newtonian_noise.detector.newtonian import GRAVITATIONAL_CONSTANT
from gwmock_newtonian_noise.detector.twelve import N_MASSES_PER_DETECTOR, TwelveMassLayout
from gwmock_newtonian_noise.families.response import CavityModel
from gwmock_newtonian_noise.seismic.medium import ElasticHalfSpace
from gwmock_newtonian_noise.twelve.covariance import TwelveCornerCovariance

#: A spectrum: a callable of the frequency array, a scalar, an ``(F,)`` or a ``(3, F)`` array.
SpectrumInput = Callable[[NDArray[np.float64]], NDArray[np.float64]] | NDArray[np.floating] | float

#: Pair distances closer than this (metres) are the same mass: the ``r_hat r_hat`` term is dropped.
_COINCIDENT = 1e-9


def _direction_kernel(x: NDArray[np.float64], r_hat: NDArray[np.float64]) -> NDArray[np.float64]:
    r"""Return ``K_ij = <n_i n_j exp(i k n . r)>`` for distances ``x = k r`` and unit vectors ``r_hat``.

    Args:
        x: ``(M, M)`` dimensionless distances ``k r_mn``.
        r_hat: ``(M, M, 3)`` unit separation vectors (arbitrary where ``x = 0``).

    Returns:
        ``(M, M, 3, 3)`` real kernel ``(j0 + j2) / 3 delta_ij - j2 r_hat_i r_hat_j``.
    """
    j0 = spherical_jn(0, x)
    j2 = spherical_jn(2, x)
    identity = np.eye(3)[None, None]
    return (j0 + j2)[..., None, None] / 3.0 * identity - j2[..., None, None] * r_hat[..., :, None] * r_hat[..., None, :]


def _corner_unit_blocks(
    frequencies: NDArray[np.float64],
    points: NDArray[np.float64],
    beams: NDArray[np.float64],
    medium: ElasticHalfSpace,
    couplings: tuple[float, float],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the unit P and (both-polarisation) S blocks ``(F, 4, 4)`` of one corner.

    ``couplings`` are the total gravity couplings ``(c_P, c_S)`` per unit displacement, in m/s^2 per metre.
    """
    coupling_p, coupling_s = couplings
    separation = points[None, :, :] - points[:, None, :]
    distance = np.linalg.norm(separation, axis=-1)
    safe = np.where(distance > _COINCIDENT, distance, 1.0)
    r_hat = np.where((distance > _COINCIDENT)[..., None], separation / safe[..., None], 0.0)
    beam_dot = beams @ beams.T
    omega = 2.0 * np.pi * frequencies
    unit_p = np.empty((frequencies.size, *distance.shape))
    unit_s = np.empty_like(unit_p)
    for index, w in enumerate(omega):
        x_p = w / medium.p_wave_speed * distance
        x_s = w / medium.s_wave_speed * distance
        kernel_p = _direction_kernel(x_p, r_hat)
        kernel_s = _direction_kernel(x_s, r_hat)
        projected_p = np.einsum("mi,mnij,nj->mn", beams, kernel_p, beams)
        projected_s = np.einsum("mi,mnij,nj->mn", beams, kernel_s, beams)
        unit_p[index] = (coupling_p / w**2) ** 2 * projected_p
        unit_s[index] = (coupling_s / w**2) ** 2 * (beam_dot * spherical_jn(0, x_s) - projected_s)
    return unit_p, unit_s


def closed_form_covariance(  # noqa: PLR0913 -- one argument per physically distinct input.
    frequencies: NDArray[np.floating] | list[float],
    layout: TwelveMassLayout,
    medium: ElasticHalfSpace,
    level: SpectrumInput,
    p: SpectrumInput,
    *,
    cavity: CavityModel | None = None,
) -> TwelveCornerCovariance:
    """Return the per-corner 12-TM covariance of an isotropic full-space body-wave field, in closed form.

    Same inputs and result type as
    :func:`~gwmock_newtonian_noise.twelve.covariance.twelve_corner_covariance` for a field without a
    free surface (the directions cover the whole sphere): the independent benchmark of the engine
    and a fallback engine. The kernels are given in the module docstring.

    Args:
        frequencies: Strictly positive, finite 1-D frequency grid in hertz.
        layout: The 12-mass layout (positions, beam vectors, corners, strain coupling). Its depth does
            not enter: a full space has no surface.
        medium: Homogeneous isotropic medium (UNANCHORED); only the speeds and the density enter.
        level: One-axis PSD ``S(f)`` of the incoming field, m^2/Hz: a callable of the frequency array,
            a scalar, an ``(F,)`` or a ``(3, F)`` array (per corner).
        p: P fraction of the incoming field in ``[0, 1]`` (same forms as ``level``).
        cavity: The spherical cavern around every test mass, or ``None`` for none. Only its presence
            matters (couplings ``+8 pi / 3`` and ``-4 pi / 3`` times ``G rho`` instead of ``4 pi`` and
            ``0``); the radius is recorded in the metadata.

    Returns:
        The :class:`~gwmock_newtonian_noise.twelve.covariance.TwelveCornerCovariance` with
        ``type_blocks = {"P": U^P, "SV": U^S / 2, "SH": U^S / 2}`` and
        ``metadata["engine"] == "closed_form"``; real symmetric blocks.

    Raises:
        ValueError: If the frequencies, ``level`` or ``p`` are invalid.
    """
    started = time.perf_counter()
    freqs = np.array(frequencies, dtype=float)
    if freqs.ndim != 1 or freqs.size == 0 or not np.all(np.isfinite(freqs)) or np.any(freqs <= 0.0):
        raise ValueError("frequencies must be a non-empty 1-D array of finite, strictly positive values.")
    gravity = GRAVITATIONAL_CONSTANT * medium.density
    if cavity is None:
        coupling_p, coupling_s = 4.0 * np.pi * gravity, 0.0
    else:
        coupling_p, coupling_s = 8.0 * np.pi / 3.0 * gravity, -4.0 * np.pi / 3.0 * gravity

    corners = layout.corner_blocks()
    positions, beams = layout.positions, layout.beam_vectors
    unit_p = np.empty((N_DETECTORS, freqs.size, N_MASSES_PER_DETECTOR, N_MASSES_PER_DETECTOR))
    unit_s = np.empty_like(unit_p)
    for corner, indices in enumerate(corners):  # explicit loop: corners may get their own field parameters.
        idx = list(indices)
        unit_p[corner], unit_s[corner] = _corner_unit_blocks(
            freqs, positions[idx], beams[idx], medium, (coupling_p, coupling_s)
        )
    unit_blocks = {"P": unit_p.astype(complex), "SV": 0.5 * unit_s.astype(complex), "SH": 0.5 * unit_s.astype(complex)}

    # The result class validates and combines level and p: start from an empty covariance, then recombine.
    shape = (N_DETECTORS, freqs.size)
    empty = TwelveCornerCovariance(
        frequencies=freqs,
        corner_indices=corners,
        corner_blocks=np.zeros((*shape, N_MASSES_PER_DETECTOR, N_MASSES_PER_DETECTOR), dtype=complex),
        coupling=layout.strain_coefficients(),
        type_blocks=unit_blocks,
        level=np.zeros(shape),
        p=np.zeros(shape),
        rayleigh_level=np.zeros(shape),
    )
    full = empty.recombine(p=p, level=level)
    metadata = {
        "engine": "closed_form",
        "free_surface": False,
        "n_frequencies": int(freqs.size),
        "runtime_seconds": time.perf_counter() - started,
        "medium": {"c_p": medium.p_wave_speed, "c_s": medium.s_wave_speed, "density": medium.density},
        "cavity_radius": None if cavity is None else cavity.radius,
        "rayleigh": False,
        "n_masses_per_corner": N_MASSES_PER_DETECTOR,
    }
    return TwelveCornerCovariance(
        frequencies=full.frequencies,
        corner_indices=full.corner_indices,
        corner_blocks=full.corner_blocks,
        coupling=full.coupling,
        type_blocks=full.type_blocks,
        level=full.level,
        p=full.p,
        rayleigh_level=full.rayleigh_level,
        metadata=metadata,
    )


__all__ = ["closed_form_covariance"]
