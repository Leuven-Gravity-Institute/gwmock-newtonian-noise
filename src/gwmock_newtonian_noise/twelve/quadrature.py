r"""Fast 1-D incidence-angle quadrature of the per-corner 12-test-mass unit blocks.

The direction-grid engine of :mod:`gwmock_newtonian_noise.twelve.covariance` sums the unit-power
blocks over a 2-D grid of incident directions. When every test mass sits at the same depth ``z``
the azimuth integral can be done in closed form, which leaves a smooth 1-D integral over the
incidence angle. This module implements that integral; the physics is not re-derived but
re-evaluated from the same ingredients (free-surface reflection of
:func:`~gwmock_newtonian_noise.families.body.free_surface_components`, the half-space bulk plus
areal gravity of :func:`~gwmock_newtonian_noise.families.gravity.half_space_acceleration`, the
cavity term of :class:`~gwmock_newtonian_noise.families.response.CavityModel`), written in a
vectorised form over the angle nodes. The tests check each of them against the reference function.

Derivation
----------
Notation: ``gamma`` is the angle between the propagation direction of the incident wave and the
upward vertical, ``n = (sin gamma cos phi, sin gamma sin phi, -cos gamma)`` (``z`` points down),
``k_hat = (cos phi, sin phi, 0)``, ``t_hat = (-sin phi, cos phi, 0)``, ``k_h`` the horizontal
wavenumber and ``z`` the common depth of all masses. The unit-power block of wave type ``T`` is
(CSD convention ``C_ab = P conj(R_a) R_b`` of :mod:`gwmock_newtonian_noise.covariance`)

    U_mn = sum_modes w conj(v_m) v_n,   v_j = -eta_j . a(r_j) / omega^2,

with ``eta_j`` the beam vector of mass ``j``, ``a`` the total Newtonian acceleration of the mode
(gravity plus cavity wall) and, for the isotropic density, the weights ``w`` uniform in
``cos(gamma)`` and in ``phi`` (they sum to one per type).

1. *Rotation.* The reflection coefficients depend on ``gamma`` and on the two speeds only, and the
   polarisations ``P: K/|K|``, ``SV: t_hat x K/|K|``, ``SH: t_hat`` rotate rigidly with ``phi``.
   Hence, for every wave type, the mode's displacement ``u`` and acceleration ``a`` at a mass at
   horizontal position ``rho_j`` are those of the reference mode ``phi = 0``, rotated:

       a(r_j) = exp(i k_h k_hat . rho_j) [A_x k_hat + A_y t_hat + A_z z_hat],

   where ``A = (A_x, A_y, A_z)`` is the reference-mode vector at depth ``z``: the sum over the
   four plane-wave components (incident, reflected P, SV, SH) of the closed forms of
   :func:`~gwmock_newtonian_noise.families.gravity.half_space_acceleration`

       a_x = 2 pi G i (sum_c smooth_c - areal),   a_z = 2 pi G (sum_c signed_c + areal),

   plus the cavity wall ``-(4 pi / 3) G rho_0 u`` with the reference displacement
   ``u = sum_c c_c e_c exp(i q_c z)``. ``A`` depends on ``gamma``, ``frequency``, ``z`` and the
   type, but not on ``phi`` and not on the mass. (SH sources no gravity of its own; it reaches the
   strain only through the cavity term.)

2. *Azimuth.* The along-beam projection is
   ``eta_j . a = exp(i k_h k_hat . rho_j) sum_a A_a s_ja(phi)`` with the real trigonometric
   polynomials ``s_j = (eta_j . k_hat, eta_j . t_hat, eta_jz)`` of degree one. For a pair
   ``(m, n)`` the phases combine into ``exp(i k_h k_hat . (rho_n - rho_m))
   = exp(i x cos(phi - psi))`` with ``x = k_h rho_mn`` and ``psi = psi_mn`` the direction of
   ``rho_n - rho_m``. Write ``s_ma s_nb = sum_{p=-2..2} c_p e^{i p phi}`` (degree two; the
   coefficients ``c_p`` are exact Fourier coefficients of eight samples). The Jacobi-Anger
   expansion gives

       (1 / 2 pi) int exp(i x cos(phi - psi)) e^{i p phi} dphi = i^p e^{i p psi} J_p(x),

   so the azimuth average of the pair is the finite combination of ``J_0``, ``J_1``, ``J_2`` of
   ``k_h rho_mn`` (``J_{-p} = (-1)^p J_p``)

       sum_{a,b} conj(A_a) A_b sum_p c^{ab}_p i^p e^{i p psi_mn} J_p(k_h rho_mn).

   With horizontal beams the ``J_1`` terms cancel in the along-beam combination ``(a, b) in
   {k_hat, t_hat}``; they are kept because they are needed as soon as a beam has a vertical
   component. **No term had to be integrated numerically in azimuth**: the areal (free-surface)
   term and the cavity term are part of ``A`` and rotate like everything else.

3. *Incidence angle.* What is left is

       U^T_mn = (1 / omega^4) int_0^{pi/2} sin(gamma) dgamma  sum_ab conj(A_a) A_b (combination above),

   integrated with Gauss-Legendre nodes (:func:`~gwmock_newtonian_noise.detector.newtonian.gauss_legendre`).
   For P and SH incidence the integrand is analytic on ``[0, pi/2]``. For SV incidence the reflected
   P wave turns evanescent beyond the critical angle ``sin(gamma_c) = c_S / c_P`` (complex vertical
   wavenumber, the post-critical range is included): ``q_P = k_S sqrt(sin^2 gamma - sin^2 gamma_c)``
   has a square-root branch point there, which a Gauss rule resolves only algebraically. The
   integral is therefore split at ``gamma_c`` and each piece uses ``gamma = gamma_c +- t^2`` (the
   Jacobian ``2 t`` cancels the branch point), which restores geometric convergence.

Convergence control and caching
-------------------------------
With ``k = 2 pi f / c_S`` (the shortest wavelength), ``d`` the largest within-corner distance and
``z`` the depth, the integrand oscillates like ``J_p(k d sin gamma)`` and ``exp(2 i k z cos gamma)``,
i.e. with ``K = max(k d, 2 k z)`` total phase. A Gauss rule with ``n`` nodes resolves it once
``n >~ K / 2``, so the first node count is taken from that estimate and moved up a fixed ladder
(8, 12, 16, 24, 32, ...). At each step the next rung is also evaluated; the result is accepted when
the two agree to ``tolerance`` (elementwise, normalised by the diagonal: ``max_mn |U_mn - U'_mn| /
sqrt(U_mm U_nn)``, per type) and the *finer* of the two is returned. The accepted node count (per
frequency, per sub-interval) is reported in the result metadata. Everything that depends on the
angle only (nodes, reflection coefficients, polarisations, vertical wavenumbers in units of
``omega / c_S``) is cached per ``(wave type, c_P / c_S, nodes)``, so a new frequency grid, level or
``p`` reuses it; a new ``p`` or level never reaches this module (see ``recombine``).

Only the equal-depth, isotropic-density case is covered; the engine raises otherwise and the
direction grid remains available.

UNANCHORED: the medium, cavity and layout are caller inputs; values in tests are illustrative only.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import ceil

import numpy as np
from numpy.typing import NDArray
from scipy.special import jv

from gwmock_newtonian_noise.detector.newtonian import GRAVITATIONAL_CONSTANT, gauss_legendre
from gwmock_newtonian_noise.detector.twelve import TwelveMassLayout
from gwmock_newtonian_noise.families.body import BODY_WAVE_TYPES
from gwmock_newtonian_noise.families.response import CavityModel
from gwmock_newtonian_noise.seismic.medium import ElasticHalfSpace

#: Default relative tolerance of the automatic node-count control.
DEFAULT_TOLERANCE = 1e-6

#: Default upper bound of the nodes per sub-interval before the control gives up.
DEFAULT_MAX_NODES = 2048

#: Node counts the automatic control moves along (about a factor 1.5 apart); a small set keeps the
#: angle-only cache effective across frequencies.
_NODE_LADDER: tuple[int, ...] = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072)

#: Azimuth samples used for the exact Fourier coefficients of the degree-two products.
_N_PHI = 8

#: Harmonics ``p = -2 .. 2`` of the (degree-two) azimuth products.
_HARMONICS = np.arange(-2, 3)

#: Largest depth spread of the masses, relative to ``max(1, z)``, still counted as one depth.
_DEPTH_TOLERANCE = 1e-9

#: Pair distances closer than ``10**-_DISTANCE_DECIMALS`` metres are one distance (rotation round-off).
_DISTANCE_DECIMALS = 9

#: Masses per corner.
_MASSES = 4


@dataclass(frozen=True)
class _AngleData:
    """Angle-only data of one wave type on one node set, in units of ``omega / c_S``.

    Attributes:
        weights: ``(N,)`` quadrature weights of ``int sin(gamma) dgamma`` (they sum to one).
        kappa_h: ``(N,)`` horizontal wavenumber ``k_h c_S / omega``.
        kappa_z: ``(4, N)`` complex vertical wavenumbers of (incident, P, SV, SH).
        amplitude: ``(4, N)`` complex amplitudes of the same components (incident = 1).
        polarization: ``(4, N, 3)`` complex polarisations of the same components (``phi = 0``).
    """

    weights: NDArray[np.float64]
    kappa_h: NDArray[np.float64]
    kappa_z: NDArray[np.complex128]
    amplitude: NDArray[np.complex128]
    polarization: NDArray[np.complex128]


def _interval_nodes(lower: float, upper: float, n_nodes: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return Gauss-Legendre nodes and weights on ``[lower, upper]``."""
    nodes, weights = gauss_legendre(n_nodes)
    half = 0.5 * (upper - lower)
    return half * (nodes + 1.0) + lower, half * weights


def _gamma_nodes(wave_type: str, ratio: float, n_nodes: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return incidence angles and weights of ``int_0^{pi/2} sin(gamma) dgamma`` for one wave type.

    SV is split at the critical angle ``arcsin(c_S / c_P)`` with ``gamma = gamma_c +- t^2``
    (``n_nodes`` per piece); P and SH use one interval.
    """
    if wave_type != "SV":
        gamma, weights = _interval_nodes(0.0, 0.5 * np.pi, n_nodes)
        return gamma, weights * np.sin(gamma)
    critical = float(np.arcsin(1.0 / ratio))
    pieces = []
    for sign, span in ((-1.0, critical), (1.0, 0.5 * np.pi - critical)):
        root = float(np.sqrt(span))
        t, w_t = _interval_nodes(0.0, root, n_nodes)
        gamma = critical + sign * t**2
        pieces.append((gamma, w_t * 2.0 * t * np.sin(gamma)))
    return np.concatenate([p[0] for p in pieces]), np.concatenate([p[1] for p in pieces])


def _traction(wavevector: NDArray[np.complex128], polarization: NDArray[np.complex128], lam: float) -> NDArray:
    """Return ``sigma_i3 / mu`` (``i`` = x, y, z) per unit amplitude, ``mu = 1`` and ``lambda = lam``."""
    traction = 1j * (wavevector * polarization[..., 2:3] + wavevector[..., 2:3] * polarization)
    traction[..., 2] += 1j * lam * np.sum(wavevector * polarization, axis=-1)
    return traction


@lru_cache(maxsize=128)
def _angle_data(wave_type: str, ratio: float, n_nodes: int) -> _AngleData:
    """Return the cached angle-only data of ``wave_type`` for ``c_P / c_S = ratio`` and ``n_nodes`` nodes."""
    gamma, weights = _gamma_nodes(wave_type, ratio, n_nodes)
    kappa_p = 1.0 / ratio
    kappa_inc = kappa_p if wave_type == "P" else 1.0
    kappa_h = kappa_inc * np.sin(gamma)
    n = gamma.size
    zero = np.zeros(n)
    transverse = np.broadcast_to(np.array([0.0, 1.0, 0.0], dtype=np.complex128), (n, 3))

    def vertical(kappa: float) -> NDArray[np.complex128]:
        return np.sqrt((kappa**2 - kappa_h**2).astype(complex))  # decaying branch for evanescent waves.

    def vector(kz: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return np.stack([kappa_h.astype(complex), zero.astype(complex), kz], axis=-1)

    def polarization(kind: str, k_vec: NDArray[np.complex128], kappa: float) -> NDArray[np.complex128]:
        if kind == "P":
            return k_vec / kappa
        if kind == "SH":
            return np.array(transverse)
        return np.cross(transverse, k_vec) / kappa

    incident_k = vector((-kappa_inc * np.cos(gamma)).astype(complex))
    reflected_p_k, reflected_s_k = vector(vertical(kappa_p)), vector(vertical(1.0))
    wavevectors = (incident_k, reflected_p_k, reflected_s_k, reflected_s_k)
    kinds = (wave_type, "P", "SV", "SH")
    kappas = (kappa_inc, kappa_p, 1.0, 1.0)
    pols = np.stack([polarization(kind, k, kap) for kind, k, kap in zip(kinds, wavevectors, kappas, strict=True)])

    lam = ratio**2 - 2.0
    tractions = np.stack([_traction(k, e, lam) for k, e in zip(wavevectors, pols, strict=True)])  # (4, N, 3)
    system = np.moveaxis(tractions[1:], 0, -1)  # (N, 3, 3), columns = reflected components.
    reflected = np.linalg.solve(system, -tractions[0][..., None])[..., 0]  # (N, 3)
    amplitude = np.concatenate([np.ones((1, n), dtype=complex), reflected.T], axis=0)
    kappa_z = np.stack([k[:, 2] for k in wavevectors])
    arrays = (weights, kappa_h, kappa_z, amplitude, pols)
    for array in arrays:
        array.setflags(write=False)
    return _AngleData(*arrays)


def _ladder_at_least(n: int) -> int:
    """Return the smallest ladder rung that is at least ``n`` (the last rung if ``n`` exceeds them all)."""
    return next((rung for rung in _NODE_LADDER if rung >= n), _NODE_LADDER[-1])


def _next_rung(n: int, limit: int) -> int | None:
    """Return the next ladder rung above ``n`` that does not exceed ``limit``, or ``None``."""
    return next((rung for rung in _NODE_LADDER if n < rung <= limit), None)


@dataclass(frozen=True)
class _PairGeometry:
    """Frequency- and angle-independent azimuth coefficients of the within-corner pairs.

    Attributes:
        coefficients: ``(C, 5, 4, 4, 3, 3)`` complex ``c_p i^p e^{i p psi_mn}``, harmonics ``p = -2..2``.
        distances: ``(U,)`` the distinct horizontal distances ``rho_mn`` in metres (a corner has at
            most seven, and the corners are rotated copies of each other), so each Bessel function is
            evaluated once per distinct distance.
        distance_index: ``(C, 4, 4)`` index into ``distances`` of every pair.
        extent: Largest within-corner distance ``d`` in metres.
    """

    coefficients: NDArray[np.complex128]
    distances: NDArray[np.float64]
    distance_index: NDArray[np.int64]
    extent: float


def _pair_geometry(
    positions: NDArray[np.float64], beams: NDArray[np.float64], corners: tuple[tuple[int, ...], ...]
) -> _PairGeometry:
    """Return the azimuth coefficients of every within-corner mass pair."""
    phi = 2.0 * np.pi * np.arange(_N_PHI) / _N_PHI
    cos, sin = np.cos(phi), np.sin(phi)
    phase = np.exp(-1j * np.outer(_HARMONICS, phi)) / _N_PHI  # (5, 8): c_p = sum_i f(phi_i) e^{-i p phi_i} / 8
    coefficients, distance, extent = [], [], 0.0
    for indices in corners:
        idx = list(indices)
        eta, pos = beams[idx], positions[idx]
        s = np.stack(
            [
                np.outer(cos, eta[:, 0]) + np.outer(sin, eta[:, 1]),  # eta . k_hat
                -np.outer(sin, eta[:, 0]) + np.outer(cos, eta[:, 1]),  # eta . t_hat
                np.broadcast_to(eta[:, 2], (_N_PHI, _MASSES)),
            ],
            axis=-1,
        )  # (8, 4, 3)
        product = np.einsum("fja,fkb->fjkab", s, s)
        c_p = np.einsum("pf,fjkab->pjkab", phase, product)  # (5, 4, 4, 3, 3)
        separation = pos[None, :, :2] - pos[:, None, :2]  # (4, 4, 2): rho_n - rho_m, indices (m, n).
        psi = np.arctan2(separation[..., 1], separation[..., 0])
        factor = (1j**_HARMONICS)[:, None, None] * np.exp(1j * _HARMONICS[:, None, None] * psi[None])
        coefficients.append(c_p * factor[..., None, None])
        distance.append(np.hypot(separation[..., 0], separation[..., 1]))
        extent = max(extent, float(np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1).max()))
    all_distances = np.stack(distance)
    _, first, inverse = np.unique(np.round(all_distances, _DISTANCE_DECIMALS), return_index=True, return_inverse=True)
    return _PairGeometry(
        np.stack(coefficients), all_distances.reshape(-1)[first], inverse.reshape(all_distances.shape), extent
    )


@dataclass(frozen=True)
class _Site:
    """What the integrand needs besides the angle data: the common depth, the medium and the cavern."""

    depth: float
    medium: ElasticHalfSpace
    cavity: CavityModel | None


def _reference_vector(data: _AngleData, frequency: float, site: _Site) -> NDArray[np.complex128]:
    """Return ``(3, N)`` reference-mode acceleration ``(A_x, A_y, A_z)`` (gravity plus cavity wall) at the site depth."""
    depth, medium, cavity = site.depth, site.medium, site.cavity
    scale = 2.0 * np.pi * frequency / medium.s_wave_speed  # omega / c_S
    k = scale * data.kappa_h
    q = scale * data.kappa_z
    oscillation = np.exp(1j * q * depth)
    decay = np.exp(-k * depth)
    pol = data.polarization
    divergence = scale * (data.kappa_h * pol[..., 0] + data.kappa_z * pol[..., 2])  # K . e
    source = -1j * medium.density * divergence * data.amplitude
    upper = (oscillation - decay) / (k + 1j * q)
    lower = oscillation / (k - 1j * q)
    smooth = np.sum(source * (upper + lower), axis=0)
    signed = np.sum(source * (lower - upper), axis=0)
    areal = medium.density * np.sum(data.amplitude * pol[..., 2], axis=0) * decay
    prefactor = 2.0 * np.pi * GRAVITATIONAL_CONSTANT
    vector = np.stack([1j * prefactor * (smooth - areal), np.zeros_like(smooth), prefactor * (signed + areal)])
    if cavity is not None:
        displacement = np.einsum("cn,cni->ni", data.amplitude * oscillation, pol)  # (N, 3)
        wall = cavity.acceleration(displacement[:, None, :], np.array([medium.density]), np.array([[0.0, 0.0, depth]]))
        vector = vector + wall[:, 0, :].T
    return vector


def _unit_block(data: _AngleData, geometry: _PairGeometry, frequency: float, site: _Site) -> NDArray[np.complex128]:
    """Return the ``(C, 4, 4)`` unit-power block of one wave type at one frequency for one node set."""
    medium = site.medium
    vector = _reference_vector(data, frequency, site)
    weighted = np.einsum("an,bn,n->abn", vector.conj(), vector, data.weights)  # (3, 3, N)
    coefficients = geometry.coefficients
    n_corner = coefficients.shape[0]
    folded = (coefficients.reshape(n_corner * 5 * _MASSES * _MASSES, 9) @ weighted.reshape(9, -1)).reshape(
        n_corner, 5, _MASSES, _MASSES, -1
    )  # (C, p, m, n, N)
    argument = 2.0 * np.pi * frequency / medium.s_wave_speed * data.kappa_h  # k_h per node
    x = geometry.distances[:, None] * argument  # (U, N)
    j0, j1, j2 = (jv(order, x) for order in (0, 1, 2))
    by_distance = np.stack([j2, -j1, j0, j1, j2])  # (p, U, N), p = -2..2; J_{-p} = (-1)^p J_p
    bessel = np.moveaxis(by_distance[:, geometry.distance_index], 0, 1)  # (C, p, m, n, N)
    omega = 2.0 * np.pi * frequency
    return np.sum(folded * bessel, axis=(1, 4)) / omega**4


def _relative_change(new: NDArray[np.complex128], old: NDArray[np.complex128]) -> float:
    """Return ``max |new - old| / sqrt(new_mm new_nn)`` over corners and index pairs (0 if both vanish)."""
    diagonal = np.sqrt(np.abs(np.real(np.einsum("cjj->cj", new))))
    scale = diagonal[:, :, None] * diagonal[:, None, :]
    difference = np.abs(new - old)
    positive = scale > 0.0
    if np.any(difference[~positive] > 0.0):
        return float("inf")
    return float(np.max(difference[positive] / scale[positive], initial=0.0))


def _horizontal_psd(wave_type: str, medium: ElasticHalfSpace, frequency: float, depth: float, n_nodes: int) -> float:
    """Return the unit-power horizontal one-axis PSD at ``depth`` of one wave type on one node set."""
    data = _angle_data(wave_type, medium.p_wave_speed / medium.s_wave_speed, n_nodes)
    scale = 2.0 * np.pi * frequency / medium.s_wave_speed
    displacement = np.einsum(
        "cn,cni->ni", data.amplitude * np.exp(1j * scale * data.kappa_z * depth), data.polarization
    )
    horizontal = 0.5 * (np.abs(displacement[:, 0]) ** 2 + np.abs(displacement[:, 1]) ** 2)
    return float(np.sum(data.weights * horizontal))


def horizontal_psd_per_type(
    frequency: float, medium: ElasticHalfSpace, depth: float, tolerance: float = DEFAULT_TOLERANCE
) -> NDArray[np.float64]:
    """Return the unit-power horizontal one-axis PSD ``(P, SV, SH)`` of the total free field at ``depth``.

    ``h_tau = <(|u_x|^2 + |u_y|^2) / 2>`` over the upgoing incident directions of wave type ``tau`` with unit
    incident amplitude PSD, ``u`` the sum of the incident wave and its three free-surface reflections. It is
    azimuth independent, so the angle quadrature of this module (with the same automatic node count) is exact.

    Args:
        frequency: Frequency in hertz.
        medium: The homogeneous half space.
        depth: Depth in metres (``>= 0``).
        tolerance: Relative tolerance of the node-count control.

    Returns:
        The ``(3,)`` array of ``h_P, h_SV, h_SH``.
    """
    phase = 2.0 * np.pi * frequency / medium.s_wave_speed * 2.0 * depth
    result = np.empty(len(BODY_WAVE_TYPES))
    for index, wave_type in enumerate(BODY_WAVE_TYPES):
        nodes = _ladder_at_least(ceil(0.5 * phase) + 8)
        value = _horizontal_psd(wave_type, medium, frequency, depth, nodes)
        while (finer := _next_rung(nodes, DEFAULT_MAX_NODES)) is not None:
            refined = _horizontal_psd(wave_type, medium, frequency, depth, finer)
            converged = abs(refined - value) <= tolerance * abs(refined)
            nodes, value = finer, refined
            if converged:
                break
        else:
            raise RuntimeError(f"the {wave_type} horizontal PSD did not converge within {DEFAULT_MAX_NODES} nodes.")
        result[index] = value
    return result


def _initial_nodes(frequency: float, extent: float, site: _Site) -> int:
    """Return the first ladder rung for ``K = max(k d, 2 k z)`` with ``k = 2 pi f / c_S``."""
    phase = 2.0 * np.pi * frequency / site.medium.s_wave_speed * max(extent, 2.0 * site.depth)
    return _ladder_at_least(ceil(0.5 * phase) + 8)


def _too_many_nodes(key: str, tolerance: float, frequency: float, max_nodes: int, nodes: int) -> RuntimeError:
    """Return the error for a node count that would exceed ``max_nodes`` (``nodes`` is the last/needed rung)."""
    return RuntimeError(
        f"the {key} quadrature needs more than max_nodes={max_nodes} nodes to reach tolerance "
        f"{tolerance:g} at {frequency} Hz (reached {nodes}); raise max_nodes or use engine='grid'."
    )


def quadrature_unit_blocks(  # noqa: PLR0913 -- one argument per physically distinct input.
    frequencies: NDArray[np.float64],
    layout: TwelveMassLayout,
    medium: ElasticHalfSpace,
    cavity: CavityModel | None,
    *,
    tolerance: float | None = None,
    n_theta: int | None = None,
    max_nodes: int = DEFAULT_MAX_NODES,
) -> tuple[dict[str, NDArray[np.complex128]], dict[str, NDArray[np.int64]]]:
    """Return the per-corner unit-power body-wave blocks by 1-D incidence-angle quadrature.

    Args:
        frequencies: Strictly positive 1-D frequency grid in hertz.
        layout: The 12-mass layout; all masses must be at one depth.
        medium: Homogeneous half space.
        cavity: Cavern around every mass, or ``None``.
        tolerance: Relative tolerance of the automatic node-count control (default ``1e-6``); ignored
            when ``n_theta`` is given.
        n_theta: Fixed node count per sub-interval (no convergence control), or ``None`` for automatic.
        max_nodes: Largest node count the automatic control may reach.

    Returns:
        ``(blocks, nodes)``: ``blocks[T]`` is ``(C, F, 4, 4)`` for ``T`` in ``P, SV, SH``; ``nodes[T]``
        is the ``(F,)`` node count per sub-interval of the returned (finest evaluated) result.

    Raises:
        ValueError: If the masses are not all at one depth, or the tolerance or ``n_theta`` is invalid.
        RuntimeError: If the automatic control does not converge within ``max_nodes``.
    """
    positions = layout.positions
    depth = float(positions[0, 2])
    if np.ptp(positions[:, 2]) > _DEPTH_TOLERANCE * max(1.0, abs(depth)):
        raise ValueError("engine='quadrature' needs all test masses at one depth; use engine='grid'.")
    tol = DEFAULT_TOLERANCE if tolerance is None else float(tolerance)
    if not (np.isfinite(tol) and tol > 0.0):
        raise ValueError(f"tolerance must be positive and finite, got {tolerance}.")
    if n_theta is not None and n_theta < 1:
        raise ValueError(f"n_theta must be a positive integer, got {n_theta}.")
    corners = layout.corner_blocks()
    ratio = float(medium.p_wave_speed / medium.s_wave_speed)
    geometry = _pair_geometry(positions, layout.beam_vectors, corners)
    site = _Site(depth, medium, cavity)
    shape = (len(corners), frequencies.size, _MASSES, _MASSES)
    blocks = {key: np.zeros(shape, dtype=complex) for key in BODY_WAVE_TYPES}
    used = {key: np.zeros(frequencies.size, dtype=np.int64) for key in BODY_WAVE_TYPES}
    for index, raw in enumerate(frequencies):
        frequency = float(raw)
        for key in BODY_WAVE_TYPES:

            def evaluate(n_nodes: int, key: str = key, frequency: float = frequency) -> NDArray[np.complex128]:
                return _unit_block(_angle_data(key, ratio, n_nodes), geometry, frequency, site)

            if n_theta is not None:
                blocks[key][:, index], used[key][index] = evaluate(n_theta), n_theta
                continue
            n = _initial_nodes(frequency, geometry.extent, site)
            if n > max_nodes:  # reject before evaluating an oversized rule.
                raise _too_many_nodes(key, tol, frequency, max_nodes, n)
            current = evaluate(n)
            while True:
                finer = _next_rung(n, max_nodes)
                if finer is None:
                    raise _too_many_nodes(key, tol, frequency, max_nodes, n)
                refined = evaluate(finer)
                if _relative_change(refined, current) <= tol:
                    blocks[key][:, index], used[key][index] = refined, finer
                    break
                n, current = finer, refined
    return blocks, used


__all__ = ["DEFAULT_MAX_NODES", "DEFAULT_TOLERANCE", "quadrature_unit_blocks"]
