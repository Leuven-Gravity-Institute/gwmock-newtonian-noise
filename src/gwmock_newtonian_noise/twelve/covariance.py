"""Per-corner 12-test-mass Newtonian-noise covariance (1-D incidence-angle quadrature or direction grid).

Reference implementation of the 12-TM model: for each of the three corners of the
ET-Δ triangle the 4x4 cross-spectral matrix of the along-beam displacement of the
four test masses sitting there, from an isotropic half-space P/SV/SH body-wave
field (free surface, optional cavern) and an optional independent Rayleigh field.
Corners are independent, so the 12x12 test-mass matrix is block diagonal and no
pair of masses ~10 km apart is ever formed.

Two engines evaluate the same unit-power blocks. ``engine="quadrature"`` (default) integrates the
azimuth analytically and the incidence angle by Gauss-Legendre quadrature with automatic
convergence control (:mod:`gwmock_newtonian_noise.twelve.quadrature`; equal-depth masses and an
isotropic direction density). ``engine="grid"`` is the original reference: a 2-D midpoint grid of
incident directions, kept as a cross-check and for anisotropic directional densities. Its results are
unchanged. The rest of this docstring describes the grid path, whose per-mode responses define the
convention both engines share.

No physics lives here. Every response comes from the existing field families:
:class:`~gwmock_newtonian_noise.families.body.BodyWaveFamily` with
``free_surface=True`` (incident waves, free-surface reflections and the bulk plus
areal gravity of the half space; ``free_surface=False`` selects the infinite medium on the
direction grid, the counterpart of :mod:`gwmock_newtonian_noise.twelve.closed_form`), :class:`~gwmock_newtonian_noise.families.response.CavityModel`
(the cavern term) and, optionally,
:class:`~gwmock_newtonian_noise.families.rayleigh.RayleighFamily`. This module only

1. evaluates the Newtonian acceleration ``a_m(r_j)`` of every mode ``m`` at the
   test masses,
2. converts it to the along-beam displacement of a free mass,
   ``v_{m,j} = -eta_j . a_m(r_j) / omega^2``, and
3. forms the Gram matrices of the CSD convention of
   :mod:`gwmock_newtonian_noise.covariance`, ``C_ab = P conj(R_a) R_b``.

Definitions: with the mode powers
``P_m = A_tau(m) * w_m`` (``w_m`` the direction weights, summing to one per type),

    U_{nu;jj'}(f) = sum_m P_m conj(v_{m,j}) v_{m,j'}                  (TM block)
    C_{kl}(f)     = sum_{jj'} c_{kj} U_{jj'} c_{lj'}                  (channel)

and, because the wave types are independent, ``U_nu = sum_tau A_tau U~_nu^tau``
with the *unit-power blocks* ``U~^tau`` (no dependence on the level, ``p`` or the
spectrum). With the incoming-field map ``A_P = 3 p S``, ``A_SV = A_SH = 1.5 (1-p) S``
the corner block is the linear recombination

    U_nu = S_nu [ 3 p_nu U~^P + 1.5 (1 - p_nu) (U~^SV + U~^SH) ] + S_R,nu U~^R,

so a scan in ``p`` or a change of spectrum costs no new response evaluation
(:meth:`TwelveCornerCovariance.recombine`).

UNANCHORED: the medium, the layout, the level ``S(f)``, ``p`` and the Rayleigh
field are caller inputs without defaults; values in tests are illustrative only.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from gwmock_newtonian_noise.detector.twelve import N_MASSES_PER_DETECTOR, N_TEST_MASSES, TwelveMassLayout
from gwmock_newtonian_noise.families.base import SphereDensity, uniform_sphere_density
from gwmock_newtonian_noise.families.body import BODY_WAVE_TYPES, BodyWaveFamily
from gwmock_newtonian_noise.families.rayleigh import RayleighFamily
from gwmock_newtonian_noise.families.response import CavityModel
from gwmock_newtonian_noise.seismic.medium import ElasticHalfSpace
from gwmock_newtonian_noise.twelve.quadrature import DEFAULT_TOLERANCE, quadrature_unit_blocks

#: Engines of :func:`twelve_corner_covariance`.
ENGINES: tuple[str, ...] = ("quadrature", "grid")

#: Direction grid of ``engine="grid"`` when ``n_polar`` / ``n_azimuth`` are not given.
DEFAULT_N_POLAR = 8
DEFAULT_N_AZIMUTH = 12

#: Number of corners (vertices) of the triangle.
N_CORNERS = 3

#: Key of the optional Rayleigh unit block in :attr:`TwelveCornerCovariance.type_blocks`.
RAYLEIGH_KEY = "R"

#: Names of the wave-type unit blocks, in storage order.
BODY_KEYS: tuple[str, ...] = BODY_WAVE_TYPES

SpectrumInput = Callable[[NDArray[np.float64]], NDArray[np.float64]] | NDArray[np.floating] | float


def _spectrum(value: SpectrumInput, frequencies: NDArray[np.float64], label: str, *, upper: float | None = None):
    """Return ``value`` as a finite, non-negative ``(3, F)`` array (one row per corner).

    A callable is evaluated on ``frequencies``; a scalar, an ``(F,)`` or a ``(3, F)`` array is
    broadcast to every corner (rows) as needed.
    """
    raw = value(frequencies) if callable(value) else value
    try:
        array = np.broadcast_to(np.asarray(raw, dtype=float), (N_CORNERS, frequencies.size)).copy()
    except ValueError as error:
        raise ValueError(
            f"{label} must be a scalar, shape ({frequencies.size},) or ({N_CORNERS}, {frequencies.size})."
        ) from error
    if not np.all(np.isfinite(array)) or np.any(array < 0.0) or (upper is not None and np.any(array > upper)):
        bound = "" if upper is None else f" and at most {upper}"
        raise ValueError(f"{label} must be finite, non-negative{bound}.")
    return array


def _gram(weights: NDArray[np.float64], responses: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """Return ``sum_m w_m conj(v_mi) v_mj`` for ``responses`` of shape ``(modes, 4)``."""
    return np.einsum("m,mi,mj->ij", weights, responses.conj(), responses)


@dataclass(frozen=True, eq=False)
class TwelveCornerCovariance:
    """Block-diagonal 12-TM covariance of the along-beam displacement, with its recombination data.

    Attributes:
        frequencies: ``(F,)`` frequencies in hertz.
        corner_indices: Per corner, the four 12-mass indices of its block (rows/columns of
            :attr:`corner_blocks` follow this order, i.e. ``layout.corner_blocks()``).
        corner_blocks: ``(3, F, 4, 4)`` TM blocks ``U_nu`` in m^2/Hz (Hermitian, PSD).
        coupling: ``(3, 12)`` real strain coupling ``c_kj`` in 1/m (``h = c u``).
        type_blocks: Unit-power blocks per wave type, each ``(3, F, 4, 4)`` (dimensionless):
            ``"P"``, ``"SV"``, ``"SH"`` and, if a Rayleigh field was given, ``"R"`` (unit *surface*
            vertical-displacement PSD).
        level: ``(3, F)`` body-wave one-axis level ``F_nu S_nu`` of the incoming field, m^2/Hz.
        p: ``(3, F)`` P fraction of the incoming field.
        rayleigh_level: ``(3, F)`` surface PSD ``S_R`` of the Rayleigh field in m^2/Hz (zeros if none).
        metadata: Engine, node count / grid size, tolerance, run time, medium and switches used.

    All arrays are read-only and ``type_blocks`` / ``metadata`` are immutable views, because
    :meth:`recombine` shares the unit blocks between results.
    """

    frequencies: NDArray[np.float64]
    corner_indices: tuple[tuple[int, ...], ...]
    corner_blocks: NDArray[np.complex128]
    coupling: NDArray[np.float64]
    type_blocks: dict[str, NDArray[np.complex128]]
    level: NDArray[np.float64]
    p: NDArray[np.float64]
    rayleigh_level: NDArray[np.float64]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Make the stored data read-only: arrays non-writable, mappings immutable views."""
        for name in ("frequencies", "corner_blocks", "coupling", "level", "p", "rayleigh_level"):
            getattr(self, name).setflags(write=False)
        for block in self.type_blocks.values():
            block.setflags(write=False)
        for name in ("type_blocks", "metadata"):
            if not isinstance(getattr(self, name), MappingProxyType):
                object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    @property
    def tm_matrix(self) -> NDArray[np.complex128]:
        """Return the ``(F, 12, 12)`` block-diagonal test-mass CSD; inter-corner entries are exactly zero."""
        matrix = np.zeros((self.frequencies.size, N_TEST_MASSES, N_TEST_MASSES), dtype=complex)
        for corner, indices in enumerate(self.corner_indices):
            rows, cols = np.ix_(indices, indices)
            matrix[:, rows, cols] = self.corner_blocks[corner]
        return matrix

    @property
    def channel_matrix(self) -> NDArray[np.complex128]:
        """Return the ``(F, 3, 3)`` strain CSD ``C = c U c^T`` in 1/Hz."""
        return np.einsum("kj,fjm,lm->fkl", self.coupling, self.tm_matrix, self.coupling)

    def pair_contributions(self, k: int, l: int) -> NDArray[np.complex128]:  # noqa: E741 -- interferometer indices k, l.
        """Return the ``(F, 12, 12)`` contribution ``c_kj U_jj' c_lj'`` of every TM pair to ``C_kl``.

        The entries sum over the last two axes to ``channel_matrix[:, k, l]``.
        """
        for name, index in (("k", k), ("l", l)):
            if not 0 <= index < self.coupling.shape[0]:
                raise ValueError(f"{name} must be in [0, {self.coupling.shape[0]}), got {index}.")
        return self.coupling[k][None, :, None] * self.tm_matrix * self.coupling[l][None, None, :]

    def recombine(
        self,
        *,
        p: SpectrumInput | None = None,
        level: SpectrumInput | None = None,
        rayleigh_level: SpectrumInput | None = None,
    ) -> TwelveCornerCovariance:
        """Return the covariance for a new ``p``, level or Rayleigh level, without new response evaluations.

        Args:
            p: New P fraction (scalar, ``(F,)`` array or ``(3, F)`` array), or ``None`` to keep.
            level: New body-wave level ``F_nu S_nu`` in m^2/Hz (same shapes), or ``None`` to keep.
            rayleigh_level: New Rayleigh surface PSD in m^2/Hz (same shapes), or ``None`` to keep;
                it must be zero unless a Rayleigh unit block exists.

        Returns:
            A new :class:`TwelveCornerCovariance` sharing the unit blocks.
        """
        new_p = self.p if p is None else _spectrum(p, self.frequencies, "p", upper=1.0)
        new_level = self.level if level is None else _spectrum(level, self.frequencies, "level")
        new_rayleigh = (
            self.rayleigh_level
            if rayleigh_level is None
            else _spectrum(rayleigh_level, self.frequencies, "rayleigh_level")
        )
        if RAYLEIGH_KEY not in self.type_blocks and np.any(new_rayleigh > 0.0):
            raise ValueError("a positive rayleigh_level needs a Rayleigh field when the covariance is built.")
        blocks = _combine(self.type_blocks, new_level, new_p, new_rayleigh)
        return replace(self, corner_blocks=blocks, level=new_level, p=new_p, rayleigh_level=new_rayleigh)


def _combine(
    type_blocks: dict[str, NDArray[np.complex128]],
    level: NDArray[np.float64],
    p: NDArray[np.float64],
    rayleigh_level: NDArray[np.float64],
) -> NDArray[np.complex128]:
    """Return ``S [3 p U^P + 1.5 (1-p)(U^SV + U^SH)] + S_R U^R`` for all corners and frequencies."""
    weight_p = (3.0 * p * level)[..., None, None]
    weight_s = (1.5 * (1.0 - p) * level)[..., None, None]
    blocks = weight_p * type_blocks["P"] + weight_s * (type_blocks["SV"] + type_blocks["SH"])
    if RAYLEIGH_KEY in type_blocks:
        blocks = blocks + rayleigh_level[..., None, None] * type_blocks[RAYLEIGH_KEY]
    return blocks


def _free_mass_response(
    family: BodyWaveFamily | RayleighFamily,
    cavity: CavityModel | None,
    positions: NDArray[np.float64],
    beams: NDArray[np.float64],
    frequency: float,
) -> NDArray[np.complex128]:
    """Return ``(modes, 12)`` along-beam displacement ``-eta . a / omega^2`` per unit mode amplitude."""
    acceleration = family.acceleration(positions, frequency)
    if cavity is not None:
        displacement = family.displacement(positions, frequency)
        density = np.asarray(family.density_at(positions), dtype=float)
        acceleration = acceleration + cavity.acceleration(displacement, density, positions)
    omega = 2.0 * np.pi * frequency
    return -np.einsum("mpc,pc->mp", acceleration, beams) / omega**2


def _grid_body_blocks(
    freqs: NDArray[np.float64],
    layout: TwelveMassLayout,
    cavity: CavityModel | None,
    body: BodyWaveFamily,
) -> dict[str, NDArray[np.complex128]]:
    """Return the unit body-wave blocks ``(3, F, 4, 4)`` per type on the 2-D direction grid of ``body``."""
    positions, beams = layout.positions, layout.beam_vectors
    corners = layout.corner_blocks()
    n_dir = body.grid.size
    blocks = {key: np.zeros((N_CORNERS, freqs.size, 4, 4), dtype=complex) for key in BODY_KEYS}
    for index, frequency in enumerate(freqs):
        speed = float(frequency)
        responses = _free_mass_response(body, cavity, positions, beams, speed)
        weights = body.mode_power(speed)  # unit PSDs: just the direction weights, type-major.
        for corner, indices in enumerate(corners):  # explicit loop: corners may get their own field parameters.
            idx = list(indices)
            for t, key in enumerate(BODY_KEYS):
                sl = slice(t * n_dir, (t + 1) * n_dir)
                blocks[key][corner, index] = _gram(weights[sl], responses[sl][:, idx])
    return blocks


def _rayleigh_block(
    freqs: NDArray[np.float64],
    layout: TwelveMassLayout,
    cavity: CavityModel | None,
    rayleigh: RayleighFamily,
) -> tuple[NDArray[np.complex128], NDArray[np.float64]]:
    """Return the unit Rayleigh block ``(3, F, 4, 4)`` and the surface PSD ``(3, F)`` of the field."""
    positions, beams = layout.positions, layout.beam_vectors
    block = np.zeros((N_CORNERS, freqs.size, 4, 4), dtype=complex)
    level = np.zeros((N_CORNERS, freqs.size))
    ray_weights = rayleigh.field.azimuth_weights()
    for index, frequency in enumerate(freqs):
        speed = float(frequency)
        ray_responses = _free_mass_response(rayleigh, cavity, positions, beams, speed)
        surface_psd = float(np.asarray(rayleigh.field.surface_displacement_psd(np.array([speed])))[0])
        if not (np.isfinite(surface_psd) and surface_psd >= 0.0):
            raise ValueError(f"the Rayleigh surface PSD must be finite and non-negative, got {surface_psd}.")
        level[:, index] = surface_psd
        for corner, indices in enumerate(layout.corner_blocks()):
            block[corner, index] = _gram(ray_weights, ray_responses[:, list(indices)])
    return block, level


def twelve_corner_covariance(  # noqa: PLR0913 -- one argument per physically distinct input.
    frequencies: NDArray[np.floating] | list[float],
    layout: TwelveMassLayout,
    medium: ElasticHalfSpace,
    level: SpectrumInput,
    p: SpectrumInput,
    *,
    cavity: CavityModel | None = None,
    rayleigh: RayleighFamily | None = None,
    engine: Literal["quadrature", "grid"] = "quadrature",
    tolerance: float | None = None,
    n_theta: int | None = None,
    n_polar: int | None = None,
    n_azimuth: int | None = None,
    directional_density: SphereDensity = uniform_sphere_density,
    free_surface: bool = True,
) -> TwelveCornerCovariance:
    """Return the per-corner 12-TM covariance of a half-space body-wave (+ Rayleigh) field.

    The four test masses of each corner share one field; corners are independent (block diagonal).
    The unit-power blocks are evaluated once for all 12 masses per frequency (a mode response is a
    function of position only), but only within-corner Gram matrices are formed.

    Args:
        frequencies: Strictly positive, finite 1-D frequency grid in hertz.
        layout: The 12-mass layout, a :class:`~gwmock_newtonian_noise.detector.twelve.TwelveMassLayout`
            (positions, beam vectors, corners, strain coupling).
        medium: Homogeneous half space (UNANCHORED); ``layout.depth`` must lie in it.
        level: One-axis PSD ``S(f)`` of the incoming field, m^2/Hz: a callable of the frequency array,
            a scalar, an ``(F,)`` or a ``(3, F)`` array (per corner). Include any factor ``F_nu``.
        p: P fraction of the incoming field in ``[0, 1]`` (same forms as ``level``).
        cavity: The cavern around every test mass, or ``None`` for none.
        rayleigh: Optional independent Rayleigh field (its own surface PSD, azimuth density and phase
            speed); its medium must equal ``medium``. The same field is used at every corner.
        engine: ``"quadrature"`` (default): analytic azimuth integral and Gauss-Legendre incidence-angle
            quadrature with automatic node count (all masses at one depth, isotropic density).
            ``"grid"``: the original 2-D midpoint direction grid (cross-check; any density).
        tolerance: Quadrature only: relative tolerance of the node-count control (default ``1e-6``).
        n_theta: Quadrature only: fixed node count per sub-interval instead of the automatic one.
        n_polar: Grid only: ``cos(theta)`` cells of the upgoing direction grid (default 8).
        n_azimuth: Grid only: azimuth cells, even (the ``k -> -k`` pairing keeps the CSD real; an odd
            count leaves Im/Re ~ 1e-9; default 12). A multiple of 6 also keeps the 120° corner symmetry
            exact.
        directional_density: Density of incident directions (default isotropic); the quadrature engine
            supports only the default.
        free_surface: ``True`` (default): half space with a traction-free surface, incident directions
            upgoing. ``False``: the infinite-medium limit, directions over the whole sphere and no
            reflections (grid engine only; the depth of the layout then plays no role). Compare
            :func:`~gwmock_newtonian_noise.twelve.closed_form.closed_form_covariance`, its closed form.

    Returns:
        The :class:`TwelveCornerCovariance`; ``metadata`` records the engine, the node count (per
        frequency and its maximum) or grid size, the tolerance and the run time.

    Raises:
        ValueError: On invalid inputs, on options that belong to the other engine, if the quadrature
            engine is asked for masses at different depths, an anisotropic density or no free surface, or
            if a Rayleigh field is combined with ``free_surface=False``.
    """
    started = time.perf_counter()
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}, got {engine!r}.")
    if engine == "grid" and (tolerance is not None or n_theta is not None):
        raise ValueError("tolerance and n_theta belong to engine='quadrature', not to the direction grid.")
    if engine == "quadrature" and (n_polar is not None or n_azimuth is not None):
        raise ValueError("n_polar and n_azimuth belong to engine='grid', not to the quadrature.")
    if engine == "quadrature" and directional_density is not uniform_sphere_density:
        raise ValueError("engine='quadrature' supports only the isotropic directional density; use engine='grid'.")
    if engine == "quadrature" and not free_surface:
        raise ValueError("free_surface=False (infinite medium) is available with engine='grid' only.")
    if rayleigh is not None and not free_surface:
        raise ValueError("a Rayleigh field is a surface wave and needs free_surface=True.")
    freqs = np.array(frequencies, dtype=float)
    if freqs.ndim != 1 or freqs.size == 0 or not np.all(np.isfinite(freqs)) or np.any(freqs <= 0.0):
        raise ValueError("frequencies must be a non-empty 1-D array of finite, strictly positive values.")
    if rayleigh is not None and rayleigh.field.medium != medium:
        raise ValueError("the Rayleigh field must live in the same medium as the body waves.")
    level_arr = _spectrum(level, freqs, "level")
    p_arr = _spectrum(p, freqs, "p", upper=1.0)

    corners = layout.corner_blocks()
    engine_metadata: dict[str, Any]
    if engine == "grid":
        grid_polar = DEFAULT_N_POLAR if n_polar is None else n_polar
        grid_azimuth = DEFAULT_N_AZIMUTH if n_azimuth is None else n_azimuth
        if grid_azimuth % 2 != 0:
            raise ValueError(f"n_azimuth must be even so that every direction has its opposite, got {grid_azimuth}.")

        def unit(frequencies: NDArray[np.float64]) -> NDArray[np.float64]:
            return np.ones_like(frequencies)

        body = BodyWaveFamily(
            medium=medium,
            p_psd=unit,
            sv_psd=unit,
            sh_psd=unit,
            directional_density=directional_density,
            free_surface=free_surface,
            n_polar=grid_polar,
            n_azimuth=grid_azimuth,
        )
        unit_blocks = _grid_body_blocks(freqs, layout, cavity, body)
        grid_info = {"n_polar": grid_polar, "n_azimuth": grid_azimuth, "size": body.grid.size, "n_modes": body.n_modes}
        engine_metadata = {
            "grid": grid_info,
            "n_theta": None,
            "n_theta_max": None,
            "n_theta_by_type": None,
            "tolerance": None,
        }
    else:
        unit_blocks, nodes = quadrature_unit_blocks(freqs, layout, medium, cavity, tolerance=tolerance, n_theta=n_theta)
        per_frequency = np.max(np.stack(list(nodes.values())), axis=0)
        engine_metadata = {
            "grid": None,
            "n_theta": tuple(int(n) for n in per_frequency),
            "n_theta_max": int(per_frequency.max()),
            "n_theta_by_type": {key: tuple(int(n) for n in value) for key, value in nodes.items()},
            "tolerance": None
            if n_theta is not None
            else (DEFAULT_TOLERANCE if tolerance is None else float(tolerance)),
        }
    rayleigh_level = np.zeros((N_CORNERS, freqs.size))
    if rayleigh is not None:
        unit_blocks[RAYLEIGH_KEY], rayleigh_level = _rayleigh_block(freqs, layout, cavity, rayleigh)

    blocks = _combine(unit_blocks, level_arr, p_arr, rayleigh_level)
    metadata = {
        "engine": engine,
        "free_surface": free_surface,
        **engine_metadata,
        "n_frequencies": int(freqs.size),
        "runtime_seconds": time.perf_counter() - started,
        "medium": {"c_p": medium.p_wave_speed, "c_s": medium.s_wave_speed, "density": medium.density},
        "cavity_radius": None if cavity is None else cavity.radius,
        "rayleigh": rayleigh is not None,
        "n_masses_per_corner": N_MASSES_PER_DETECTOR,
    }
    return TwelveCornerCovariance(
        frequencies=freqs,
        corner_indices=corners,
        corner_blocks=blocks,
        coupling=layout.strain_coefficients(),
        type_blocks=unit_blocks,
        level=level_arr,
        p=p_arr,
        rayleigh_level=rayleigh_level,
        metadata=metadata,
    )


__all__ = [
    "BODY_KEYS",
    "ENGINES",
    "N_CORNERS",
    "RAYLEIGH_KEY",
    "TwelveCornerCovariance",
    "twelve_corner_covariance",
]
