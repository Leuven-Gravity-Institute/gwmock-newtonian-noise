"""Per-corner 12-test-mass Newtonian-noise covariance on the direction grid.

Reference implementation of the 12-TM model: for each of the three corners of the
ET-Δ triangle the 4x4 cross-spectral matrix of the along-beam displacement of the
four test masses sitting there, from an isotropic half-space P/SV/SH body-wave
field (free surface, optional cavern) and an optional independent Rayleigh field.
Corners are independent, so the 12x12 test-mass matrix is block diagonal and no
pair of masses ~10 km apart is ever formed.

No physics lives here. Every response comes from the existing field families:
:class:`~gwmock_newtonian_noise.families.body.BodyWaveFamily` with
``free_surface=True`` (incident waves, free-surface reflections and the bulk plus
areal gravity of the half space), :class:`~gwmock_newtonian_noise.families.response.CavityModel`
(the cavern term) and, optionally,
:class:`~gwmock_newtonian_noise.families.rayleigh.RayleighFamily`. This module only

1. evaluates the Newtonian acceleration ``a_m(r_j)`` of every mode ``m`` at the
   test masses,
2. converts it to the along-beam displacement of a free mass,
   ``v_{m,j} = -eta_j . a_m(r_j) / omega^2``, and
3. forms the Gram matrices of the CSD convention of
   :mod:`gwmock_newtonian_noise.covariance`, ``C_ab = P conj(R_a) R_b``.

Definitions follow the 12-TM contract (D1-D10): with the mode powers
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
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gwmock_newtonian_noise.detector.twelve import N_MASSES_PER_DETECTOR, N_TEST_MASSES, TwelveMassLayout
from gwmock_newtonian_noise.families.base import SphereDensity, uniform_sphere_density
from gwmock_newtonian_noise.families.body import BODY_WAVE_TYPES, BodyWaveFamily
from gwmock_newtonian_noise.families.rayleigh import RayleighFamily
from gwmock_newtonian_noise.families.response import CavityModel
from gwmock_newtonian_noise.seismic.medium import ElasticHalfSpace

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
        metadata: Grid size, run time, medium and switches used.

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


def twelve_corner_covariance(  # noqa: PLR0913 -- one argument per physically distinct input.
    frequencies: NDArray[np.floating] | list[float],
    layout: TwelveMassLayout,
    medium: ElasticHalfSpace,
    level: SpectrumInput,
    p: SpectrumInput,
    *,
    cavity: CavityModel | None = None,
    rayleigh: RayleighFamily | None = None,
    n_polar: int = 8,
    n_azimuth: int = 12,
    directional_density: SphereDensity = uniform_sphere_density,
) -> TwelveCornerCovariance:
    """Return the per-corner 12-TM covariance of a half-space body-wave (+ Rayleigh) field.

    The four test masses of each corner share one field; corners are independent (block diagonal).
    The unit-power blocks are evaluated once for all 12 masses per frequency (a mode response is a
    function of position only), but only within-corner Gram matrices are formed.

    Args:
        frequencies: Strictly positive, finite 1-D frequency grid in hertz.
        layout: The ISS-002 12-mass layout (positions, beam vectors, corners, strain coupling).
        medium: Homogeneous half space (UNANCHORED); ``layout.depth`` must lie in it.
        level: One-axis PSD ``S(f)`` of the incoming field, m^2/Hz: a callable of the frequency array,
            a scalar, an ``(F,)`` or a ``(3, F)`` array (per corner). Include any factor ``F_nu``.
        p: P fraction of the incoming field in ``[0, 1]`` (same forms as ``level``).
        cavity: The cavern around every test mass, or ``None`` for none.
        rayleigh: Optional independent Rayleigh field (its own surface PSD, azimuth density and phase
            speed); its medium must equal ``medium``. The same field is used at every corner.
        n_polar: ``cos(theta)`` cells of the upgoing direction grid.
        n_azimuth: Azimuth cells, even (the ``k -> -k`` pairing keeps the CSD real; an odd count leaves
            Im/Re ~ 1e-9). A multiple of 6 also keeps the 120° corner symmetry exact.
        directional_density: Density of incident directions (default isotropic).

    Returns:
        The :class:`TwelveCornerCovariance`; ``metadata`` records the grid size and the run time.
    """
    started = time.perf_counter()
    freqs = np.array(frequencies, dtype=float)
    if n_azimuth % 2 != 0:
        raise ValueError(f"n_azimuth must be even so that every direction has its opposite, got {n_azimuth}.")
    if freqs.ndim != 1 or freqs.size == 0 or not np.all(np.isfinite(freqs)) or np.any(freqs <= 0.0):
        raise ValueError("frequencies must be a non-empty 1-D array of finite, strictly positive values.")
    if rayleigh is not None and rayleigh.field.medium != medium:
        raise ValueError("the Rayleigh field must live in the same medium as the body waves.")
    level_arr = _spectrum(level, freqs, "level")
    p_arr = _spectrum(p, freqs, "p", upper=1.0)

    def unit(frequencies: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.ones_like(frequencies)

    body = BodyWaveFamily(
        medium=medium,
        p_psd=unit,
        sv_psd=unit,
        sh_psd=unit,
        directional_density=directional_density,
        free_surface=True,
        n_polar=n_polar,
        n_azimuth=n_azimuth,
    )
    positions, beams = layout.positions, layout.beam_vectors
    corners = layout.corner_blocks()
    n_dir = body.grid.size
    keys = (*BODY_KEYS, RAYLEIGH_KEY) if rayleigh is not None else BODY_KEYS
    unit_blocks = {key: np.zeros((N_CORNERS, freqs.size, 4, 4), dtype=complex) for key in keys}
    rayleigh_level = np.zeros((N_CORNERS, freqs.size))
    for index, frequency in enumerate(freqs):
        speed = float(frequency)
        responses = _free_mass_response(body, cavity, positions, beams, speed)
        weights = body.mode_power(speed)  # unit PSDs: just the direction weights, type-major.
        if rayleigh is not None:
            ray_responses = _free_mass_response(rayleigh, cavity, positions, beams, speed)
            ray_weights = rayleigh.field.azimuth_weights()
            surface_psd = float(np.asarray(rayleigh.field.surface_displacement_psd(np.array([speed])))[0])
            if not (np.isfinite(surface_psd) and surface_psd >= 0.0):
                raise ValueError(f"the Rayleigh surface PSD must be finite and non-negative, got {surface_psd}.")
            rayleigh_level[:, index] = surface_psd
        for corner, indices in enumerate(corners):  # explicit corner loop: ISS-007 makes corners differ.
            idx = list(indices)
            for t, key in enumerate(BODY_KEYS):
                sl = slice(t * n_dir, (t + 1) * n_dir)
                unit_blocks[key][corner, index] = _gram(weights[sl], responses[sl][:, idx])
            if rayleigh is not None:
                unit_blocks[RAYLEIGH_KEY][corner, index] = _gram(ray_weights, ray_responses[:, idx])

    blocks = _combine(unit_blocks, level_arr, p_arr, rayleigh_level)
    metadata = {
        "grid": {"n_polar": n_polar, "n_azimuth": n_azimuth, "size": n_dir, "n_modes": body.n_modes},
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
    "N_CORNERS",
    "RAYLEIGH_KEY",
    "TwelveCornerCovariance",
    "twelve_corner_covariance",
]
