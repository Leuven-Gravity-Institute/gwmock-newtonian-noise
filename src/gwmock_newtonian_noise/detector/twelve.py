"""Twelve-test-mass ET-Δ layout: four cavity mirrors per interferometer.

Each of the three ET interferometers (IF) is a Michelson whose two arms are
Fabry-Perot cavities. The cavity mirrors are the test masses: for IF ``k`` the
input mirrors ``ITM1``/``ITM2`` sit near its own vertex and the end mirrors
``ETM1``/``ETM2`` near the two far vertices, giving 12 physical masses. Corner
``c`` (vertex ``c``) therefore holds the two ITMs of IF ``c``, the ``ETM1`` of
IF ``c - 1`` and the ``ETM2`` of IF ``c + 1`` (indices mod 3).

This module is geometry only: positions, beam directions, corner grouping and
the along-beam strain projection. It contains no physics and no site or preset
values; every distance is a required argument.

Conventions follow :mod:`gwmock_newtonian_noise.detector.geometry`: IF ``k``
sits at vertex ``k`` of an :func:`~gwmock_newtonian_noise.detector.geometry.equilateral_triangle`,
its positive arm (``a_k``, ``ITM1``/``ETM1``) runs to vertex ``k + 1`` and its
negative arm (``b_k``, ``ITM2``/``ETM2``) to vertex ``k + 2``. Coordinates are in
metres with ``z`` positive downward from the free surface, matching the seismic
field.

Tube spacing. Each triangle side is a tunnel with two low-frequency beam tubes,
one for the arm of the IF at either end. The beams are straight and cannot
cross, so a beam keeps its side of the arm line along the whole tunnel: the ITM
and ETM of one arm shift to the same side and the cavity length is unchanged.
The layout is chiral: every IF's ``inner_arm`` (positive or negative) uses the
inner tube (toward the triangle centroid, shifted by ``tube_spacing / 2``) and
the other arm the outer tube. Every tunnel then holds one inner and one outer
beam, and the three corners are identical up to a 120° rotation.

Strain. With the along-beam displacement ``u_m = e_m . dx_m`` of mass ``m`` and
``e_m`` the beam unit vector (``a_k`` or ``b_k``),

    h_k = [(u_ETM1 - u_ITM1) - (u_ETM2 - u_ITM2)] / L_cavity,

the four-mirror analogue of the beamsplitter form in
:meth:`~gwmock_newtonian_noise.detector.geometry.TriangleGeometry.strain_from_test_mass_displacements`.
For a long-wavelength metric perturbation ``dx = h . x / 2`` it equals
``d_k : h`` for any distances and tube spacing, because every beam is parallel
to its arm line and every ITM-ETM separation is ``L_cavity``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from gwmock_newtonian_noise.detector.geometry import N_DETECTORS, TriangleGeometry, equilateral_triangle

#: Test masses per interferometer (``ITM1``, ``ITM2``, ``ETM1``, ``ETM2``).
N_MASSES_PER_DETECTOR = 4

#: Total number of test masses in the layout.
N_TEST_MASSES = N_DETECTORS * N_MASSES_PER_DETECTOR

#: Roles of the four masses of one interferometer, in storage order.
MASS_ROLES: tuple[str, str, str, str] = ("ITM1", "ITM2", "ETM1", "ETM2")

InnerArm = Literal["positive", "negative"]


def mass_index(detector: int, role: str) -> int:
    """Return the index of mass ``role`` of interferometer ``detector`` in the 12-mass ordering."""
    if not 0 <= detector < N_DETECTORS:
        raise ValueError(f"detector must be in [0, {N_DETECTORS}), got {detector}.")
    if role not in MASS_ROLES:
        raise ValueError(f"role must be one of {MASS_ROLES}, got {role!r}.")
    return N_MASSES_PER_DETECTOR * detector + MASS_ROLES.index(role)


def _inward_normal(geometry: TriangleGeometry, start: int, stop: int) -> NDArray[np.float64]:
    """Return the horizontal unit normal of side ``start -> stop`` pointing at the centroid."""
    vertices = geometry.vertices
    direction = vertices[stop] - vertices[start]
    normal = np.array([-direction[1], direction[0], 0.0])
    normal /= np.linalg.norm(normal)
    midpoint = 0.5 * (vertices[start] + vertices[stop])
    if float(normal @ (vertices.mean(axis=0) - midpoint)) < 0.0:
        normal = -normal
    return normal


@dataclass(frozen=True)
class TwelveMassLayout:
    """The 12 cavity mirrors of ET-Δ, grouped by corner, with along-beam strain projection.

    Masses are stored interferometer by interferometer in the order
    ``IF0.ITM1, IF0.ITM2, IF0.ETM1, IF0.ETM2, IF1.ITM1, ...``.

    Attributes:
        d_itm: Distance of every ITM from its vertex along the arm line, in metres (``>= 0``).
        d_etm: Distance of every ETM from its far vertex along the arm line, in metres (``>= 0``).
        cavity_length: ITM-ETM distance of every cavity in metres (``> 0``). The triangle side
            length is ``cavity_length + d_itm + d_etm``.
        tube_spacing: Horizontal centre-to-centre distance of the two beam tubes of one tunnel, in
            metres (``>= 0``). Each tube lies ``tube_spacing / 2`` off the arm line.
        inner_arm: Which arm of every interferometer uses the inner tube; the other arm uses the
            outer tube. ``"positive"`` is the arm toward vertex ``k + 1``.
        depth: Depth of every test mass below the free surface in metres (``z`` positive down).
        orientation: Rotation of the whole triangle in the horizontal plane, in radians.
        geometry: The underlying triangle (derived, side length ``cavity_length + d_itm + d_etm``).
    """

    d_itm: float
    d_etm: float
    cavity_length: float
    tube_spacing: float
    inner_arm: InnerArm
    depth: float
    orientation: float = 0.0
    geometry: TriangleGeometry = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate the distances and derive the triangle."""
        for name in ("d_itm", "d_etm", "tube_spacing", "depth"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be finite and non-negative, got {value}.")
        if not (np.isfinite(self.cavity_length) and self.cavity_length > 0.0):
            raise ValueError(f"cavity_length must be positive, got {self.cavity_length}.")
        if self.inner_arm not in ("positive", "negative"):
            raise ValueError(f"inner_arm must be 'positive' or 'negative', got {self.inner_arm!r}.")
        side = self.cavity_length + self.d_itm + self.d_etm
        object.__setattr__(self, "geometry", equilateral_triangle(side, orientation=self.orientation))

    @property
    def side_length(self) -> float:
        """Return the triangle side length ``cavity_length + d_itm + d_etm`` in metres."""
        return self.cavity_length + self.d_itm + self.d_etm

    @property
    def identifiers(self) -> tuple[str, ...]:
        """Return the 12 stable ids ``IF{k}.{ITM1,ITM2,ETM1,ETM2}`` in storage order."""
        return tuple(f"IF{k}.{role}" for k in range(N_DETECTORS) for role in MASS_ROLES)

    @property
    def beam_vectors(self) -> NDArray[np.float64]:
        """Return the ``(12, 3)`` unit beam vectors (``a_k`` for ITM1/ETM1, ``b_k`` for ITM2/ETM2)."""
        vectors = np.empty((N_TEST_MASSES, 3))
        for k in range(N_DETECTORS):
            positive, negative = self.geometry.outward_arm_vectors(k)
            vectors[4 * k : 4 * k + 4] = (positive, negative, positive, negative)
        return vectors

    @property
    def positions(self) -> NDArray[np.float64]:
        """Return the ``(12, 3)`` positions in metres, ``z`` positive down."""
        vertices = self.geometry.vertices
        sign = {"positive": 1.0, "negative": -1.0}[self.inner_arm]
        half = 0.5 * self.tube_spacing
        positions = np.empty((N_TEST_MASSES, 3))
        for k in range(N_DETECTORS):
            for arm, (far, role_near, role_far) in enumerate(
                (((k + 1) % N_DETECTORS, "ITM1", "ETM1"), ((k + 2) % N_DETECTORS, "ITM2", "ETM2"))
            ):
                beam = self.beam_vectors[mass_index(k, role_near)]
                # Positive arm: +sign (inner iff inner_arm == "positive"); negative arm: the opposite.
                inward = sign if arm == 0 else -sign
                shift = inward * half * _inward_normal(self.geometry, k, far)
                positions[mass_index(k, role_near)] = vertices[k] + self.d_itm * beam + shift
                positions[mass_index(k, role_far)] = vertices[far] - self.d_etm * beam + shift
        positions[:, 2] = self.depth
        return positions

    def corner_blocks(self) -> tuple[tuple[int, ...], ...]:
        """Return, per corner, the indices of its four masses.

        Corner ``c`` holds ``(IF c ITM1, IF c ITM2, IF c-1 ETM1, IF c+1 ETM2)``.
        """
        return tuple(
            (
                mass_index(c, "ITM1"),
                mass_index(c, "ITM2"),
                mass_index((c - 1) % N_DETECTORS, "ETM1"),
                mass_index((c + 1) % N_DETECTORS, "ETM2"),
            )
            for c in range(N_DETECTORS)
        )

    def pair_distances(self, corner: int) -> NDArray[np.float64]:
        """Return the ``(4, 4)`` matrix of distances in metres between the masses of one corner.

        Rows and columns follow ``corner_blocks()[corner]``.
        """
        if not 0 <= corner < N_DETECTORS:
            raise ValueError(f"corner must be in [0, {N_DETECTORS}), got {corner}.")
        points = self.positions[list(self.corner_blocks()[corner])]
        return np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)

    def strain_coefficients(self) -> NDArray[np.float64]:
        """Return the ``(3, 12)`` matrix mapping along-beam displacements ``u`` to strains ``h = C u``."""
        coefficients = np.zeros((N_DETECTORS, N_TEST_MASSES))
        for k in range(N_DETECTORS):
            coefficients[k, mass_index(k, "ETM1")] = 1.0
            coefficients[k, mass_index(k, "ITM1")] = -1.0
            coefficients[k, mass_index(k, "ETM2")] = -1.0
            coefficients[k, mass_index(k, "ITM2")] = 1.0
        return coefficients / self.cavity_length

    def strain_coefficients_3d(self) -> NDArray[np.float64]:
        """Return the ``(3, 12, 3)`` coefficients acting on 3-D displacements, ``h_k = sum_{m,i} C[k,m,i] dx[m,i]``."""
        return self.strain_coefficients()[:, :, None] * self.beam_vectors[None, :, :]

    def strain(self, displacements: NDArray[np.floating] | NDArray[np.complexfloating]) -> NDArray[np.complex128]:
        """Return the three strains for 3-D displacements of the 12 masses.

        Args:
            displacements: Array of shape ``(..., 12, 3)``, complex or real.

        Returns:
            Complex array of shape ``(..., 3)``.
        """
        displacement = np.asarray(displacements, dtype=complex)
        if displacement.ndim < 2 or displacement.shape[-2:] != (N_TEST_MASSES, 3):  # noqa: PLR2004
            raise ValueError(f"displacements must have shape (..., {N_TEST_MASSES}, 3), got {displacement.shape}.")
        return np.einsum("kmi,...mi->...k", self.strain_coefficients_3d(), displacement)


__all__ = [
    "MASS_ROLES",
    "N_MASSES_PER_DETECTOR",
    "N_TEST_MASSES",
    "InnerArm",
    "TwelveMassLayout",
    "mass_index",
]
