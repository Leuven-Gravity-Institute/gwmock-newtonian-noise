r"""Per-corner field parameters of the 12-test-mass model.

Each of the three corners of the ET-Δ triangle has its own seismic field. A corner is described by

- ``spectrum`` ``S_nu(f)``: the one-axis displacement PSD (m^2/Hz) of the *incoming* body-wave ensemble
  (upgoing P, SV and SH waves, before the free-surface reflections and conversions are added),
- ``p`` ``p_nu(f)``: the part of ``S_nu`` carried by P waves,
- ``level_factor`` ``F_nu = 1 / kappa_nu^2``: an overall real factor on the corner's level (``kappa`` the
  amplitude mitigation factor; 1 for no mitigation),
- ``rayleigh_share`` ``r_nu(f)``: the fraction of the total horizontal one-axis PSD at the test-mass depth that
  is carried by an independent Rayleigh field (0: no Rayleigh field).

They enter the covariance through the existing recombination of
:class:`~gwmock_newtonian_noise.twelve.covariance.TwelveCornerCovariance`: its body-wave ``level`` is
``F_nu S_nu`` and its ``p`` is ``p_nu`` (``(3, F)`` arrays, one row per corner), and its Rayleigh *surface* PSD
follows from the share. There is no second code path and no new response evaluation: both engines are
supported because only the result object is touched.

Rayleigh share. With ``h_body`` and ``h_R`` the total horizontal one-axis PSDs at the depth ``z`` of the masses,
``h = (|u_x|^2 + |u_y|^2) / 2`` averaged over the modes of the respective field (the body-wave field includes
the reflected waves; a Rayleigh mode of unit surface vertical amplitude has the eigenfunction horizontal
displacement at ``z``), the share is ``r = S_R h_R / (F S h_body(p) + S_R h_R)`` and therefore

    S_R = r / (1 - r) * F S h_body(p) / h_R,

with ``h_body(p) = 3 p h_P + 1.5 (1 - p) (h_SV + h_SH)`` and ``h_tau`` the unit-power horizontal PSD of
wave type ``tau``. The share is a diagnostic-style input: it fixes the *relative* Rayleigh level, whatever the
absolute surface PSD of the Rayleigh family passed to the engine is.

UNANCHORED: spectra, ``p``, level factors and shares are caller inputs; values in tests are illustrative only.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from gwmock_newtonian_noise.families.rayleigh import RayleighFamily
from gwmock_newtonian_noise.twelve.covariance import N_CORNERS, RAYLEIGH_KEY, TwelveCornerCovariance
from gwmock_newtonian_noise.twelve.quadrature import horizontal_psd_per_type

#: A function of frequency: a callable of the frequency array, a scalar or an ``(F,)`` array.
FrequencyFunction = Callable[[NDArray[np.float64]], NDArray[np.float64]] | NDArray[np.floating] | float


@dataclass(frozen=True)
class CornerField:
    """The field parameters of one corner (all UNANCHORED).

    Attributes:
        spectrum: One-axis PSD ``S(f)`` of the incoming body-wave field in m^2/Hz (callable, scalar or
            ``(F,)`` array); non-negative.
        p: P fraction of ``spectrum`` in ``[0, 1]`` (same forms).
        rayleigh_share: Fraction of the total horizontal PSD at the mass depth carried by the Rayleigh field,
            in ``[0, 1)`` (same forms); 0 (the default) for no Rayleigh field.
        level_factor: ``F = 1 / kappa^2``, an overall real factor on the level, ``>= 0`` (default 1).
    """

    spectrum: FrequencyFunction
    p: FrequencyFunction
    rayleigh_share: FrequencyFunction = 0.0
    level_factor: float = 1.0

    def __post_init__(self) -> None:
        """Reject a negative or non-finite level factor."""
        if not (np.isfinite(self.level_factor) and self.level_factor >= 0.0):
            raise ValueError(f"level_factor must be finite and non-negative, got {self.level_factor}.")


@dataclass(frozen=True)
class CornerArrays:
    """The per-corner parameters evaluated on a frequency grid.

    Attributes:
        level: ``(3, F)`` body-wave level ``F_nu S_nu`` in m^2/Hz.
        p: ``(3, F)`` P fraction.
        rayleigh_share: ``(3, F)`` Rayleigh share.
    """

    level: NDArray[np.float64]
    p: NDArray[np.float64]
    rayleigh_share: NDArray[np.float64]


def _evaluate(
    value: FrequencyFunction, frequencies: NDArray[np.float64], label: str, *, upper: float | None, strict: bool = False
) -> NDArray[np.float64]:
    """Return ``value`` as a finite ``(F,)`` array in ``[0, upper]`` (``[0, upper)`` if ``strict``)."""
    raw = value(frequencies) if callable(value) else value
    try:
        array = np.broadcast_to(np.asarray(raw, dtype=float), frequencies.shape).copy()
    except ValueError as error:
        raise ValueError(f"{label} must be a scalar or have shape ({frequencies.size},).") from error
    too_high = False if upper is None else (np.any(array >= upper) if strict else np.any(array > upper))
    if not np.all(np.isfinite(array)) or np.any(array < 0.0) or too_high:
        bound = "" if upper is None else f" and {'below' if strict else 'at most'} {upper}"
        raise ValueError(f"{label} must be finite, non-negative{bound}.")
    return array


def _as_fields(fields: CornerField | Sequence[CornerField]) -> tuple[CornerField, ...]:
    """Return one field per corner; a single field means identical corners."""
    if isinstance(fields, CornerField):
        return (fields,) * N_CORNERS
    result = tuple(fields)
    if len(result) != N_CORNERS or not all(isinstance(field, CornerField) for field in result):
        raise ValueError(f"fields must be one CornerField or a sequence of {N_CORNERS} of them.")
    return result


def corner_arrays(
    fields: CornerField | Sequence[CornerField], frequencies: NDArray[np.floating] | Sequence[float]
) -> CornerArrays:
    """Evaluate the per-corner parameters on a frequency grid.

    Args:
        fields: One :class:`CornerField` per corner, or a single one for identical corners (passed
            explicitly: there is no default field).
        frequencies: Strictly positive, finite 1-D frequency grid in hertz.

    Returns:
        The ``(3, F)`` arrays: level ``F S``, ``p`` and Rayleigh share.

    Raises:
        ValueError: On invalid frequencies, a wrong number of fields or invalid parameter values.
    """
    freqs = np.array(frequencies, dtype=float)
    if freqs.ndim != 1 or freqs.size == 0 or not np.all(np.isfinite(freqs)) or np.any(freqs <= 0.0):
        raise ValueError("frequencies must be a non-empty 1-D array of finite, strictly positive values.")
    corners = _as_fields(fields)
    level = np.stack([f.level_factor * _evaluate(f.spectrum, freqs, "spectrum", upper=None) for f in corners])
    p = np.stack([_evaluate(f.p, freqs, "p", upper=1.0) for f in corners])
    share = np.stack([_evaluate(f.rayleigh_share, freqs, "rayleigh_share", upper=1.0, strict=True) for f in corners])
    return CornerArrays(level=level, p=p, rayleigh_share=share)


def horizontal_psd_at_depth(
    rayleigh: RayleighFamily, depth: float, frequencies: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the unit-power horizontal one-axis PSDs at the mass depth.

    Args:
        rayleigh: The Rayleigh family (its medium is the body-wave medium).
        depth: Depth of the masses in metres.
        frequencies: ``(F,)`` frequencies in hertz.

    Returns:
        ``(body, rayleigh_h)``: ``body`` has shape ``(F, 3)`` (P, SV, SH, per unit incoming amplitude PSD of
        that type; the reflected waves are included, by the incidence-angle quadrature) and ``rayleigh_h`` shape
        ``(F,)`` (per unit surface vertical PSD of the Rayleigh field).
    """
    medium = rayleigh.field.medium
    weights = rayleigh.field.azimuth_weights()
    position = np.array([[0.0, 0.0, depth]])
    body = np.stack([horizontal_psd_per_type(float(f), medium, depth) for f in frequencies])
    surface = np.empty(frequencies.size)
    for index, frequency in enumerate(frequencies):
        field = rayleigh.displacement(position, float(frequency))[:, 0, :]
        surface[index] = float(np.sum(weights * 0.5 * (np.abs(field[:, 0]) ** 2 + np.abs(field[:, 1]) ** 2)))
    return body, surface


def apply_corner_fields(
    result: TwelveCornerCovariance,
    fields: CornerField | Sequence[CornerField],
    *,
    rayleigh: RayleighFamily | None = None,
    depth: float | None = None,
) -> TwelveCornerCovariance:
    """Return ``result`` recombined with per-corner spectra, ``p``, level factors and Rayleigh shares.

    Uses :meth:`~gwmock_newtonian_noise.twelve.covariance.TwelveCornerCovariance.recombine`, so no response is
    re-evaluated and both engines work. The fields set the level absolutely: apply them *before* a
    normalisation. Applied to a normalised result they discard its factor and its ``normalisation*`` metadata.

    Args:
        result: A covariance from either engine (its unit blocks are reused).
        fields: One :class:`CornerField` per corner, or one for identical corners.
        rayleigh: The Rayleigh family the result was built with; needed only if a share is positive.
        depth: Depth of the masses in metres; needed only if a share is positive.

    Returns:
        The recombined covariance; ``metadata["level_factor"]`` records the three ``F_nu``.

    Raises:
        ValueError: On invalid parameters, or if a positive Rayleigh share is requested without a Rayleigh
            unit block in ``result``, a Rayleigh family or a depth.
    """
    arrays = corner_arrays(fields, result.frequencies)
    rayleigh_level = np.zeros_like(arrays.level)
    if np.any(arrays.rayleigh_share > 0.0):
        if RAYLEIGH_KEY not in result.type_blocks:
            raise ValueError("a positive rayleigh_share needs a result built with a Rayleigh field.")
        if rayleigh is None or depth is None:
            raise ValueError("a positive rayleigh_share needs the Rayleigh family and the mass depth.")
        body, surface = horizontal_psd_at_depth(rayleigh, float(depth), result.frequencies)
        if np.any(surface <= 0.0):
            raise ValueError("the Rayleigh field has no horizontal displacement at the mass depth.")
        p = arrays.p
        body_h = 3.0 * p * body[:, 0] + 1.5 * (1.0 - p) * (body[:, 1] + body[:, 2])
        share = arrays.rayleigh_share
        rayleigh_level = share / (1.0 - share) * arrays.level * body_h / surface
    new = result.recombine(p=arrays.p, level=arrays.level, rayleigh_level=rayleigh_level)
    factors = tuple(field.level_factor for field in _as_fields(fields))
    # The fields set the level absolutely, so a normalisation factor of the input is gone: do not report it.
    metadata = {key: value for key, value in result.metadata.items() if not key.startswith("normalisation")}
    return replace(new, metadata={**metadata, "level_factor": factors})


__all__ = [
    "CornerArrays",
    "CornerField",
    "apply_corner_fields",
    "corner_arrays",
    "horizontal_psd_at_depth",
]
