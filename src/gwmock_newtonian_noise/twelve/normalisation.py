r"""Normalisations of the 12-test-mass covariance: ``test_mass`` and ``channel_mean``.

A normalisation multiplies the model level by a real, non-negative factor ``g(f)`` so that a chosen output
equals a target curve. The factor acts on the body-wave level and the Rayleigh surface level of the result,
hence on the TM blocks ``U``, the channel matrix ``C`` and the pair contributions alike (the sum rule
``sum_jj' Pi_jj' = C_kl`` is preserved), and coherences inside a corner are unchanged. Because the unit blocks
are shared, ``recombine`` keeps working on a normalised result (a later change of ``p`` keeps ``g`` fixed: it
is *not* re-derived). Exactly one mode is applied per call; its name and a provenance string for the target are
stored in the metadata (``normalisation``, ``normalisation_target``, ``normalisation_factor``, read-only).

The factor is fixed when the normalisation is applied. A later ``recombine(p=...)`` or ``recombine(level=...)`` of
the normalised result keeps that factor, so the target is no longer met for the new ``p``: normalise again after
changing ``p`` (and apply corner fields before normalising, not after).

``test_mass``. For corner ``nu`` the single-test-mass NN strain-equivalent PSD is

    S_1,nu(f) = (1 / (4 L^2)) sum_{j in nu} U_nu;jj(f)        (1/Hz),

the mean over the four masses of the corner (with ``L`` the cavity length, ``c_kj = +-1/L``), so no named mass is
the reference. The factor ``g_nu = S_target,nu / S_1,nu`` makes ``S_1,nu`` equal to the target of that corner. The
level factor ``F_nu`` of the corner drops out (it belongs in the target). The channel PSD then follows from the
geometry: the two input masses of one interferometer are correlated and give about 3/4 of four uncorrelated masses
at low frequency.

``channel_mean``. One factor for all corners,

    g(f) = S_target(f) / [(C_11 + C_22 + C_33) / 3],

so that the mean channel PSD equals the target; relative differences between channels and corners are kept.

Targets are given as arrays ``(frequencies, psd)``, strictly increasing positive frequencies and positive PSDs,
interpolated linearly in ``log f``-``log PSD``; frequencies outside the tabulated range raise. Nothing is read
from files.

UNANCHORED: targets are caller inputs; values in tests are illustrative only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import cast

import numpy as np
from numpy.typing import NDArray

from gwmock_newtonian_noise.twelve.covariance import N_CORNERS, TwelveCornerCovariance

#: A target curve: ``(frequencies in Hz, PSD in 1/Hz)``.
Target = tuple[Sequence[float] | NDArray[np.floating], Sequence[float] | NDArray[np.floating]]

TEST_MASS = "test_mass"
CHANNEL_MEAN = "channel_mean"


def interpolate_target(target: Target, frequencies: NDArray[np.float64], label: str = "target") -> NDArray[np.float64]:
    """Return the target PSD at ``frequencies`` by log-log interpolation.

    Args:
        target: ``(f, psd)``: strictly increasing positive frequencies and positive PSDs, at least two points.
        frequencies: ``(F,)`` frequencies in hertz to evaluate at.
        label: Name used in error messages.

    Returns:
        The ``(F,)`` interpolated PSD.

    Raises:
        ValueError: If the target is malformed or ``frequencies`` leave its tabulated range.
    """
    try:
        grid, values = (np.asarray(part, dtype=float) for part in target)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a pair (frequencies, psd) of numeric arrays.") from error
    if grid.ndim != 1 or grid.shape != values.shape or grid.size < 2:  # noqa: PLR2004 -- two points at least.
        raise ValueError(f"{label} must be two 1-D arrays of equal length with at least two points.")
    if not (np.all(np.isfinite(grid)) and np.all(np.isfinite(values)) and np.all(grid > 0.0) and np.all(values > 0.0)):
        raise ValueError(f"{label} frequencies and PSD values must be finite and positive.")
    if np.any(np.diff(grid) <= 0.0):
        raise ValueError(f"{label} frequencies must be strictly increasing.")
    if np.any(frequencies < grid[0]) or np.any(frequencies > grid[-1]):
        raise ValueError(
            f"{label} covers {grid[0]:g}-{grid[-1]:g} Hz but the covariance has frequencies outside that range."
        )
    return np.exp(np.interp(np.log(frequencies), np.log(grid), np.log(values)))


def _cavity_length(result: TwelveCornerCovariance) -> float:
    """Return the cavity length ``L`` from the strain coupling ``c_kj = +-1/L``."""
    return 1.0 / float(np.max(np.abs(result.coupling)))


def _apply(
    result: TwelveCornerCovariance, factor: NDArray[np.float64], mode: str, provenance: str
) -> TwelveCornerCovariance:
    """Return ``result`` with level and Rayleigh level scaled by the ``(3, F)`` ``factor``."""
    if not isinstance(provenance, str) or not provenance:
        raise ValueError("provenance must be a non-empty string describing the target.")
    new = result.recombine(level=factor * result.level, rayleigh_level=factor * result.rayleigh_level)
    stored = factor.copy()
    stored.setflags(write=False)
    metadata = {
        **result.metadata,
        "normalisation": mode,
        "normalisation_target": provenance,
        "normalisation_factor": stored,
    }
    return replace(new, metadata=metadata)


def single_mass_psd(result: TwelveCornerCovariance) -> NDArray[np.float64]:
    """Return the ``(3, F)`` single-mass strain-equivalent PSD ``S_1,nu = sum_j U_jj / (4 L^2)`` in 1/Hz."""
    diagonal = np.einsum("cfjj->cfj", result.corner_blocks).real
    return diagonal.sum(axis=-1) / (4.0 * _cavity_length(result) ** 2)


def normalise_test_mass(
    result: TwelveCornerCovariance, single_tm_target: Target | Sequence[Target], *, provenance: str
) -> TwelveCornerCovariance:
    """Rescale every corner so that its single-mass NN strain-equivalent PSD equals a target.

    Args:
        result: A covariance from either engine.
        single_tm_target: One ``(f, psd)`` pair used for all corners, or a sequence of three pairs, one per
            corner (e.g. a budget term divided by 4 and by ``kappa_nu^2``).
        provenance: Where the target comes from (stored in the metadata; required).

    Returns:
        The normalised covariance (``metadata["normalisation"] == "test_mass"``).

    Raises:
        ValueError: On a malformed target, frequencies outside its range, or a corner whose single-mass level is
            zero (no factor exists).
    """
    count = (
        len(single_tm_target)
        if isinstance(single_tm_target, Sequence | np.ndarray) and not isinstance(single_tm_target, str | bytes)
        else -1
    )
    if count not in (2, N_CORNERS):
        raise ValueError(f"single_tm_target must be one (f, psd) pair or {N_CORNERS} of them.")
    # The number of entries tells a pair (f, psd) from one target per corner.
    targets = cast("list[Target]", list(single_tm_target) if count == N_CORNERS else [single_tm_target] * N_CORNERS)
    wanted = np.stack([interpolate_target(t, result.frequencies, "single_tm_target") for t in targets])
    current = single_mass_psd(result)
    if np.any(current <= 0.0):
        raise ValueError("a corner has a zero single-mass level; the test_mass factor is undefined.")
    return _apply(result, wanted / current, TEST_MASS, provenance)


def normalise_channel_mean(
    result: TwelveCornerCovariance, channel_target: Target, *, provenance: str
) -> TwelveCornerCovariance:
    """Rescale all corners by one factor so that the mean channel PSD equals a target.

    Args:
        result: A covariance from either engine.
        channel_target: ``(f, psd)`` of the NN strain PSD (1/Hz) the mean of the three channel PSDs is held to.
        provenance: Where the target comes from (stored in the metadata; required).

    Returns:
        The normalised covariance (``metadata["normalisation"] == "channel_mean"``); coherences are unchanged.

    Raises:
        ValueError: On a malformed target, frequencies outside its range, or where the channel PSDs sum to
            zero.
    """
    wanted = interpolate_target(channel_target, result.frequencies, "channel_target")
    mean_psd = np.einsum("fkk->f", result.channel_matrix).real / result.coupling.shape[0]
    if np.any(mean_psd <= 0.0):
        raise ValueError("the channel PSDs sum to zero at some frequency; the channel_mean factor is undefined.")
    factor = np.broadcast_to(wanted / mean_psd, result.level.shape).copy()
    return _apply(result, factor, CHANNEL_MEAN, provenance)


__all__ = [
    "CHANNEL_MEAN",
    "TEST_MASS",
    "Target",
    "interpolate_target",
    "normalise_channel_mean",
    "normalise_test_mass",
    "single_mass_psd",
]
