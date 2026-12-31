"""Public entry point of the twelve-test-mass model: one configuration in, one result out.

:func:`compute_twelve_tm_covariance` turns a :class:`~gwmock_newtonian_noise.twelve.config.TwelveTestMassConfig`
and a frequency grid into a :class:`~gwmock_newtonian_noise.twelve.covariance.TwelveCornerCovariance`. The result
holds the channel matrix (``channel_matrix``, ``(F, 3, 3)``), the test-mass blocks (``corner_blocks`` and the
block-diagonal ``tm_matrix``), the contribution of every mass pair (``pair_contributions``), the unit blocks per
wave type (``type_blocks``) and a ``metadata`` mapping with the provenance of the run:

``package_version``
    Version of this package.
``config_hash``
    SHA-256 of the validated configuration as written (not of the result: equivalent spellings, such as a shared
    field and three identical ones, hash differently); ``config_yaml`` is the configuration itself.
``preset``, ``provisional``
    The preset name (or ``None``) and whether the result rests on a provisional preset.
``engine``, ``nodes``
    The engine, and its node count (quadrature: the largest count per sub-interval; grid: number of directions;
    closed form: ``None``). Engine details (``n_theta``, ``grid``, ``tolerance``) are alongside.
``normalisation``
    The mode (``"none"`` if not normalised); a normalisation also records ``normalisation_target`` and
    ``normalisation_factor``.

The order of the steps is fixed: the engine builds the unit blocks, the corner fields (spectrum, ``p``, Rayleigh
share, level factor) set the level, and the normalisation rescales it last.

:func:`save_twelve_result` and :func:`load_twelve_result` store a result in one ``.npz`` file and read it back
bit-identically. The module also has two helpers for the P fraction ``p`` of the incoming field:
:func:`p_equipartition` and :func:`per_type_psd`.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from gwmock_newtonian_noise.families.rayleigh import RayleighFamily
from gwmock_newtonian_noise.seismic.field import RayleighWaveFieldConfig
from gwmock_newtonian_noise.seismic.spectrum import uniform_directional_density
from gwmock_newtonian_noise.twelve.closed_form import closed_form_covariance
from gwmock_newtonian_noise.twelve.config import Curve, TwelveTestMassConfig
from gwmock_newtonian_noise.twelve.corners import apply_corner_fields, corner_arrays
from gwmock_newtonian_noise.twelve.covariance import TwelveCornerCovariance, twelve_corner_covariance
from gwmock_newtonian_noise.twelve.normalisation import normalise_channel_mean, normalise_test_mass
from gwmock_newtonian_noise.version import __version__

#: Version of the ``.npz`` layout written by :func:`save_twelve_result`.
FORMAT_VERSION = 1

_ARRAY_FIELDS = ("frequencies", "corner_blocks", "coupling", "level", "p", "rayleigh_level")
_TYPE_PREFIX = "type_block__"
_METADATA_ARRAY_PREFIX = "metadata_array__"


def p_equipartition(c_p: float, c_s: float) -> float:
    """Return the P fraction ``1 / (1 + 2 (c_p / c_s)^3)`` of an equipartitioned diffuse field.

    In a fully diffuse field every mode carries the same energy, and the shear modes (two polarisations, speed
    ``c_s``) outnumber the P modes by ``2 (c_p / c_s)^3``; ``p`` is the P share of the one-axis PSD. It is 0.059 at
    5000 / 2500 m/s.

    Args:
        c_p: P-wave speed.
        c_s: S-wave speed, positive and below ``c_p``.

    Returns:
        The P fraction in ``(0, 1)``.

    Raises:
        ValueError: If the speeds are not finite with ``0 < c_s < c_p``.
    """
    if not (np.isfinite(c_p) and np.isfinite(c_s) and 0.0 < c_s < c_p):
        raise ValueError(f"the speeds must be finite with 0 < c_s < c_p, got c_p={c_p}, c_s={c_s}.")
    return 1.0 / (1.0 + 2.0 * (c_p / c_s) ** 3)


def per_type_psd(spectrum: ArrayLike, p: ArrayLike) -> dict[str, NDArray[np.float64]]:
    """Return the amplitude PSD of each incoming wave type for a one-axis PSD ``S`` and a P fraction ``p``.

    ``spectrum`` and ``p`` refer to the incoming field (before the free-surface reflections). An isotropic field of
    type amplitude PSDs ``A_P``, ``A_SV`` and ``A_SH`` has the one-axis PSD ``(A_P + A_SV + A_SH) / 3`` and the P
    share ``A_P / (A_P + A_SV + A_SH)``, so ``A_P = 3 p S`` and ``A_SV = A_SH = 1.5 (1 - p) S``.

    Args:
        spectrum: One-axis PSD ``S`` (non-negative; any shape that broadcasts with ``p``).
        p: P fraction in ``[0, 1]``.

    Returns:
        The arrays ``{"P": ..., "SV": ..., "SH": ...}`` of the broadcast shape.

    Raises:
        ValueError: If ``spectrum`` is negative or non-finite, or ``p`` is outside ``[0, 1]``.
    """
    level, fraction = np.broadcast_arrays(np.asarray(spectrum, dtype=float), np.asarray(p, dtype=float))
    if not np.all(np.isfinite(level)) or np.any(level < 0.0):
        raise ValueError("spectrum must be finite and non-negative.")
    if not np.all(np.isfinite(fraction)) or np.any(fraction < 0.0) or np.any(fraction > 1.0):
        raise ValueError("p must be in [0, 1].")
    shear = 1.5 * (1.0 - fraction) * level
    return {"P": 3.0 * fraction * level, "SV": shear, "SH": shear.copy()}


def _rayleigh_family(config: TwelveTestMassConfig) -> RayleighFamily:
    """Return a Rayleigh family of unit surface PSD: the share fixes the level relative to the body waves."""
    medium = config.medium.to_medium()
    field = RayleighWaveFieldConfig(
        medium=medium,
        surface_displacement_psd=np.ones_like,
        directional_density=uniform_directional_density,
        n_azimuth=config.numerics.rayleigh_n_azimuth,
    )
    return RayleighFamily(field=field)


def _nodes(metadata: Mapping[str, Any]) -> int | None:
    """Return the node count of the engine: quadrature nodes (largest), grid directions, or ``None``."""
    if metadata.get("n_theta_max") is not None:
        return int(metadata["n_theta_max"])
    if metadata.get("grid") is not None:
        return int(metadata["grid"]["size"])
    return None


def _run_engine(config: TwelveTestMassConfig, frequencies: NDArray[np.float64]) -> TwelveCornerCovariance:
    """Return the covariance of the configured engine with the corner fields applied."""
    layout, medium, cavity = config.geometry.to_layout(), config.medium.to_medium(), config.to_cavity()
    fields = tuple(field.to_corner_field() for field in config.fields)
    arrays = corner_arrays(fields, frequencies)
    numerics = config.numerics
    rayleigh = _rayleigh_family(config) if config.has_rayleigh else None
    if numerics.engine == "closed_form":
        result = closed_form_covariance(frequencies, layout, medium, arrays.level, arrays.p, cavity=cavity)
    else:
        result = twelve_corner_covariance(
            frequencies,
            layout,
            medium,
            arrays.level,
            arrays.p,
            cavity=cavity,
            rayleigh=rayleigh,
            engine=numerics.engine,
            # The configuration leaves the options of the other engine at ``None``.
            tolerance=numerics.tolerance,
            n_theta=numerics.n_theta,
            n_polar=numerics.n_polar,
            n_azimuth=numerics.n_azimuth,
        )
    return apply_corner_fields(result, fields, rayleigh=rayleigh, depth=layout.depth)


def _normalise(result: TwelveCornerCovariance, config: TwelveTestMassConfig) -> TwelveCornerCovariance:
    """Return ``result`` rescaled as configured (unchanged for ``mode="none"``)."""
    norm = config.normalisation
    if norm.mode == "none":
        return result
    provenance = norm.provenance or ""
    # The configuration requires a target for both modes, and one single curve for the channel mean.
    if norm.mode == "channel_mean":
        return normalise_channel_mean(result, cast("Curve", norm.target).as_target(), provenance=provenance)
    targets = norm.target if isinstance(norm.target, tuple) else (cast("Curve", norm.target),)
    pairs = [target.as_target() for target in targets]
    return normalise_test_mass(result, pairs if len(pairs) > 1 else pairs[0], provenance=provenance)


def compute_twelve_tm_covariance(config: TwelveTestMassConfig, frequencies: ArrayLike) -> TwelveCornerCovariance:
    """Return the twelve-test-mass covariance of a configuration, with provenance.

    Using a preset warns once: presets are provisional and to be replaced before production data.

    Args:
        config: The configuration.
        frequencies: Strictly positive, finite 1-D frequency grid in hertz. Tabulated spectra and targets must
            cover it (no extrapolation).

    Returns:
        The :class:`~gwmock_newtonian_noise.twelve.covariance.TwelveCornerCovariance`; see the module docstring
        for its ``metadata``.

    Raises:
        TypeError: If ``config`` is not a :class:`~gwmock_newtonian_noise.twelve.config.TwelveTestMassConfig`.
        ValueError: On invalid frequencies, or frequencies outside a tabulated curve.
    """
    if not isinstance(config, TwelveTestMassConfig):
        raise TypeError(f"config must be a TwelveTestMassConfig, got {type(config).__name__}.")
    if config.preset is not None:
        warnings.warn(
            f"preset {config.preset!r} is provisional, replace before production data.", UserWarning, stacklevel=2
        )
    grid = np.array(frequencies, dtype=float)
    result = _normalise(_run_engine(config, grid), config)
    metadata = {
        **result.metadata,
        "package_version": __version__,
        "config_hash": config.config_hash,
        "config_yaml": config.to_yaml(),
        "preset": config.preset,
        "provisional": config.preset is not None,
        "nodes": _nodes(result.metadata),
        "normalisation": config.normalisation.mode,
    }
    return replace(result, metadata=metadata)


def _to_jsonable(value: Any) -> Any:
    """Return ``value`` with mappings as dicts, tuples as lists and NumPy scalars as Python numbers."""
    if isinstance(value, Mapping):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        raise TypeError("cannot store a list in the metadata (use a tuple): lists and tuples are not distinguished.")
    if isinstance(value, tuple):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, bool | int | float | str):
        return value
    raise TypeError(f"cannot store metadata value of type {type(value).__name__}.")


def _from_jsonable(value: Any) -> Any:
    """Invert :func:`_to_jsonable`: JSON lists become tuples (lists are rejected on saving)."""
    if isinstance(value, dict):
        return {key: _from_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return tuple(_from_jsonable(item) for item in value)
    return value


def save_twelve_result(result: TwelveCornerCovariance, path: str | Path) -> None:
    """Write ``result`` to one ``.npz`` file; :func:`load_twelve_result` reads it back bit-identically.

    The file holds the arrays, the unit blocks and the metadata, which includes the YAML text of the
    configuration (``metadata["config_yaml"]``) and the provenance.

    Args:
        result: A result of :func:`compute_twelve_tm_covariance` (or of an engine).
        path: Target file; it is overwritten.

    Raises:
        TypeError: If the metadata holds a value that cannot be stored (a list, an object array, ...).
    """
    metadata = dict(result.metadata)
    arrays: dict[str, Any] = {name: getattr(result, name) for name in _ARRAY_FIELDS}
    arrays["corner_indices"] = np.array(result.corner_indices, dtype=np.int64)
    for key, block in result.type_blocks.items():
        arrays[_TYPE_PREFIX + key] = block
    for key in [key for key, value in metadata.items() if isinstance(value, np.ndarray)]:
        if metadata[key].dtype.hasobject:
            raise TypeError(f"cannot store metadata array {key!r}: object arrays are not supported.")
        arrays[_METADATA_ARRAY_PREFIX + key] = metadata.pop(key)
    description = {
        "format_version": FORMAT_VERSION,
        "type_block_keys": list(result.type_blocks),
        "metadata": _to_jsonable(metadata),
    }
    with Path(path).open("wb") as handle:
        np.savez_compressed(handle, description=np.array(json.dumps(description)), **arrays)


def load_twelve_result(path: str | Path) -> TwelveCornerCovariance:
    """Return the result stored by :func:`save_twelve_result`.

    Args:
        path: The ``.npz`` file.

    Returns:
        The result, equal to the saved one in every array and in the metadata.

    Raises:
        ValueError: If the file is not a result of a supported format version.
    """
    with np.load(Path(path), allow_pickle=False) as data:
        if "description" not in data.files:
            raise ValueError(f"{str(path)!r} is not a twelve-test-mass result file.")
        description = json.loads(str(data["description"]))
        if description.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"unsupported result format version {description.get('format_version')!r}.")
        metadata = _from_jsonable(description["metadata"])
        for name in data.files:
            if name.startswith(_METADATA_ARRAY_PREFIX):
                array = data[name]
                array.setflags(write=False)
                metadata[name.removeprefix(_METADATA_ARRAY_PREFIX)] = array
        return TwelveCornerCovariance(
            **{name: data[name] for name in _ARRAY_FIELDS},
            corner_indices=tuple(tuple(int(i) for i in row) for row in data["corner_indices"]),
            type_blocks={key: data[_TYPE_PREFIX + key] for key in description["type_block_keys"]},
            metadata=metadata,
        )


__all__ = [
    "FORMAT_VERSION",
    "compute_twelve_tm_covariance",
    "load_twelve_result",
    "p_equipartition",
    "per_type_psd",
    "save_twelve_result",
]
