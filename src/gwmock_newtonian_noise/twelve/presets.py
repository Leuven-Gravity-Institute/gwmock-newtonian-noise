"""Provisional site presets of the twelve-test-mass model.

A preset is a named set of site parameters (medium, layout, depth, cavern, ``p``) that a configuration can
request with ``preset="..."``. There is no default preset: without one, every site parameter must be given.

Both presets are PROVISIONAL. Using one emits a warning and marks the result (``metadata["provisional"]``);
the values are to be replaced before production data.

``et_lf_triangle``
    A crustal medium (5000 / 2500 m/s, 2700 kg/m^3) with the layout of the low-frequency ET-Δ triangle: test
    masses 64.12 m (input) and 536.35 m (end) from the vertex along the arm lines, a 10 000 m arm cavity, 300 m
    depth, a 10 m cavern and the chiral two-tube layout (tube spacing 3.8 m, the positive arm of every
    interferometer in the inner tube). The depth, the tube spacing and the chiral layout are taken from a
    provisional ET layout. The P fraction of the incoming field is ``1/3``. The layout follows the public
    layout code.

``simplified_400m``
    A simplified geometry around the single inter-interferometer distance of 400 m of arXiv 2608.22401 (a faster
    medium, 6000 / 3500 m/s, 2500 kg/m^3; no tube offset; ``p = 0.3``). The paper gives one distance, but the
    layout needs two: the input-mass distance is ``d_itm = 65 m`` and the end-mass distance ``d_etm = 465 m`` is
    chosen so that the input-mass-end-mass pair on one arm line is 400 m apart (the pair across the vertex is
    then 436 m apart and the two end masses 465 m). This mapping is a provisional choice that is to be confirmed.

The arm cavity length is 10 000 m and the Rayleigh share is zero in both presets.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

#: Preset name -> configuration values (nested like :class:`~gwmock_newtonian_noise.twelve.config.TwelveTestMassConfig`,
#: with the P fraction ``p`` of the incoming field at the top level).
_PRESETS: dict[str, dict[str, Any]] = {
    "et_lf_triangle": {
        "medium": {"c_p": 5000.0, "c_s": 2500.0, "density": 2700.0},
        "geometry": {
            "d_itm": 64.12,
            "d_etm": 536.35,
            "cavity_length": 10_000.0,
            "tube_spacing": 3.8,
            "inner_arm": "positive",
            "depth": 300.0,
        },
        "cavern_radius": 10.0,
        "p": 1.0 / 3.0,
    },
    "simplified_400m": {
        "medium": {"c_p": 6000.0, "c_s": 3500.0, "density": 2500.0},
        "geometry": {
            "d_itm": 65.0,
            "d_etm": 465.0,
            "cavity_length": 10_000.0,
            "tube_spacing": 0.0,
            "inner_arm": "positive",
            "depth": 300.0,
        },
        "cavern_radius": 10.0,
        "p": 0.3,
    },
}


def list_presets() -> tuple[str, ...]:
    """Return the names of the provisional presets, sorted."""
    return tuple(sorted(_PRESETS))


def preset(name: str) -> dict[str, Any]:
    """Return the values of the preset ``name`` as a nested dict (a copy; safe to modify).

    The keys are ``medium``, ``geometry``, ``cavern_radius`` and ``p`` (the P fraction of the incoming field).
    The preset is provisional: see the module docstring.

    Args:
        name: One of :func:`list_presets`.

    Returns:
        The preset values.

    Raises:
        ValueError: If ``name`` is not a preset.
    """
    if not isinstance(name, str) or name not in _PRESETS:
        raise ValueError(f"unknown preset {name!r}; available presets: {', '.join(list_presets())}.")
    return deepcopy(_PRESETS[name])


__all__ = ["list_presets", "preset"]
