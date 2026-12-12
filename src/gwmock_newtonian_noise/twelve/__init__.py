"""Twelve-test-mass Newtonian-noise model of ET-Δ: public API, per-corner covariance engines and normalisations.

Start with :class:`TwelveTestMassConfig` and :func:`compute_twelve_tm_covariance`; the ``newtonian_body12``
joint backend :class:`TwelveTestMassJointSimulator` draws correlated strain series from the same configuration,
as independent segments or, with ``synthesis="seamless"``, as one stationary series (:class:`SeamlessSynthesizer`);
the engines, the corner fields and the normalisations they use are exported as well.
"""

from __future__ import annotations

from gwmock_newtonian_noise.twelve.api import (
    compute_twelve_tm_covariance,
    load_twelve_result,
    p_equipartition,
    per_type_psd,
    save_twelve_result,
)
from gwmock_newtonian_noise.twelve.backend import TwelveTestMassJointSimulator
from gwmock_newtonian_noise.twelve.closed_form import closed_form_covariance
from gwmock_newtonian_noise.twelve.config import (
    Curve,
    FieldConfig,
    GeometryConfig,
    MediumConfig,
    NormalisationConfig,
    NumericsConfig,
    TwelveTestMassConfig,
    read_curve_csv,
)
from gwmock_newtonian_noise.twelve.corners import CornerField, apply_corner_fields, corner_arrays
from gwmock_newtonian_noise.twelve.covariance import (
    N_CORNERS,
    TwelveCornerCovariance,
    twelve_corner_covariance,
)
from gwmock_newtonian_noise.twelve.normalisation import normalise_channel_mean, normalise_test_mass
from gwmock_newtonian_noise.twelve.presets import list_presets, preset
from gwmock_newtonian_noise.twelve.synthesis import SeamlessSynthesizer

__all__ = [
    "N_CORNERS",
    "CornerField",
    "Curve",
    "FieldConfig",
    "GeometryConfig",
    "MediumConfig",
    "NormalisationConfig",
    "NumericsConfig",
    "SeamlessSynthesizer",
    "TwelveCornerCovariance",
    "TwelveTestMassConfig",
    "TwelveTestMassJointSimulator",
    "apply_corner_fields",
    "closed_form_covariance",
    "compute_twelve_tm_covariance",
    "corner_arrays",
    "list_presets",
    "load_twelve_result",
    "normalise_channel_mean",
    "normalise_test_mass",
    "p_equipartition",
    "per_type_psd",
    "preset",
    "read_curve_csv",
    "save_twelve_result",
    "twelve_corner_covariance",
]
