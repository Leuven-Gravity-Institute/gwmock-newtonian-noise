"""Top-level package for gwmock_newtonian_noise."""

from __future__ import annotations

from gwmock_newtonian_noise.adapter import StrainOnlyAdapter
from gwmock_newtonian_noise.config import NewtonianScaffoldConfig
from gwmock_newtonian_noise.covariance import analytic_covariance, equicorrelation_matrix
from gwmock_newtonian_noise.joint import NewtonianJointSimulator
from gwmock_newtonian_noise.provenance import (
    JOINT_PROVENANCE_SCHEMA_VERSION,
    PROVENANCE_SCHEMA_VERSION,
    TWELVE_PROVENANCE_SCHEMA_VERSION,
    JointRealizationProvenance,
    RealizationProvenance,
)
from gwmock_newtonian_noise.rng import RNG_BIT_GENERATOR, create_generator
from gwmock_newtonian_noise.simulator import BACKEND_NAME, NewtonianScaffoldSimulator
from gwmock_newtonian_noise.twelve import (
    TwelveCornerCovariance,
    TwelveTestMassConfig,
    TwelveTestMassJointSimulator,
    compute_twelve_tm_covariance,
    list_presets,
    load_twelve_result,
    p_equipartition,
    per_type_psd,
    save_twelve_result,
)
from gwmock_newtonian_noise.version import __version__

__all__ = [
    "BACKEND_NAME",
    "JOINT_PROVENANCE_SCHEMA_VERSION",
    "PROVENANCE_SCHEMA_VERSION",
    "RNG_BIT_GENERATOR",
    "TWELVE_PROVENANCE_SCHEMA_VERSION",
    "JointRealizationProvenance",
    "NewtonianJointSimulator",
    "NewtonianScaffoldConfig",
    "NewtonianScaffoldSimulator",
    "RealizationProvenance",
    "StrainOnlyAdapter",
    "TwelveCornerCovariance",
    "TwelveTestMassConfig",
    "TwelveTestMassJointSimulator",
    "__version__",
    "analytic_covariance",
    "compute_twelve_tm_covariance",
    "create_generator",
    "equicorrelation_matrix",
    "list_presets",
    "load_twelve_result",
    "p_equipartition",
    "per_type_psd",
    "save_twelve_result",
]
