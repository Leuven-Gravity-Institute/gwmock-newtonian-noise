"""YAML-friendly configuration of the twelve-test-mass covariance.

One :class:`TwelveTestMassConfig` holds everything a run needs: the medium, the layout, the cavern, the field of
every corner, the numerical engine and an optional normalisation. All values are plain numbers, strings and
lists, so a configuration round-trips through YAML (:meth:`~TwelveTestMassConfig.to_yaml`,
:meth:`~TwelveTestMassConfig.from_yaml`). Spectra and targets are either a constant or a :class:`Curve`: a table of
frequencies and values given inline or read once from a two-column CSV file (``{path: ...}``) when the
configuration is validated; the file is never fetched again and the table is stored in the configuration, which
therefore stays self-contained.

There are no site defaults. Either every site parameter is given, or ``preset="..."`` names a provisional
preset (:mod:`gwmock_newtonian_noise.twelve.presets`) whose values fill what is missing; values given explicitly
override the preset. The resolved configuration is complete, and its :attr:`~TwelveTestMassConfig.config_hash`
(SHA-256 of the canonical JSON of the validated values) identifies it.

The corners of the triangle either share one :class:`FieldConfig` (``field: {...}``) or have one each
(``field: [{...}, {...}, {...}]``, exactly three).
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from gwmock_newtonian_noise.detector.twelve import InnerArm, TwelveMassLayout
from gwmock_newtonian_noise.families.response import CavityModel
from gwmock_newtonian_noise.seismic.medium import ElasticHalfSpace
from gwmock_newtonian_noise.twelve.corners import CornerField
from gwmock_newtonian_noise.twelve.normalisation import interpolate_target
from gwmock_newtonian_noise.twelve.presets import preset

#: Engines of the covariance: the incidence-angle quadrature, the direction grid and the full-space closed form.
Engine = Literal["quadrature", "grid", "closed_form"]

#: Normalisation modes (see :mod:`gwmock_newtonian_noise.twelve.normalisation`).
NormalisationMode = Literal["none", "test_mass", "channel_mean"]

#: Number of corners (and of per-corner fields).
_N_CORNERS = 3


def _not_bool(value: Any) -> Any:
    """Reject a boolean: YAML's ``yes`` / ``true`` must not silently become the number 1."""
    if isinstance(value, bool):
        raise ValueError("a number is required, not a boolean.")  # noqa: TRY004 -- pydantic turns only ValueError into a validation error.
    return value


#: A real number (a boolean is rejected; integers and numeric strings such as ``1e-18`` are accepted).
Real = Annotated[float, BeforeValidator(_not_bool)]

#: An integer count (a boolean is rejected).
Count = Annotated[int, BeforeValidator(_not_bool)]


def read_curve_csv(path: str | Path, base_dir: str | Path | None = None) -> tuple[list[float], list[float]]:
    """Read a two-column CSV file ``frequency, value`` and return the two columns.

    Blank lines and lines starting with ``#`` are skipped, and so is one non-numeric header row.

    Args:
        path: The CSV file; relative paths are resolved against ``base_dir`` (default: the working directory).
        base_dir: Directory that relative paths refer to.

    Returns:
        The frequencies and the values.

    Raises:
        ValueError: If the file is missing, a row does not have two numeric columns, or it is empty.
    """
    file = Path(path)
    if not file.is_absolute() and base_dir is not None:
        file = Path(base_dir) / file
    if not file.is_file():
        raise ValueError(f"curve file {str(file)!r} does not exist.")
    frequencies: list[float] = []
    values: list[float] = []
    with file.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        first = True
        for row in reader:
            if not row or row[0].lstrip().startswith("#"):
                continue
            try:
                if len(row) != 2:  # noqa: PLR2004 -- two columns.
                    raise ValueError
                frequency, value = float(row[0]), float(row[1])
            except ValueError:
                if first and len(row) == 2:  # noqa: PLR2004 -- a two-column header row.
                    first = False
                    continue
                raise ValueError(
                    f"{str(file)!r}, line {reader.line_num}: expected two numeric columns, got {row!r}."
                ) from None
            first = False
            frequencies.append(frequency)
            values.append(value)
    if not frequencies:
        raise ValueError(f"curve file {str(file)!r} has no data rows.")
    return frequencies, values


class Curve(BaseModel):
    """A tabulated curve ``value(frequency)``, interpolated linearly in ``log f``-``log value``.

    Give it inline (``{frequencies: [...], values: [...]}``) or as ``{path: file.csv}``, a two-column CSV
    ``frequency, value`` read once at validation (relative paths refer to the YAML file's directory when read by
    :meth:`TwelveTestMassConfig.from_yaml_file`, else to the working directory). The table is stored, not the path.

    Attributes:
        frequencies: Strictly increasing, positive frequencies in hertz (at least two).
        values: Positive values of the same length.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    frequencies: tuple[Real, ...]
    values: tuple[Real, ...]

    @model_validator(mode="before")
    @classmethod
    def _read_inputs(cls, data: Any, info: ValidationInfo) -> Any:
        """Read a ``path`` and turn NumPy arrays into lists."""
        if not isinstance(data, Mapping):
            return data
        if "path" in data:
            if set(data) != {"path"}:
                raise ValueError("a curve is given either by 'path' or by 'frequencies' and 'values', not both.")
            base_dir = info.context.get("base_dir") if isinstance(info.context, Mapping) else None
            frequencies, values = read_curve_csv(data["path"], base_dir)
            return {"frequencies": frequencies, "values": values}
        return {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in data.items()}

    @model_validator(mode="after")
    def _check_table(self) -> Self:
        """Require a finite, positive, strictly increasing table of at least two points."""
        if len(self.frequencies) != len(self.values) or len(self.frequencies) < 2:  # noqa: PLR2004 -- two points.
            raise ValueError("frequencies and values must have the same length, at least two.")
        grid, values = np.array(self.frequencies), np.array(self.values)
        if not (np.all(np.isfinite(grid)) and np.all(np.isfinite(values)) and np.all(grid > 0) and np.all(values > 0)):
            raise ValueError("frequencies and values must be finite and positive.")
        if np.any(np.diff(grid) <= 0):
            raise ValueError("frequencies must be strictly increasing.")
        return self

    @classmethod
    def from_arrays(cls, frequencies: NDArray[np.floating] | list[float], values: NDArray[np.floating] | list[float]):
        """Return the curve of two arrays ``(frequencies, values)``."""
        return cls(
            frequencies=np.asarray(frequencies, dtype=float).tolist(), values=np.asarray(values, dtype=float).tolist()
        )

    def evaluate(self, frequencies: NDArray[np.float64], label: str = "curve") -> NDArray[np.float64]:
        """Return the curve at ``frequencies``; frequencies outside the table raise ``ValueError``."""
        return interpolate_target(self.as_target(), frequencies, label)

    def as_target(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(frequencies, values)`` as arrays, the form the normalisations take."""
        return np.array(self.frequencies), np.array(self.values)


def _in_range(value: float | Curve, name: str, *, low: float, high: float | None, high_open: bool = False) -> None:
    """Raise ``ValueError`` unless a constant or every value of a curve lies in ``[low, high]`` (``high`` may be open)."""
    numbers = value.values if isinstance(value, Curve) else (value,)
    too_high = False if high is None else any(v >= high if high_open else v > high for v in numbers)
    if not all(np.isfinite(v) for v in numbers) or any(v < low for v in numbers) or too_high:
        upper = "" if high is None else f" and {'below' if high_open else 'at most'} {high}"
        raise ValueError(f"{name} must be finite, at least {low}{upper}.")


class MediumConfig(BaseModel):
    """The homogeneous half-space (all required; there is no default medium).

    Attributes:
        c_p: P-wave speed in m/s.
        c_s: S-wave speed in m/s, below ``c_p``.
        density: Mass density in kg/m^3.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    c_p: Real
    c_s: Real
    density: Real

    @model_validator(mode="after")
    def _check_medium(self) -> Self:
        """Require finite values, then let the medium class validate the speed order."""
        if not all(np.isfinite(v) for v in (self.c_p, self.c_s, self.density)):
            raise ValueError("c_p, c_s and density must be finite.")
        self.to_medium()
        return self

    def to_medium(self) -> ElasticHalfSpace:
        """Return the :class:`~gwmock_newtonian_noise.seismic.medium.ElasticHalfSpace`."""
        return ElasticHalfSpace(p_wave_speed=self.c_p, s_wave_speed=self.c_s, density=self.density)


class GeometryConfig(BaseModel):
    """The 12-mass layout (see :class:`~gwmock_newtonian_noise.detector.twelve.TwelveMassLayout`).

    Attributes:
        d_itm: Distance of every input mass from its vertex along the arm line in metres.
        d_etm: Distance of every end mass from its far vertex along the arm line in metres.
        cavity_length: Arm cavity length in metres.
        tube_spacing: Distance between the two beam tubes of one tunnel in metres.
        inner_arm: Which arm of every interferometer uses the inner tube (``"positive"`` or ``"negative"``).
        depth: Depth of every mass below the surface in metres.
        orientation: Rotation of the triangle in the horizontal plane in radians (default 0).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    d_itm: Real
    d_etm: Real
    cavity_length: Real
    tube_spacing: Real
    inner_arm: InnerArm
    depth: Real
    orientation: Real = 0.0

    @model_validator(mode="after")
    def _check_layout(self) -> Self:
        """Let the layout class validate the values."""
        self.to_layout()
        return self

    def to_layout(self) -> TwelveMassLayout:
        """Return the :class:`~gwmock_newtonian_noise.detector.twelve.TwelveMassLayout`."""
        return TwelveMassLayout(**self.model_dump())


class FieldConfig(BaseModel):
    """The seismic field of one corner (see :class:`~gwmock_newtonian_noise.twelve.corners.CornerField`).

    Attributes:
        spectrum: One-axis PSD ``S(f)`` of the incoming body-wave field in m^2/Hz: a constant or a :class:`Curve`.
            Always required: no preset carries a spectrum.
        p: P fraction of ``spectrum`` in ``[0, 1]`` (constant or curve). A preset supplies it if omitted.
        rayleigh_share: Fraction of the horizontal PSD at the mass depth carried by an independent Rayleigh
            field, in ``[0, 1)`` (constant or curve); 0 means no Rayleigh field.
        level_factor: Overall factor ``1 / kappa^2`` on the level (``>= 0``; 1 for no mitigation).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    spectrum: Real | Curve
    p: Real | Curve
    rayleigh_share: Real | Curve = 0.0
    level_factor: Real = 1.0

    @field_validator("spectrum")
    @classmethod
    def _check_spectrum(cls, value: float | Curve) -> float | Curve:
        """Require a non-negative spectrum."""
        _in_range(value, "spectrum", low=0.0, high=None)
        return value

    @field_validator("p")
    @classmethod
    def _check_p(cls, value: float | Curve) -> float | Curve:
        """Require ``0 <= p <= 1``."""
        _in_range(value, "p", low=0.0, high=1.0)
        return value

    @field_validator("rayleigh_share")
    @classmethod
    def _check_share(cls, value: float | Curve) -> float | Curve:
        """Require ``0 <= share < 1``."""
        _in_range(value, "rayleigh_share", low=0.0, high=1.0, high_open=True)
        return value

    @field_validator("level_factor")
    @classmethod
    def _check_factor(cls, value: float) -> float:
        """Require a non-negative level factor."""
        _in_range(value, "level_factor", low=0.0, high=None)
        return value

    @property
    def has_rayleigh(self) -> bool:
        """Return whether the Rayleigh share is positive anywhere."""
        share = self.rayleigh_share
        return max(share.values) > 0.0 if isinstance(share, Curve) else share > 0.0

    def to_corner_field(self) -> CornerField:
        """Return the :class:`~gwmock_newtonian_noise.twelve.corners.CornerField`."""

        def function(value: float | Curve, label: str):
            if isinstance(value, Curve):
                return lambda frequencies: value.evaluate(frequencies, label)
            return value

        return CornerField(
            spectrum=function(self.spectrum, "spectrum"),
            p=function(self.p, "p"),
            rayleigh_share=function(self.rayleigh_share, "rayleigh_share"),
            level_factor=self.level_factor,
        )


class NumericsConfig(BaseModel):
    """The numerical engine and its options (each option belongs to one engine).

    Attributes:
        engine: ``"quadrature"`` (default; incidence-angle quadrature with automatic node count), ``"grid"``
            (2-D direction grid, a cross-check) or ``"closed_form"`` (full-space closed form, no free surface and
            no Rayleigh field).
        tolerance: Quadrature only: relative tolerance of the node-count control.
        n_theta: Quadrature only: fixed node count per sub-interval instead of the automatic one.
        n_polar: Grid only: number of ``cos(theta)`` cells.
        n_azimuth: Grid only: number of azimuth cells (even).
        rayleigh_n_azimuth: Azimuth nodes of the Rayleigh field when a corner has a positive Rayleigh share.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    engine: Engine = "quadrature"
    tolerance: Real | None = Field(default=None, gt=0.0)
    n_theta: Count | None = Field(default=None, gt=0)
    n_polar: Count | None = Field(default=None, gt=0)
    n_azimuth: Count | None = Field(default=None, gt=0)
    rayleigh_n_azimuth: Count = Field(default=64, ge=4)

    @model_validator(mode="after")
    def _options_match_engine(self) -> Self:
        """Reject an option that belongs to another engine."""
        belongs = {"tolerance": "quadrature", "n_theta": "quadrature", "n_polar": "grid", "n_azimuth": "grid"}
        for option, engine in belongs.items():
            if getattr(self, option) is not None and self.engine != engine:
                raise ValueError(f"{option} belongs to engine={engine!r}, not to {self.engine!r}.")
        return self


class NormalisationConfig(BaseModel):
    """An optional rescaling of the level to a target (see :mod:`gwmock_newtonian_noise.twelve.normalisation`).

    Attributes:
        mode: ``"none"`` (default), ``"test_mass"`` (single-mass strain-equivalent PSD of every corner equals the
            target) or ``"channel_mean"`` (mean channel PSD equals the target).
        target: The target curve in 1/Hz: one :class:`Curve`, or for ``test_mass`` also one curve per corner (a list
            of three). Required unless ``mode`` is ``"none"``.
        provenance: Where the target comes from (required unless ``mode`` is ``"none"``; stored in the metadata).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: NormalisationMode = "none"
    target: Curve | tuple[Curve, Curve, Curve] | None = None
    provenance: str | None = None

    @model_validator(mode="after")
    def _check_mode(self) -> Self:
        """Require a target and its provenance exactly when a normalisation is requested."""
        if self.mode == "none":
            if self.target is not None or self.provenance is not None:
                raise ValueError("target and provenance are only used with a normalisation mode.")
            return self
        if self.target is None or not self.provenance:
            raise ValueError(f"normalisation mode {self.mode!r} needs a target and a non-empty provenance.")
        if self.mode == "channel_mean" and not isinstance(self.target, Curve):
            raise ValueError("channel_mean takes one target curve.")
        return self


def _merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``base`` updated by ``override``, merging nested mappings (override wins)."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


class TwelveTestMassConfig(BaseModel):
    """Configuration of one twelve-test-mass covariance run.

    Site parameters (``medium``, ``geometry``, ``cavern_radius`` and the ``p`` of the field) are required unless
    ``preset`` names a provisional preset that supplies them; explicit values override the preset. The
    ``spectrum`` of the field is always required.

    Attributes:
        preset: Name of a provisional preset (:func:`~gwmock_newtonian_noise.twelve.presets.list_presets`) or
            ``None``. Using a preset warns and marks the result provisional.
        medium: The half-space.
        geometry: The 12-mass layout.
        cavern_radius: Radius in metres of the cavern around every mass, or ``None`` for no cavern.
        field: One :class:`FieldConfig` shared by the three corners, or a list of exactly three (one per corner).
        numerics: The engine and its options (default: quadrature).
        normalisation: Optional rescaling to a target (default: none).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    preset: str | None = None
    medium: MediumConfig
    geometry: GeometryConfig
    cavern_radius: Real | None
    field: FieldConfig | tuple[FieldConfig, FieldConfig, FieldConfig]
    numerics: NumericsConfig = Field(default_factory=NumericsConfig)
    normalisation: NormalisationConfig = Field(default_factory=NormalisationConfig)

    @model_validator(mode="before")
    @classmethod
    def _fill_from_preset(cls, data: Any) -> Any:
        """Fill the site parameters missing from ``data`` from the named preset."""
        if not isinstance(data, Mapping) or data.get("preset") is None:
            return data
        values = preset(data["preset"])
        p = values.pop("p")
        merged = _merge(values, data)
        field = merged.get("field")
        if isinstance(field, Mapping):
            merged["field"] = {"p": p, **field}
        elif isinstance(field, list | tuple):
            merged["field"] = [{"p": p, **entry} if isinstance(entry, Mapping) else entry for entry in field]
        return merged

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        """Check the cavern against the depth and the Rayleigh field against the engine."""
        if self.cavern_radius is not None:
            self.to_cavity()
            if self.cavern_radius >= self.geometry.depth:
                raise ValueError("cavern_radius must be smaller than the depth of the masses.")
        if self.has_rayleigh and self.numerics.engine == "closed_form":
            raise ValueError("engine='closed_form' has no Rayleigh field: set rayleigh_share to 0.")
        return self

    @property
    def fields(self) -> tuple[FieldConfig, FieldConfig, FieldConfig]:
        """Return the field of each corner (the shared one three times)."""
        if isinstance(self.field, FieldConfig):
            return (self.field,) * _N_CORNERS
        return self.field

    @property
    def has_rayleigh(self) -> bool:
        """Return whether any corner has a positive Rayleigh share."""
        return any(field.has_rayleigh for field in self.fields)

    def to_cavity(self) -> CavityModel | None:
        """Return the cavern model, or ``None`` if there is no cavern."""
        return None if self.cavern_radius is None else CavityModel(radius=self.cavern_radius)

    @property
    def config_hash(self) -> str:
        """Return the SHA-256 of the canonical JSON (sorted keys) of the validated configuration.

        The hash identifies the configuration as written, not the result: a shared field and three identical
        per-corner fields, or a preset and the same values written out, have different hashes although they
        give the same covariance.
        """
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(canonical.encode()).hexdigest()

    def to_yaml(self) -> str:
        """Return the resolved configuration as YAML (complete: it does not depend on a preset's values)."""
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=True)

    @classmethod
    def from_yaml(cls, text: str, *, base_dir: str | Path | None = None) -> Self:
        """Return the configuration of a YAML document.

        Args:
            text: The YAML text.
            base_dir: Directory that relative curve files refer to (default: the working directory).

        Returns:
            The validated configuration.

        Raises:
            TypeError: If the document is not a mapping.
            ValueError: If the configuration is invalid (a ``pydantic.ValidationError``).
        """
        data = yaml.safe_load(text)
        if not isinstance(data, dict):
            raise TypeError("the YAML document must be a mapping.")
        return cls.model_validate(data, context={"base_dir": None if base_dir is None else str(base_dir)})

    @classmethod
    def from_yaml_file(cls, path: str | Path) -> Self:
        """Return the configuration of a YAML file; relative curve files refer to the file's directory."""
        file = Path(path)
        return cls.from_yaml(file.read_text(encoding="utf-8"), base_dir=file.parent)


__all__ = [
    "Curve",
    "FieldConfig",
    "GeometryConfig",
    "MediumConfig",
    "NormalisationConfig",
    "NumericsConfig",
    "TwelveTestMassConfig",
    "read_curve_csv",
]
