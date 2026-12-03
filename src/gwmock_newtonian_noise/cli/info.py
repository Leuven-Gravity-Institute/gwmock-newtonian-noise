# ruff: noqa PL0415
"""Info command module."""

from __future__ import annotations

import re
from importlib.metadata import EntryPoint, entry_points

import typer

#: Entry-point group in which joint strain+witness backends register.
JOINT_BACKENDS_GROUP = "gwmock_noise.joint_backends"
#: Normalised distribution name of this package.
_DISTRIBUTION = "gwmock-newtonian-noise"


def _normalise(name: str) -> str:
    """Return a distribution name in PEP 503 normalised form."""
    return re.sub(r"[-_.]+", "-", name).lower()


def own_backends() -> list[EntryPoint]:
    """Return the joint-backend entry points provided by this package, sorted by name."""
    own = [
        ep
        for ep in entry_points(group=JOINT_BACKENDS_GROUP)
        if ep.dist is not None and _normalise(ep.dist.name) == _DISTRIBUTION
    ]
    return sorted(own, key=lambda ep: ep.name)


def _backend_status(entry_point: EntryPoint) -> str:
    """Return ``ok`` if the entry point imports, otherwise ``ErrorClass: message``."""
    try:
        entry_point.load()
    except Exception as error:  # noqa: BLE001 -- the info command must never crash on a broken backend.
        return f"{type(error).__name__}: {error}"
    return "ok"


def info_command() -> None:
    """Print package version and the joint backends this package registers."""
    from logging import getLogger

    from gwmock_noise import available_joint_backend_names

    from gwmock_newtonian_noise import __version__

    logger = getLogger("gwmock_newtonian_noise")

    typer.echo(f"gwmock_newtonian_noise {__version__}")
    backends = available_joint_backend_names()
    typer.echo(f"{JOINT_BACKENDS_GROUP} discovered: {', '.join(backends) or '(none)'}")
    own = own_backends()
    if own:
        typer.echo("Backends of this package (name, target, import status):")
    for entry_point in own:
        typer.echo(f"  {entry_point.name}  {entry_point.value}  {_backend_status(entry_point)}")
    if not own:
        typer.echo("(no joint backends of gwmock-newtonian-noise found in the entry-point metadata)")

    logger.info("Executed info_command; %d joint backend(s) discovered, %d from this package", len(backends), len(own))
