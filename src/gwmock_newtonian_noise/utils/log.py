"""Utility functions for logging.

Besides :func:`setup_logger` for this package's own command line, the module holds :class:`ProgressLog`, which the
backends use to report a long computation (the covariance step) on their module logger, and
:func:`chunk_bounds`, which splits such a computation into the pieces it reports after. Both only emit records:
the package adds no handler anywhere (an application decides where the records go; see
:func:`share_logger_with`).
"""

from __future__ import annotations

import itertools
import logging
import math
import time
from pathlib import Path

from gwmock_newtonian_noise.version import __version__


def get_version_information() -> str:
    """Get the version information.

    Returns:
        Version information.

    """
    return __version__


def setup_logger(
    outdir: str = ".", label: str | None = None, log_level: str | int = "INFO", print_version: bool = False
) -> None:
    """Set up logging output: call at the start of the script to use.

    Args:
        outdir: Output directory for log file.
        label: Label for log file name. If None, no log file is created.
        log_level: Logging level as string or integer.
        print_version: Whether to print version information to the log.

    """
    if isinstance(log_level, str):
        try:
            level = getattr(logging, log_level.upper())
        except AttributeError as e:
            raise ValueError(f"log_level {log_level} not understood") from e
    else:
        level = int(log_level)

    logger = logging.getLogger("gwmock_newtonian_noise")
    logger.propagate = False
    logger.setLevel(level)

    if not any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in logger.handlers
    ):
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(
            logging.Formatter("%(asctime)s %(name)s %(levelname)-8s: %(message)s", datefmt="%H:%M")
        )
        stream_handler.setLevel(level)
        logger.addHandler(stream_handler)

    if not any(isinstance(h, logging.FileHandler) for h in logger.handlers) and label:
        outdir_path = Path(outdir)
        outdir_path.mkdir(parents=True, exist_ok=True)
        log_file = outdir_path / f"{label}.log"
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-8s: %(message)s", datefmt="%H:%M"))

        file_handler.setLevel(level)
        logger.addHandler(file_handler)

    for handler in logger.handlers:
        handler.setLevel(level)

    if print_version:
        version = get_version_information()
        logger.info("Running gwmock_newtonian_noise version: %s", version)


#: A step that has run for less than this many seconds logs no progress line, only its start and end lines.
PROGRESS_MIN_SECONDS = 2.0
#: Progress is reported in steps of this fraction of the total (at most one line per step).
PROGRESS_STEP = 0.1
#: Most pieces :func:`chunk_bounds` splits a computation into: one per progress step.
MAX_CHUNKS = 10
#: Fewest items of one piece: a call of the model costs about as much as one frequency, so pieces of at least
#: this many frequencies keep the cost of splitting below a few percent.
MIN_CHUNK_SIZE = 32


def _clock() -> float:
    """Return the time in seconds used for elapsed times (a module function so that tests can replace it)."""
    return time.perf_counter()


def chunk_bounds(total: int, *, max_chunks: int = MAX_CHUNKS, min_size: int = MIN_CHUNK_SIZE) -> list[tuple[int, int]]:
    """Return ``(start, stop)`` pairs that split ``range(total)`` into contiguous pieces of nearly equal size.

    There are at most ``max_chunks`` pieces and none has fewer than ``min_size`` items (except a single piece of a
    total below ``min_size``).

    Args:
        total: Number of items, non-negative.
        max_chunks: Most pieces, at least one.
        min_size: Fewest items per piece, at least one.

    Returns:
        The pieces in order; empty for ``total == 0``.

    Raises:
        ValueError: If an argument is out of range.
    """
    if total < 0 or max_chunks < 1 or min_size < 1:
        raise ValueError(f"need total >= 0, max_chunks >= 1 and min_size >= 1, got {total}, {max_chunks}, {min_size}.")
    if total == 0:
        return []
    count = max(1, min(max_chunks, total // min_size))
    edges = [round(index * total / count) for index in range(count + 1)]
    return list(itertools.pairwise(edges))


class ProgressLog:
    """Log the start, the progress and the end of a long computation of ``total`` items on ``logger``.

    Every line starts with ``label``. :meth:`start` logs the given description, :meth:`update` a line such as
    ``label: covariance 40 % (410/1024 frequencies, 12.3 s)`` each time another :data:`PROGRESS_STEP` of the total
    is done, and :meth:`finish` ``label: covariance done in 30.1 s``. No progress line is logged before the step
    has run for :data:`PROGRESS_MIN_SECONDS`, nor for the last item, so a short step logs only its start and end
    lines and a long one at most ``1 / PROGRESS_STEP - 1`` progress lines. A step is complete when the percentage
    shown, rounded to a whole number, reaches it. The percentage counts items, not time: when later items cost
    more, it runs ahead of the elapsed time. Records are at ``level`` (INFO) and carry the location of the caller
    of the reporter, not of this module.
    """

    def __init__(  # noqa: PLR0913 -- keyword-only description of the step.
        self,
        logger: logging.Logger,
        label: str,
        total: int,
        *,
        what: str = "covariance",
        unit: str = "frequencies",
        level: int = logging.INFO,
    ) -> None:
        """Prepare the reporter; nothing is logged before :meth:`start`.

        Args:
            logger: The logger of the module doing the computation.
            label: Prefix of every line, such as the backend name.
            total: Number of items of the computation, at least one.
            what: Name of the computation in the progress and end lines.
            unit: Name of the items in the progress lines.
            level: Logging level of every line.

        Raises:
            ValueError: If ``total`` is less than one.
        """
        if total < 1:
            raise ValueError(f"total must be at least 1, got {total}.")
        self._logger = logger
        self._label = label
        self._total = total
        self._what = what
        self._unit = unit
        self._level = level
        self._start = 0.0
        self._next_step = 1

    def start(self, description: str) -> None:
        """Log ``label: description`` and start the clock.

        Args:
            description: The start line after the label, such as the number of frequencies and their range.
        """
        self._start = _clock()
        self._next_step = 1
        self._logger.log(self._level, "%s: %s", self._label, description, stacklevel=2)

    def update(self, done: int) -> None:
        """Report that ``done`` items are finished; logs a line only when another progress step is complete.

        Args:
            done: Number of items finished so far.
        """
        elapsed = _clock() - self._start
        percent = round(100 * done / self._total)
        step = math.floor(percent / (100 * PROGRESS_STEP) + 1e-9)  # the step of the percentage shown
        if step < self._next_step or done >= self._total:
            return
        self._next_step = step + 1
        if elapsed < PROGRESS_MIN_SECONDS:
            return
        self._logger.log(
            self._level,
            "%s: %s %d %% (%d/%d %s, %.1f s)",
            self._label,
            self._what,
            percent,
            done,
            self._total,
            self._unit,
            elapsed,
            stacklevel=2,
        )

    def finish(self) -> float:
        """Log ``label: what done in T s`` and return the elapsed time ``T`` in seconds.

        Returns:
            Seconds since :meth:`start`.
        """
        elapsed = _clock() - self._start
        self._logger.log(self._level, "%s: %s done in %.1f s", self._label, self._what, elapsed, stacklevel=2)
        return elapsed


def share_logger_with(name: str, source_name: str) -> bool:
    """Give the logger ``name`` the level, handlers and propagation of ``source_name``, if it is unconfigured.

    An application that configures only its own logger (``source_name``) drops the records of this package; this
    makes them reach the same handlers at the same verbosity. A logger ``name`` that already has a handler or a
    level of its own is left alone, as is everything when ``source_name`` has no handler.

    Args:
        name: The logger to configure, such as ``"gwmock_newtonian_noise"``.
        source_name: The application's configured logger, such as ``"gwmock"``.

    Returns:
        Whether ``name`` was configured.
    """
    target = logging.getLogger(name)
    source = logging.getLogger(source_name)
    if target.handlers or target.level != logging.NOTSET or not source.handlers:
        return False
    target.setLevel(source.level)
    target.propagate = source.propagate
    target.handlers = list(source.handlers)
    return True
