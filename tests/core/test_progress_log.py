"""Tests of the progress reporter, the chunking helper and the logger sharing of ``utils.log``."""

from __future__ import annotations

import itertools
import logging

import pytest

from gwmock_newtonian_noise.utils import log as log_module
from gwmock_newtonian_noise.utils.log import (
    MAX_CHUNKS,
    MIN_CHUNK_SIZE,
    PROGRESS_MIN_SECONDS,
    ProgressLog,
    chunk_bounds,
    share_logger_with,
)

pytestmark = pytest.mark.unit

LOGGER = "gwmock_newtonian_noise.tests.progress"


@pytest.fixture
def clock(monkeypatch) -> list[float]:
    """Replace the reporter's clock by a list whose last value is the current time."""
    now = [0.0]
    monkeypatch.setattr(log_module, "_clock", lambda: now[-1])
    return now


class TestChunkBounds:
    """Contiguous pieces of nearly equal size, at most ``max_chunks``, none below ``min_size``."""

    @pytest.mark.parametrize("total", [1, 5, MIN_CHUNK_SIZE, 2 * MIN_CHUNK_SIZE + 1, 319, 320, 1023, 131_072])
    def test_cover_the_range_in_order(self, total: int) -> None:
        """The pieces tile ``range(total)`` and respect both limits."""
        bounds = chunk_bounds(total)
        assert bounds[0][0] == 0
        assert bounds[-1][1] == total
        assert all(stop == start for (_, stop), (start, _) in itertools.pairwise(bounds))
        assert len(bounds) <= MAX_CHUNKS
        sizes = [stop - start for start, stop in bounds]
        assert len(bounds) == 1 or min(sizes) >= MIN_CHUNK_SIZE
        assert max(sizes) - min(sizes) <= 1

    def test_counts(self) -> None:
        """Ten pieces for a large total, fewer when pieces would be too small, none for zero."""
        assert len(chunk_bounds(10_000)) == MAX_CHUNKS
        assert len(chunk_bounds(3 * MIN_CHUNK_SIZE)) == 3
        assert chunk_bounds(0) == []
        assert chunk_bounds(7, max_chunks=3, min_size=1) == [(0, 2), (2, 5), (5, 7)]

    @pytest.mark.parametrize(("total", "max_chunks", "min_size"), [(-1, 10, 1), (5, 0, 1), (5, 1, 0)])
    def test_invalid_arguments_raise(self, total: int, max_chunks: int, min_size: int) -> None:
        """Out-of-range arguments raise ``ValueError``."""
        with pytest.raises(ValueError, match="need total"):
            chunk_bounds(total, max_chunks=max_chunks, min_size=min_size)


class TestProgressLog:
    """Start, at most one line per 10 % after the first two seconds, and the total time."""

    def test_long_step(self, caplog, clock) -> None:
        """One line per 10 % step with percent, count and elapsed time; never one for the last item."""
        caplog.set_level(logging.INFO, logger=LOGGER)
        progress = ProgressLog(logging.getLogger(LOGGER), "backend", 100)
        progress.start("covariance at 100 frequencies")
        for done in range(1, 101):
            clock.append(float(done))
            progress.update(done)
        assert progress.finish() == pytest.approx(100.0)
        messages = [record.getMessage() for record in caplog.records]
        assert messages[0] == "backend: covariance at 100 frequencies"
        assert messages[1] == "backend: covariance 10 % (10/100 frequencies, 10.0 s)"
        assert messages[-2] == "backend: covariance 90 % (90/100 frequencies, 90.0 s)"
        assert messages[-1] == "backend: covariance done in 100.0 s"
        assert len(messages) == 11
        assert all(record.levelno == logging.INFO and record.name == LOGGER for record in caplog.records)

    def test_short_step_logs_start_and_end_only(self, caplog, clock) -> None:
        """Below the two-second threshold no progress line is logged."""
        caplog.set_level(logging.INFO, logger=LOGGER)
        progress = ProgressLog(logging.getLogger(LOGGER), "backend", 10, what="joint covariance")
        progress.start("start")
        for done in range(1, 11):
            clock.append(0.1 * done)
            progress.update(done)
        progress.finish()
        assert [record.getMessage() for record in caplog.records] == [
            "backend: start",
            "backend: joint covariance done in 1.0 s",
        ]

    def test_steps_skipped_before_the_threshold_are_not_logged_later(self, caplog, clock) -> None:
        """A step completed in the first two seconds is not reported afterwards; big jumps give one line."""
        caplog.set_level(logging.INFO, logger=LOGGER)
        progress = ProgressLog(logging.getLogger(LOGGER), "b", 10, unit="items")
        progress.start("s")
        clock.append(PROGRESS_MIN_SECONDS / 2)
        progress.update(3)
        clock.append(PROGRESS_MIN_SECONDS)
        progress.update(3)  # same step again: nothing
        progress.update(7)
        progress.update(9)
        assert [record.getMessage() for record in caplog.records][1:] == [
            "b: covariance 70 % (7/10 items, 2.0 s)",
            "b: covariance 90 % (9/10 items, 2.0 s)",
        ]

    def test_total_must_be_positive(self) -> None:
        """An empty computation has nothing to report."""
        with pytest.raises(ValueError, match="total must be at least 1"):
            ProgressLog(logging.getLogger(LOGGER), "b", 0)


@pytest.mark.usefixtures("fresh_loggers")
class TestShareLoggerWith:
    """An unconfigured logger takes the configured one's level, handlers and propagation; others are untouched."""

    def test_unconfigured_logger_is_shared(self) -> None:
        """Level, handler list (a copy) and propagation are copied."""
        source = logging.getLogger("gwmock")
        handler = logging.NullHandler()
        source.addHandler(handler)
        source.setLevel(logging.DEBUG)
        source.propagate = False
        assert share_logger_with("gwmock_newtonian_noise", "gwmock") is True
        target = logging.getLogger("gwmock_newtonian_noise")
        assert target.handlers == [handler]
        assert target.handlers is not source.handlers
        assert target.level == logging.DEBUG
        assert target.propagate is False

    @pytest.mark.parametrize("configure", ["handler", "level"])
    def test_configured_logger_is_left_alone(self, configure: str) -> None:
        """A handler or a level of its own marks the target as configured."""
        source = logging.getLogger("gwmock")
        source.addHandler(logging.NullHandler())
        source.setLevel(logging.DEBUG)
        target = logging.getLogger("gwmock_newtonian_noise")
        own = logging.NullHandler()
        if configure == "handler":
            target.addHandler(own)
        else:
            target.setLevel(logging.WARNING)
        assert share_logger_with("gwmock_newtonian_noise", "gwmock") is False
        assert target.handlers == ([own] if configure == "handler" else [])
        assert target.level == (logging.NOTSET if configure == "handler" else logging.WARNING)
        assert target.propagate is True

    def test_source_without_handler_changes_nothing(self) -> None:
        """Without a configured application logger there is nothing to share."""
        assert share_logger_with("gwmock_newtonian_noise", "gwmock") is False
        target = logging.getLogger("gwmock_newtonian_noise")
        assert target.handlers == []
        assert target.level == logging.NOTSET


class TestProgressLogDetails:
    """The step follows the percentage shown, and records point at the caller."""

    def test_rounded_percentage_completes_the_step(self, caplog, clock) -> None:
        """89.99 % is shown as 90 % and counts as the 90 % step."""
        caplog.set_level(logging.INFO, logger=LOGGER)
        progress = ProgressLog(logging.getLogger(LOGGER), "b", 10_000)
        progress.start("s")
        clock.append(PROGRESS_MIN_SECONDS)
        progress.update(8_999)
        assert caplog.records[-1].getMessage() == "b: covariance 90 % (8999/10000 frequencies, 2.0 s)"

    def test_records_carry_the_callers_location(self, caplog, clock) -> None:
        """Start, progress and end records name this file, not the logging helper."""
        caplog.set_level(logging.INFO, logger=LOGGER)
        progress = ProgressLog(logging.getLogger(LOGGER), "b", 10)
        progress.start("s")
        clock.append(PROGRESS_MIN_SECONDS)
        progress.update(5)
        progress.finish()
        assert len(caplog.records) == 3
        assert all(record.pathname == __file__ for record in caplog.records)
