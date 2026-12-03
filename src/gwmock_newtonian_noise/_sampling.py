"""Sample-count policy shared by every ``(duration, sampling_frequency)`` entry point."""

from __future__ import annotations

import math

#: Relative tolerance within which ``duration * sampling_frequency`` must be an integer.
SAMPLE_COUNT_RTOL = 1e-9


def sample_count(duration: float, sampling_frequency: float, label: str) -> int:
    """Return ``duration * sampling_frequency`` as a positive integer sample count.

    A non-integer product is refused rather than rounded: rounding each chunk
    separately makes consecutive chunks drift off the batch sample grid.

    Args:
        duration: Duration in seconds, must be positive.
        sampling_frequency: Sampling frequency in hertz.
        label: Name of the duration argument, used in error messages.

    Returns:
        The number of samples.

    Raises:
        ValueError: If ``duration`` is not positive, or the product is not a
            positive integer (within :data:`SAMPLE_COUNT_RTOL`), or is not finite.
    """
    if not duration > 0.0:
        raise ValueError(f"{label} must be greater than zero, got {duration}.")
    exact = duration * sampling_frequency
    if not math.isfinite(exact):
        raise ValueError(
            f"{label} * sampling_frequency must be a positive integer number of samples, "
            f"got {duration} * {sampling_frequency} = {exact}."
        )
    count = round(exact)
    if count < 1 or not math.isclose(exact, count, rel_tol=SAMPLE_COUNT_RTOL, abs_tol=SAMPLE_COUNT_RTOL):
        raise ValueError(
            f"{label} * sampling_frequency must be a positive integer number of samples, "
            f"got {duration} * {sampling_frequency} = {exact}."
        )
    return count
