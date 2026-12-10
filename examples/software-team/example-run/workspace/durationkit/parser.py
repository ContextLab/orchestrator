"""Strict ISO 8601 duration text parsing."""

import re

from durationkit.duration import Duration
from durationkit.errors import DurationError

_PATTERN = re.compile(
    r"P(?:([0-9]+)Y)?(?:([0-9]+)M)?(?:([0-9]+)W)?(?:([0-9]+)D)?"
    r"(?:T(?:([0-9]+)H)?(?:([0-9]+)M)?(?:([0-9]+(?:[.,][0-9]+)?)S)?)?"
)


def parse_duration(text: str) -> Duration:
    """Parse an ISO 8601 duration string into a Duration.

    Raises DurationError for any invalid input.
    """
    if not isinstance(text, str):
        raise DurationError(f"invalid ISO 8601 duration '{text}'")
    message = f"invalid ISO 8601 duration '{text}'"
    match = _PATTERN.fullmatch(text)
    if match is None:
        raise DurationError(message)
    groups = match.groups()
    if all(g is None for g in groups):
        raise DurationError(message)
    if "T" in text and all(g is None for g in groups[4:]):
        raise DurationError(message)
    years, months, weeks, days, hours, minutes, seconds = groups
    try:
        return Duration(
            years=int(years) if years is not None else 0,
            months=int(months) if months is not None else 0,
            weeks=int(weeks) if weeks is not None else 0,
            days=int(days) if days is not None else 0,
            hours=int(hours) if hours is not None else 0,
            minutes=int(minutes) if minutes is not None else 0,
            seconds=float(seconds.replace(",", ".")) if seconds is not None else 0.0,
        )
    except (DurationError, ValueError, OverflowError):
        raise DurationError(message) from None
