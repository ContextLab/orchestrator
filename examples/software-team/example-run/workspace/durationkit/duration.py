"""The immutable Duration value type."""

from __future__ import annotations

import math
from dataclasses import dataclass

from durationkit.errors import DurationError
from durationkit.formatting import format_duration


@dataclass(frozen=True)
class Duration:
    years: int = 0
    months: int = 0
    weeks: int = 0
    days: int = 0
    hours: int = 0
    minutes: int = 0
    seconds: float = 0.0

    def __post_init__(self) -> None:
        seconds = self.seconds
        if isinstance(seconds, int) and not isinstance(seconds, bool):
            try:
                seconds = float(seconds)
            except OverflowError:
                raise DurationError(f"seconds value {seconds!r} is too large") from None
            object.__setattr__(self, "seconds", seconds)
        for name in ("years", "months", "weeks", "days", "hours", "minutes", "seconds"):
            value = getattr(self, name)
            if isinstance(value, float) and not math.isfinite(value):
                raise DurationError(f"{name} must be finite, got {value!r}")
            if value < 0:
                raise DurationError(f"{name} must not be negative, got {value!r}")

    def total_seconds(self) -> float:
        if self.years != 0 or self.months != 0:
            raise DurationError(
                "cannot compute total seconds of a duration with years or months"
            )
        return float(
            self.weeks * 604800
            + self.days * 86400
            + self.hours * 3600
            + self.minutes * 60
            + self.seconds
        )

    def __add__(self, other):
        if not isinstance(other, Duration):
            return NotImplemented
        return Duration(
            years=self.years + other.years,
            months=self.months + other.months,
            weeks=self.weeks + other.weeks,
            days=self.days + other.days,
            hours=self.hours + other.hours,
            minutes=self.minutes + other.minutes,
            seconds=self.seconds + other.seconds,
        )

    def __str__(self) -> str:
        return format_duration(self)
