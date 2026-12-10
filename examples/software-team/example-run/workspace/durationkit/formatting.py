"""Canonical ISO 8601 rendering of durations.

This module is duck-typed: it only reads the attributes ``years``, ``months``,
``weeks``, ``days``, ``hours``, ``minutes`` and ``seconds`` and therefore does
not import ``Duration`` (which avoids an import cycle).
"""

from decimal import Decimal
import math


def format_number(x: float) -> str:
    """Render a number as a plain decimal string.

    Never uses exponent notation, always uses '.' as the separator, and has
    no trailing zeros and no trailing '.0' (1.5 -> '1.5', 2.0 -> '2').
    """
    if isinstance(x, float) and not math.isfinite(x):
        raise ValueError(f"cannot format non-finite number {x!r}")
    if x == 0:
        return "0"
    text = format(Decimal(repr(x)), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def format_duration(d) -> str:
    """Return the canonical ISO 8601 string for ``d``."""
    date_part = ""
    for value, designator in (
        (d.years, "Y"),
        (d.months, "M"),
        (d.weeks, "W"),
        (d.days, "D"),
    ):
        if value:
            date_part += f"{value}{designator}"

    time_part = ""
    if d.hours:
        time_part += f"{d.hours}H"
    if d.minutes:
        time_part += f"{d.minutes}M"
    if d.seconds:
        time_part += f"{format_number(d.seconds)}S"

    if not date_part and not time_part:
        return "PT0S"
    if time_part:
        return f"P{date_part}T{time_part}"
    return f"P{date_part}"
