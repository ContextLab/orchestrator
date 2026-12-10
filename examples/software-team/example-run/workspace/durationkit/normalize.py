"""Upward carry of overflowing time fields."""

from durationkit.duration import Duration


def normalize(d: Duration) -> Duration:
    """Return a new Duration with seconds, minutes and hours carried upward.

    Whole minutes in seconds go into minutes, minutes >= 60 into hours and
    hours >= 24 into days. Years, months and weeks are unchanged; days are
    never converted to weeks or months. The input is not mutated.
    """
    seconds = d.seconds
    carry_minutes = int(seconds // 60)
    seconds -= 60 * carry_minutes
    if seconds < 0:  # guard against float rounding for huge values
        seconds = 0.0

    carry_hours, minutes = divmod(d.minutes + carry_minutes, 60)
    carry_days, hours = divmod(d.hours + carry_hours, 24)

    return Duration(
        years=d.years,
        months=d.months,
        weeks=d.weeks,
        days=d.days + carry_days,
        hours=hours,
        minutes=minutes,
        seconds=float(seconds),
    )
