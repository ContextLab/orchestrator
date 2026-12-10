"""Descriptive statistics for plain Python lists of numbers.

SYNTHETIC DEMO CODE: this module contains deliberately seeded bugs (see ../../SEEDED_BUGS.md).
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def _require_data(xs: Sequence[float], minimum: int = 1) -> list[float]:
    """Return ``xs`` as a list of floats, raising ValueError if it has fewer than ``minimum`` items."""
    values = [float(x) for x in xs]
    if len(values) < minimum:
        raise ValueError(f"need at least {minimum} value(s), got {len(values)}")
    for v in values:
        if math.isnan(v):
            raise ValueError("NaN values are not allowed")
    return values


def mean(xs: Sequence[float]) -> float:
    """Arithmetic mean."""
    values = _require_data(xs)
    return sum(values) / len(values)


def median(xs: Sequence[float]) -> float:
    """Middle value; for an even number of values, the mean of the two middle values."""
    values = sorted(_require_data(xs))
    n = len(values)
    mid = n // 2
    if n % 2 == 1:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2


def variance(xs: Sequence[float], sample: bool = True) -> float:
    """Variance. ``sample=True`` uses Bessel's correction (divide by n - 1), else divide by n."""
    values = _require_data(xs, minimum=2 if sample else 1)
    m = mean(values)
    squares = sum((v - m) ** 2 for v in values)
    denom = len(values) - 1 if sample else len(values)
    return squares / denom


def stdev(xs: Sequence[float], sample: bool = True) -> float:
    """Standard deviation (square root of ``variance``)."""
    return math.sqrt(variance(xs, sample=sample))


def percentile(xs: Sequence[float], p: float) -> float:
    """The p-th percentile (0 <= p <= 100) with linear interpolation between closest ranks.

    This matches ``numpy.percentile(xs, p)`` with its default 'linear' method: the rank of the
    percentile is ``p / 100 * (n - 1)`` in the sorted data.
    """
    if not 0 <= p <= 100:
        raise ValueError(f"p must be between 0 and 100, got {p}")
    values = sorted(_require_data(xs))
    n = len(values)
    rank = p / 100 * (n - 1)
    lower = min(int(math.floor(rank)), n - 1)
    upper = min(lower + 1, n - 1)
    fraction = rank - lower
    return values[lower] + (values[upper] - values[lower]) * fraction


def iqr(xs: Sequence[float]) -> float:
    """Interquartile range: 75th percentile minus 25th percentile."""
    return percentile(xs, 75) - percentile(xs, 25)


def moving_average(xs: Sequence[float], window: int) -> list[float]:
    """Means of every run of ``window`` consecutive values (len(xs) - window + 1 results)."""
    if window < 1:
        raise ValueError("window must be at least 1")
    values = _require_data(xs, minimum=window)
    total = sum(values[:window])
    out = [total / window]
    for i in range(window, len(values)):
        total += values[i] - values[i - window]
        out.append(total / window)
    return out


def zscores(xs: Sequence[float]) -> list[float]:
    """Standardized values (x - mean) / sample standard deviation."""
    values = _require_data(xs, minimum=2)
    m = mean(values)
    s = stdev(values)
    if s == 0:
        raise ValueError("all values are equal; z-scores are undefined")
    return [(v - m) / s for v in values]


def histogram(xs: Sequence[float], bins: int, lo: float | None = None,
              hi: float | None = None) -> list[int]:
    """Counts of values in ``bins`` equal-width bins spanning [lo, hi].

    Each bin is half-open [left, right) except the last, which also includes ``hi``. Values
    outside [lo, hi] are ignored. ``lo`` and ``hi`` default to the data's minimum and maximum.
    """
    if bins < 1:
        raise ValueError("bins must be at least 1")
    values = _require_data(xs)
    lo = min(values) if lo is None else lo
    hi = max(values) if hi is None else hi
    if hi <= lo:
        raise ValueError("hi must be greater than lo")
    width = (hi - lo) / bins
    counts = [0] * bins
    for v in values:
        if v < lo or v > hi:
            continue
        index = min(int((v - lo) / width), bins - 1)
        counts[index] += 1
    return counts


def describe(xs: Sequence[float]) -> dict[str, float]:
    """A summary of the data: count, mean, sample stdev, min, quartiles, max."""
    values = _require_data(xs, minimum=2)
    return {
        "count": len(values),
        "mean": mean(values),
        "stdev": stdev(values),
        "min": min(values),
        "q1": percentile(values, 25),
        "median": median(values),
        "q3": percentile(values, 75),
        "max": max(values),
    }
