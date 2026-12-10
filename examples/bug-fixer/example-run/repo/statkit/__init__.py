"""statkit: small descriptive-statistics helpers (synthetic demo library with seeded bugs)."""

from .core import (describe, histogram, iqr, mean, median, moving_average, percentile, stdev,
                   variance, zscores)

__all__ = ["describe", "histogram", "iqr", "mean", "median", "moving_average", "percentile",
           "stdev", "variance", "zscores"]
