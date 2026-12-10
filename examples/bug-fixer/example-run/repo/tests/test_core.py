import math

import pytest

from statkit import (describe, histogram, iqr, mean, median, moving_average, percentile, stdev,
                     variance, zscores)


def test_mean():
    assert mean([1, 2, 3, 4]) == 2.5


def test_mean_rejects_empty():
    with pytest.raises(ValueError):
        mean([])


def test_median_odd():
    assert median([5, 1, 3]) == 3


def test_median_even():
    assert median([4, 1, 3, 2]) == 2.5


def test_variance_sample():
    assert variance([2, 4, 4, 4, 5, 5, 7, 9]) == pytest.approx(32 / 7)


def test_variance_population():
    assert variance([2, 4, 4, 4, 5, 5, 7, 9], sample=False) == pytest.approx(4.0)


def test_stdev_population():
    assert stdev([2, 4, 4, 4, 5, 5, 7, 9], sample=False) == pytest.approx(2.0)


def test_percentile_endpoints():
    assert percentile([3, 1, 2], 0) == 1
    assert percentile([3, 1, 2], 100) == 3


def test_percentile_interpolates():
    # numpy.percentile([10, 20, 30, 40], 25) == 17.5
    assert percentile([10, 20, 30, 40], 25) == pytest.approx(17.5)


def test_percentile_rejects_out_of_range():
    with pytest.raises(ValueError):
        percentile([1, 2], 101)


def test_iqr():
    assert iqr([1, 2, 3, 4, 5]) == pytest.approx(2.0)


def test_moving_average():
    assert moving_average([1, 2, 3, 4, 5], 2) == [1.5, 2.5, 3.5, 4.5]


def test_moving_average_window_equals_length():
    assert moving_average([2, 4, 6], 3) == [4.0]


def test_zscores_sum_to_zero():
    z = zscores([1, 2, 3, 4, 10])
    assert math.isclose(sum(z), 0, abs_tol=1e-12)


def test_histogram_includes_top_edge():
    assert histogram([0, 1, 2, 3, 4], bins=2) == [2, 3]


def test_histogram_ignores_outside_values():
    assert histogram([-1, 0, 5, 10, 11], bins=2, lo=0, hi=10) == [1, 2]


def test_describe():
    d = describe([1, 2, 3, 4])
    assert d["count"] == 4
    assert d["median"] == 2.5
    assert d["q1"] == pytest.approx(1.75)
    assert d["q3"] == pytest.approx(3.25)
