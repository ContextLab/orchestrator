"""Held-out tests. The fixing agents never see this file; the pipeline runs it after the fix to
check that the repairs are general and not tailored to the visible tests' exact numbers."""

import pytest

from statkit import median, moving_average, percentile, stdev, variance


def test_median_even_unsorted_floats():
    assert median([10.0, -2.0, 7.5, 3.5, 1.0, 100.0]) == pytest.approx(5.5)


def test_variance_sample_two_values():
    assert variance([1, 3]) == pytest.approx(2.0)


def test_variance_population_single_value():
    assert variance([5], sample=False) == 0.0


def test_stdev_sample():
    assert stdev([1, 2, 3, 4, 5]) == pytest.approx(2.5 ** 0.5)


@pytest.mark.parametrize("p, expected", [(10, 1.8), (50, 5.0), (90, 8.2), (33, 3.64)])
def test_percentile_matches_numpy_linear(p, expected):
    # numpy.percentile([1, 2, 3, 4, 5, 6, 7, 8, 9], p) for each p
    assert percentile([9, 1, 8, 2, 7, 3, 6, 4, 5], p) == pytest.approx(expected)


def test_moving_average_length_and_last_value():
    out = moving_average(list(range(10)), 3)
    assert len(out) == 8
    assert out[-1] == pytest.approx(8.0)


def test_moving_average_window_one_is_identity():
    assert moving_average([4, 5, 6], 1) == [4.0, 5.0, 6.0]
