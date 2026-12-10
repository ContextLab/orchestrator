import dataclasses

import pytest

from durationkit.duration import Duration
from durationkit.errors import DurationError


def test_defaults_are_zero():
    d = Duration()
    assert (d.years, d.months, d.weeks, d.days, d.hours, d.minutes) == (0,) * 6
    assert d.seconds == 0.0
    assert isinstance(d.seconds, float)


def test_field_order():
    d = Duration(1, 2, 3, 4, 5, 6, 7.5)
    assert (d.years, d.months, d.weeks, d.days, d.hours, d.minutes, d.seconds) == (
        1, 2, 3, 4, 5, 6, 7.5,
    )


def test_int_seconds_coerced_to_float():
    d = Duration(seconds=5)
    assert isinstance(d.seconds, float)
    assert d.seconds == 5.0


@pytest.mark.parametrize(
    "field", ["years", "months", "weeks", "days", "hours", "minutes", "seconds"]
)
def test_negative_rejected(field):
    with pytest.raises(DurationError):
        Duration(**{field: -1})


def test_negative_fractional_seconds_rejected():
    with pytest.raises(DurationError):
        Duration(seconds=-0.5)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_seconds_rejected(bad):
    with pytest.raises(DurationError):
        Duration(seconds=bad)


def test_duration_error_is_value_error():
    with pytest.raises(ValueError):
        Duration(days=-1)


def test_frozen():
    d = Duration(days=1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        d.days = 2


def test_equality_and_hash():
    assert Duration(days=1) == Duration(days=1)
    assert Duration(seconds=1) == Duration(seconds=1.0)
    assert hash(Duration(days=1)) == hash(Duration(days=1))
    assert Duration(days=1) != Duration(days=2)


def test_no_normalization_in_equality():
    assert Duration(hours=1) != Duration(minutes=60)
    assert Duration(days=7) != Duration(weeks=1)


def test_total_seconds():
    assert Duration(hours=1, minutes=30).total_seconds() == 5400.0
    assert Duration(weeks=1).total_seconds() == 604800.0
    assert Duration(days=1).total_seconds() == 86400.0
    assert Duration(weeks=1, days=1, hours=1, minutes=1, seconds=1.5).total_seconds() == (
        604800 + 86400 + 3600 + 60 + 1.5
    )


def test_total_seconds_returns_float():
    assert isinstance(Duration(hours=1).total_seconds(), float)
    assert isinstance(Duration().total_seconds(), float)
    assert Duration().total_seconds() == 0.0


def test_total_seconds_rejects_years():
    with pytest.raises(DurationError):
        Duration(years=1).total_seconds()


def test_total_seconds_rejects_months():
    with pytest.raises(DurationError):
        Duration(months=1, hours=2).total_seconds()


def test_add_fieldwise():
    a = Duration(1, 2, 3, 4, 5, 6, 7.5)
    b = Duration(10, 20, 30, 40, 50, 60, 0.25)
    assert a + b == Duration(11, 22, 33, 44, 55, 66, 7.75)


def test_add_no_normalization():
    assert Duration(minutes=45) + Duration(minutes=45) == Duration(minutes=90)


def test_add_returns_new_and_leaves_operands():
    a = Duration(days=1)
    b = Duration(days=2)
    c = a + b
    assert c is not a and c is not b
    assert a == Duration(days=1)
    assert b == Duration(days=2)


@pytest.mark.parametrize("other", [1, 1.5, "P1D", None, (1,)])
def test_add_non_duration_raises_type_error(other):
    with pytest.raises(TypeError):
        Duration(days=1) + other


def test_add_dunder_returns_not_implemented():
    assert Duration(days=1).__add__(5) is NotImplemented


def test_str_is_canonical_format():
    assert str(Duration(3, 6, 0, 4, 12, 30, 5)) == "P3Y6M4DT12H30M5S"
    assert str(Duration(days=1)) == "P1D"
    assert str(Duration(seconds=1.5)) == "PT1.5S"
    assert str(Duration()) == "PT0S"
    assert str(Duration(months=1)) == "P1M"
    assert str(Duration(minutes=1)) == "PT1M"
