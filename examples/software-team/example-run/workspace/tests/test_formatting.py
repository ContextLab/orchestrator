from dataclasses import dataclass

import pytest

from durationkit.formatting import format_duration, format_number


@dataclass
class Fake:
    years: int = 0
    months: int = 0
    weeks: int = 0
    days: int = 0
    hours: int = 0
    minutes: int = 0
    seconds: float = 0.0


def test_full():
    d = Fake(years=3, months=6, days=4, hours=12, minutes=30, seconds=5.0)
    assert format_duration(d) == "P3Y6M4DT12H30M5S"


def test_zero():
    assert format_duration(Fake()) == "PT0S"


def test_single_day():
    assert format_duration(Fake(days=1)) == "P1D"


def test_week():
    assert format_duration(Fake(weeks=1)) == "P1W"


def test_months_before_t():
    assert format_duration(Fake(months=1)) == "P1M"


def test_minutes_after_t():
    assert format_duration(Fake(minutes=1)) == "PT1M"


def test_fractional_seconds():
    assert format_duration(Fake(seconds=1.5)) == "PT1.5S"


def test_whole_seconds_float():
    assert format_duration(Fake(seconds=2.0)) == "PT2S"


def test_tiny_seconds_no_exponent():
    assert format_duration(Fake(seconds=0.0000001)) == "PT0.0000001S"


def test_order_of_date_components():
    d = Fake(years=1, months=2, weeks=3, days=4)
    assert format_duration(d) == "P1Y2M3W4D"


def test_time_without_date():
    assert format_duration(Fake(hours=1, seconds=0.25)) == "PT1H0.25S"


def test_no_t_when_only_date():
    assert "T" not in format_duration(Fake(years=2, days=1))


def test_hours_not_normalized():
    assert format_duration(Fake(minutes=90)) == "PT90M"


def test_int_seconds_value():
    assert format_duration(Fake(seconds=3)) == "PT3S"


@pytest.mark.parametrize(
    "x, expected",
    [
        (1.5, "1.5"),
        (2.0, "2"),
        (0.0, "0"),
        (-0.0, "0"),
        (5400.0, "5400"),
        (0.0000001, "0.0000001"),
        (1e-7, "0.0000001"),
        (1e22, "10000000000000000000000"),
        (100.0, "100"),
        (10.25, "10.25"),
        (0.1, "0.1"),
        (1234567.891, "1234567.891"),
        (30, "30"),
    ],
)
def test_format_number(x, expected):
    assert format_number(x) == expected


def test_format_number_never_exponent():
    for x in (1e-10, 1.5e-5, 1e16, 123456789012345680.0):
        s = format_number(x)
        assert "e" not in s.lower()
        assert float(s) == x


def test_format_number_non_finite():
    with pytest.raises(ValueError):
        format_number(float("inf"))
    with pytest.raises(ValueError):
        format_number(float("nan"))


def test_round_trip_with_parser():
    from durationkit.duration import Duration
    from durationkit.parser import parse_duration

    cases = [
        Duration(),
        Duration(years=3, months=6, days=4, hours=12, minutes=30, seconds=5.0),
        Duration(weeks=2),
        Duration(minutes=1),
        Duration(months=1),
        Duration(seconds=1.5),
        Duration(seconds=0.0000001),
        Duration(hours=1, minutes=60),
        Duration(seconds=1e-9),
    ]
    for d in cases:
        assert parse_duration(format_duration(d)) == d


def test_str_matches_format_duration():
    from durationkit.duration import Duration

    d = Duration(days=1, seconds=2.5)
    assert str(d) == format_duration(d) == "P1DT2.5S"
