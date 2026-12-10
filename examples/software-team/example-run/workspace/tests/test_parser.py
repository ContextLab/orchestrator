import pytest

from durationkit.duration import Duration
from durationkit.errors import DurationError
from durationkit.parser import parse_duration


def test_full():
    assert parse_duration("P3Y6M4DT12H30M5S") == Duration(
        years=3, months=6, days=4, hours=12, minutes=30, seconds=5.0
    )


def test_month_vs_minute():
    assert parse_duration("P1M") == Duration(months=1)
    assert parse_duration("PT1M") == Duration(minutes=1)


def test_weeks():
    assert parse_duration("P2W") == Duration(weeks=2)


def test_fraction_dot_and_comma():
    assert parse_duration("PT1.5S") == Duration(seconds=1.5)
    assert parse_duration("PT1,5S") == Duration(seconds=1.5)


def test_zero_components():
    assert parse_duration("P0Y1DT0H") == Duration(days=1)
    assert parse_duration("P0D") == Duration()
    assert parse_duration("PT0S") == Duration()


def test_only_seconds_and_hours():
    assert parse_duration("PT5S") == Duration(seconds=5.0)
    assert parse_duration("PT36H") == Duration(hours=36)


def test_returns_duration_type():
    assert isinstance(parse_duration("P1D"), Duration)


def test_leading_zeros():
    assert parse_duration("P007D") == Duration(days=7)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "P",
        "PT",
        "p1d",
        "P1d",
        "PT1h",
        "P1.5D",
        "P1,5D",
        "PT1.5H",
        "PT1.S",
        "PT.5S",
        "PT1,S",
        "P1D1Y",
        "PT1S1M",
        "P1W1M",
        " P1D",
        "P1D ",
        "P1D\n",
        "\nP1D",
        "P 1D",
        "P-1D",
        "P+1D",
        "PT-1S",
        "P1DT",
        "P1Y2",
        "P1",
        "1D",
        "PT1H1H",
        "P1Y1Y",
        "P1D2D",
        "PT1H2",
        "P1DT1D",
        "P\u0661D",
        "P1Dx",
        "PT1.5.5S",
        "PT1e3S",
        "P1D-",
        "T1H",
    ],
)
def test_invalid(text):
    with pytest.raises(DurationError) as exc:
        parse_duration(text)
    assert text in str(exc.value)
    assert "invalid ISO 8601 duration" in str(exc.value)


@pytest.mark.parametrize("value", [None, 5, 1.5, b"P1D", ["P1D"]])
def test_non_str(value):
    with pytest.raises(DurationError):
        parse_duration(value)


def test_is_value_error():
    with pytest.raises(ValueError):
        parse_duration("nope")


def test_message_exact():
    with pytest.raises(DurationError) as exc:
        parse_duration("bogus")
    assert str(exc.value) == "invalid ISO 8601 duration 'bogus'"


def test_huge_seconds_raises_duration_error():
    text = "PT" + "9" * 400 + "S"
    with pytest.raises(DurationError) as exc:
        parse_duration(text)
    assert text in str(exc.value)
