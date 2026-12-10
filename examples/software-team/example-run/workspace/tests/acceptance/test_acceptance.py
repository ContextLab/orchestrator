"""Acceptance tests for durationkit, written from the spec alone."""
import dataclasses
import subprocess
import sys

import pytest

import durationkit
from durationkit import (
    Duration,
    DurationError,
    format_duration,
    normalize,
    parse_duration,
)


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "durationkit", *args],
        capture_output=True,
        text=True,
    )


# ---------------------------------------------------------------- API / errors

def test_public_names_importable():
    for name in ("DurationError", "Duration", "parse_duration", "format_duration", "normalize"):
        assert hasattr(durationkit, name)


def test_duration_error_is_value_error():
    assert issubclass(DurationError, ValueError)


# ---------------------------------------------------------------- Duration

def test_defaults_all_zero():
    d = Duration()
    assert (d.years, d.months, d.weeks, d.days, d.hours, d.minutes, d.seconds) == (0, 0, 0, 0, 0, 0, 0)


def test_duration_is_frozen():
    d = Duration()
    with pytest.raises(dataclasses.FrozenInstanceError):
        d.days = 1


@pytest.mark.parametrize(
    "field", ["years", "months", "weeks", "days", "hours", "minutes", "seconds"]
)
def test_negative_field_raises(field):
    with pytest.raises(DurationError):
        Duration(**{field: -1})


def test_negative_fractional_seconds_raises():
    with pytest.raises(DurationError):
        Duration(seconds=-0.5)


def test_equal_field_values_compare_equal():
    assert Duration(years=1, hours=2, seconds=1.5) == Duration(years=1, hours=2, seconds=1.5)


def test_hours_not_equal_minutes():
    assert Duration(hours=1) != Duration(minutes=60)


def test_equality_checks_every_field():
    fields = ["years", "months", "weeks", "days", "hours", "minutes", "seconds"]
    for f in fields:
        assert Duration(**{f: 1}) != Duration()


# ---------------------------------------------------------------- total_seconds

@pytest.mark.parametrize(
    "text,expected",
    [
        ("PT1H30M", 5400.0),
        ("P1W", 604800),
        ("P1D", 86400),
        ("PT1.5S", 1.5),
        ("PT1M", 60),
        ("PT1H", 3600),
        ("P1W1D", 7 * 86400 + 86400),
        ("PT0S", 0),
    ],
)
def test_total_seconds_values(text, expected):
    assert parse_duration(text).total_seconds() == expected


def test_total_seconds_returns_float():
    assert isinstance(Duration(hours=1, minutes=30).total_seconds(), float)


def test_total_seconds_years_raises():
    with pytest.raises(DurationError):
        Duration(years=1).total_seconds()


def test_total_seconds_months_raises():
    with pytest.raises(DurationError):
        Duration(months=1).total_seconds()


# ---------------------------------------------------------------- addition

def test_add_fieldwise():
    a = Duration(years=1, months=2, weeks=3, days=4, hours=5, minutes=6, seconds=7.5)
    b = Duration(years=1, months=1, weeks=1, days=1, hours=1, minutes=1, seconds=1.5)
    assert a + b == Duration(years=2, months=3, weeks=4, days=5, hours=6, minutes=7, seconds=9.0)


def test_add_does_not_normalize():
    assert parse_duration("PT45M") + parse_duration("PT45M") == parse_duration("PT90M")
    assert format_duration(parse_duration("PT45M") + parse_duration("PT45M")) == "PT90M"


def test_add_returns_new_duration():
    a = Duration(days=1)
    b = Duration(days=2)
    c = a + b
    assert c is not a and c is not b
    assert a == Duration(days=1) and b == Duration(days=2)


def test_add_int_raises_type_error():
    with pytest.raises(TypeError):
        Duration(days=1) + 1


def test_add_str_raises_type_error():
    with pytest.raises(TypeError):
        Duration(days=1) + "P1D"


def test_add_dunder_returns_not_implemented():
    assert Duration(days=1).__add__(1) is NotImplemented
    assert Duration(days=1).__add__("P1D") is NotImplemented


def test_str_equals_format_duration():
    for d in (Duration(), Duration(days=1), Duration(hours=1, seconds=1.5), Duration(years=3, minutes=2)):
        assert str(d) == format_duration(d)


# ---------------------------------------------------------------- parse: valid

def test_parse_full_form():
    d = parse_duration("P3Y6M4DT12H30M5S")
    assert d.years == 3
    assert d.months == 6
    assert d.weeks == 0
    assert d.days == 4
    assert d.hours == 12
    assert d.minutes == 30
    assert d.seconds == 5


@pytest.mark.parametrize(
    "text,kwargs",
    [
        ("P1Y", {"years": 1}),
        ("P1M", {"months": 1}),
        ("P1W", {"weeks": 1}),
        ("P1D", {"days": 1}),
        ("PT1H", {"hours": 1}),
        ("PT1M", {"minutes": 1}),
        ("PT1S", {"seconds": 1}),
    ],
)
def test_parse_single_components(text, kwargs):
    assert parse_duration(text) == Duration(**kwargs)


def test_parse_week_and_day_combination():
    assert parse_duration("P1W2D") == Duration(weeks=1, days=2)


def test_parse_returns_duration_instance():
    assert isinstance(parse_duration("P1D"), Duration)


def test_m_before_t_is_months():
    d = parse_duration("P1M")
    assert d.months == 1 and d.minutes == 0


def test_m_after_t_is_minutes():
    d = parse_duration("PT1M")
    assert d.minutes == 1 and d.months == 0


def test_months_and_minutes_together():
    d = parse_duration("P1MT1M")
    assert d.months == 1 and d.minutes == 1


def test_fractional_seconds_with_dot():
    assert parse_duration("PT1.5S").seconds == 1.5


def test_fractional_seconds_with_comma():
    assert parse_duration("PT1,5S").seconds == 1.5


def test_multi_digit_numbers():
    d = parse_duration("P100Y250DT48H")
    assert d.years == 100 and d.days == 250 and d.hours == 48


# ---------------------------------------------------------------- parse: invalid

@pytest.mark.parametrize("text", ["P1.5D", "PT1.5H", "P1,5Y", "P1.5M", "PT1.5M", "P1.5W", "PT1,5H"])
def test_fraction_on_non_seconds_invalid(text):
    with pytest.raises(DurationError):
        parse_duration(text)


@pytest.mark.parametrize(
    "text",
    [
        "", "P", "PT", "P1DT",
        "p1d", "P1d", "pt1h", "PT1h", "P1y",
        "1D", "T1H",
        "P1D1Y", "PT1S1M", "P1D1W", "PT1M1H", "P1DT1H1D",
        "P1Y1Y", "PT1H1H", "P1M1M", "PT1S1S",
        "P-1D", "P+1D", "PT-1S", "PT+1S",
        "P 1D", "P1 D", "P1D ", " P1D", "\tP1D", "P1D\n", "P1D\r\n", "\nP1D",
        "PT1.S", "PT.5S", "PT1..5S", "PT1.5.5S", "PT1,S", "PT,5S",
        "P1", "PT1", "PD", "PTS", "P1X", "garbage", "P1DT1", "PT1H2",
    ],
)
def test_invalid_inputs_raise(text):
    with pytest.raises(DurationError):
        parse_duration(text)


@pytest.mark.parametrize("value", [None, 5, 1.5, b"P1D", ["P1D"], object()])
def test_non_str_input_raises_duration_error(value):
    with pytest.raises(DurationError):
        parse_duration(value)


@pytest.mark.parametrize("text", ["garbage", "P1D1Y", "PT1.S", "P1D ", "p1d", "P-1D"])
def test_error_message_contains_offending_text(text):
    with pytest.raises(DurationError) as exc:
        parse_duration(text)
    assert text in str(exc.value)


def test_invalid_empty_message_is_error():
    with pytest.raises(ValueError):
        parse_duration("")


# ---------------------------------------------------------------- format

def test_format_omits_zero_components():
    assert format_duration(Duration(years=1, days=2)) == "P1Y2D"
    assert format_duration(Duration(hours=3)) == "PT3H"


def test_format_t_only_with_time_component():
    assert "T" not in format_duration(Duration(years=1, months=2, weeks=3, days=4))
    assert "T" in format_duration(Duration(minutes=1))


def test_format_all_zero():
    assert format_duration(Duration()) == "PT0S"


def test_format_component_order():
    d = Duration(years=1, months=2, weeks=3, days=4, hours=5, minutes=6, seconds=7)
    assert format_duration(d) == "P1Y2M3W4DT5H6M7S"


def test_format_months_vs_minutes():
    assert format_duration(Duration(months=1)) == "P1M"
    assert format_duration(Duration(minutes=1)) == "PT1M"
    assert format_duration(Duration(months=1, minutes=1)) == "P1MT1M"


@pytest.mark.parametrize(
    "seconds,expected",
    [(1.5, "PT1.5S"), (2, "PT2S"), (2.0, "PT2S"), (0.25, "PT0.25S"), (10.0, "PT10S"), (59.5, "PT59.5S")],
)
def test_format_seconds_representation(seconds, expected):
    assert format_duration(Duration(seconds=seconds)) == expected


def test_format_seconds_uses_dot_not_comma():
    assert "," not in format_duration(Duration(seconds=1.5))


def test_format_small_seconds_no_exponent():
    text = format_duration(Duration(seconds=1e-7))
    assert "e" not in text.lower().replace("pt", "")
    assert text.startswith("PT") and text.endswith("S")
    assert parse_duration(text).seconds == pytest.approx(1e-7)


def test_format_large_seconds_no_exponent():
    text = format_duration(Duration(seconds=1e16))
    assert "e" not in text.lower()
    assert parse_duration(text).seconds == pytest.approx(1e16)


def test_format_large_integer_fields():
    d = Duration(years=10**9, days=10**12)
    assert format_duration(d) == "P1000000000Y1000000000000D"


def test_format_parse_leading_zeros_canonical():
    assert format_duration(parse_duration("P0Y1DT0H")) == "P1D"


# ---------------------------------------------------------------- round trip

@pytest.mark.parametrize(
    "d",
    [
        Duration(),
        Duration(seconds=0.5),
        Duration(seconds=1.25),
        Duration(seconds=59.999),
        Duration(seconds=3),
        Duration(years=1, months=2, weeks=3, days=4, hours=5, minutes=6, seconds=7.5),
        Duration(years=3, months=6, days=4, hours=12, minutes=30, seconds=5),
        Duration(years=10**6, months=10**6, weeks=10**6, days=10**9, hours=10**9, minutes=10**9),
        Duration(months=1),
        Duration(minutes=1),
        Duration(hours=100),
        Duration(weeks=2, days=1),
    ],
)
def test_roundtrip(d):
    assert parse_duration(format_duration(d)) == d


# ---------------------------------------------------------------- normalize

@pytest.mark.parametrize(
    "text,expected",
    [
        ("PT90M", "PT1H30M"),
        ("PT36H", "P1DT12H"),
        ("PT3725.5S", "PT1H2M5.5S"),
        ("PT60S", "PT1M"),
        ("PT24H", "P1D"),
        ("PT60M", "PT1H"),
        ("PT120S", "PT2M"),
    ],
)
def test_normalize_examples(text, expected):
    assert format_duration(normalize(parse_duration(text))) == expected


@pytest.mark.parametrize("text", ["PT59S", "PT59.5S", "PT0S", "PT59M", "PT23H", "P1Y2M3W4D"])
def test_normalize_leaves_in_range_unchanged(text):
    d = parse_duration(text)
    assert normalize(d) == d


def test_normalize_carry_chain():
    assert normalize(Duration(seconds=90061)) == Duration(days=1, hours=1, minutes=1, seconds=1)


def test_normalize_carry_from_seconds_into_hours():
    assert normalize(Duration(minutes=59, seconds=60)) == Duration(hours=1)


def test_normalize_carry_into_days_from_hours_overflow_by_minutes():
    assert normalize(Duration(hours=23, minutes=60)) == Duration(days=1)


def test_normalize_days_not_converted_to_weeks():
    assert format_duration(normalize(parse_duration("P10D"))) == "P10D"


def test_normalize_months_not_converted_to_years():
    assert format_duration(normalize(parse_duration("P18M"))) == "P18M"


def test_normalize_preserves_years_months_weeks():
    d = Duration(years=1, months=2, weeks=3, minutes=90)
    assert normalize(d) == Duration(years=1, months=2, weeks=3, hours=1, minutes=30)


def test_normalize_adds_to_existing_days():
    assert normalize(Duration(days=2, hours=25)) == Duration(days=3, hours=1)


def test_normalize_keeps_fractional_seconds():
    assert normalize(Duration(seconds=65.25)) == Duration(minutes=1, seconds=5.25)


def test_normalize_does_not_mutate_input():
    d = Duration(minutes=90, seconds=75)
    normalize(d)
    assert d == Duration(minutes=90, seconds=75)


def test_normalize_returns_duration():
    assert isinstance(normalize(Duration(minutes=90)), Duration)


# ---------------------------------------------------------------- CLI success

def test_cli_seconds_whole():
    r = run_cli("seconds", "PT1H30M")
    assert r.returncode == 0
    assert r.stdout == "5400\n"
    assert r.stderr == ""


def test_cli_seconds_fraction():
    r = run_cli("seconds", "PT1.5S")
    assert r.returncode == 0
    assert r.stdout == "1.5\n"
    assert r.stderr == ""


def test_cli_seconds_week():
    r = run_cli("seconds", "P1W")
    assert r.returncode == 0
    assert r.stdout == "604800\n"


def test_cli_normalize():
    r = run_cli("normalize", "PT90M")
    assert r.returncode == 0
    assert r.stdout == "PT1H30M\n"
    assert r.stderr == ""


def test_cli_format_canonical():
    r = run_cli("format", "P0Y1DT0H")
    assert r.returncode == 0
    assert r.stdout == "P1D\n"
    assert r.stderr == ""


def test_cli_format_zero():
    r = run_cli("format", "PT0S")
    assert r.returncode == 0
    assert r.stdout == "PT0S\n"


def test_cli_format_comma_fraction():
    r = run_cli("format", "PT1,5S")
    assert r.returncode == 0
    assert r.stdout == "PT1.5S\n"


# ---------------------------------------------------------------- CLI errors

def _assert_cli_error(r):
    assert r.returncode == 2
    assert r.stdout == ""
    lines = r.stderr.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("error:")


def test_cli_format_invalid_duration():
    _assert_cli_error(run_cli("format", "P"))


def test_cli_seconds_invalid_duration():
    _assert_cli_error(run_cli("seconds", "garbage"))


def test_cli_normalize_invalid_duration():
    _assert_cli_error(run_cli("normalize", "p1d"))


def test_cli_unknown_command():
    _assert_cli_error(run_cli("bogus", "P1D"))


def test_cli_seconds_with_years():
    _assert_cli_error(run_cli("seconds", "P1Y"))


def test_cli_seconds_with_months():
    _assert_cli_error(run_cli("seconds", "P1M"))


def test_cli_missing_duration_argument():
    _assert_cli_error(run_cli("format"))


def test_cli_no_arguments():
    _assert_cli_error(run_cli())


def test_cli_extra_argument():
    _assert_cli_error(run_cli("format", "P1D", "P2D"))


def test_cli_empty_duration_argument():
    _assert_cli_error(run_cli("format", ""))


def test_cli_whitespace_duration_argument():
    _assert_cli_error(run_cli("format", " P1D"))
