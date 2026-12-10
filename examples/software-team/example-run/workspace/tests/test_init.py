import sys

import durationkit
from durationkit import (
    DurationError,
    Duration,
    parse_duration,
    format_duration,
    normalize,
)
import durationkit.errors
import durationkit.duration
import durationkit.parser
import durationkit.formatting


def test_all_exact():
    assert durationkit.__all__ == [
        'DurationError', 'Duration', 'parse_duration', 'format_duration', 'normalize'
    ]


def test_all_names_exist():
    for name in durationkit.__all__:
        assert hasattr(durationkit, name)


def test_reexports_are_same_objects():
    assert DurationError is durationkit.errors.DurationError
    assert Duration is durationkit.duration.Duration
    assert parse_duration is durationkit.parser.parse_duration
    assert format_duration is durationkit.formatting.format_duration
    # the package attribute 'normalize' is the function, which shadows the submodule
    assert normalize is sys.modules['durationkit.normalize'].normalize


def test_normalize_is_callable_function():
    assert callable(durationkit.normalize)


def test_error_is_value_error():
    assert issubclass(DurationError, ValueError)


def test_end_to_end():
    d = parse_duration('P3Y6M4DT12H30M5S')
    assert d == Duration(years=3, months=6, days=4, hours=12, minutes=30, seconds=5.0)
    assert format_duration(d) == 'P3Y6M4DT12H30M5S'
    assert str(d) == 'P3Y6M4DT12H30M5S'
    assert format_duration(normalize(parse_duration('PT90M'))) == 'PT1H30M'


def test_invalid_raises():
    try:
        parse_duration('P')
    except DurationError as e:
        assert "'P'" in str(e)
    else:
        raise AssertionError('expected DurationError')
