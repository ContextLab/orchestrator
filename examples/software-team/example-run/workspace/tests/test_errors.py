import pytest

from durationkit.errors import DurationError


def test_is_value_error_subclass():
    assert issubclass(DurationError, ValueError)


def test_can_be_raised_and_caught_as_value_error():
    with pytest.raises(ValueError):
        raise DurationError("boom")


def test_can_be_caught_as_duration_error():
    with pytest.raises(DurationError):
        raise DurationError("boom")


def test_message_preserved():
    err = DurationError("invalid ISO 8601 duration 'xyz'")
    assert str(err) == "invalid ISO 8601 duration 'xyz'"
    assert "xyz" in str(err)
    assert err.args == ("invalid ISO 8601 duration 'xyz'",)


def test_no_message():
    assert str(DurationError()) == ""


def test_is_not_a_type_error():
    assert not issubclass(DurationError, TypeError)


def test_instance_of_both():
    err = DurationError("x")
    assert isinstance(err, ValueError)
    assert isinstance(err, Exception)
