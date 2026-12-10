from target import parse_duration


def test_parse_duration_one_hour_is_3600_seconds():
    assert parse_duration("1h") == 3600
