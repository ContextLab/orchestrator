from durationkit.duration import Duration
from durationkit.normalize import normalize


def test_minutes_to_hours():
    assert normalize(Duration(minutes=90)) == Duration(hours=1, minutes=30)


def test_hours_to_days():
    assert normalize(Duration(hours=36)) == Duration(days=1, hours=12)


def test_seconds_keep_fraction():
    assert normalize(Duration(seconds=3725.5)) == Duration(hours=1, minutes=2, seconds=5.5)


def test_day_unchanged():
    d = Duration(days=1)
    assert normalize(d) == d


def test_small_seconds_unchanged():
    d = Duration(seconds=59.5)
    assert normalize(d) == d


def test_zero_unchanged():
    assert normalize(Duration()) == Duration()


def test_exactly_sixty_seconds():
    assert normalize(Duration(seconds=60)) == Duration(minutes=1)


def test_chain_carry_to_days():
    assert normalize(Duration(hours=23, minutes=59, seconds=60)) == Duration(days=1)


def test_existing_fields_added():
    d = Duration(days=1, hours=20, minutes=50, seconds=130)
    assert normalize(d) == Duration(days=1, hours=20, minutes=52, seconds=10.0)


def test_years_months_weeks_unchanged_and_days_not_converted():
    d = Duration(years=1, months=14, weeks=3, days=400, hours=48)
    r = normalize(d)
    assert r.years == 1
    assert r.months == 14
    assert r.weeks == 3
    assert r.days == 402
    assert r.hours == 0


def test_input_not_mutated_and_new_object():
    d = Duration(minutes=90)
    r = normalize(d)
    assert d == Duration(minutes=90)
    assert r is not d
    assert isinstance(r, Duration)


def test_idempotent():
    d = Duration(hours=100, minutes=500, seconds=7261.25)
    once = normalize(d)
    assert normalize(once) == once


def test_result_fields_in_range():
    r = normalize(Duration(hours=1000, minutes=1000, seconds=100000.75))
    assert 0 <= r.seconds < 60
    assert 0 <= r.minutes < 60
    assert 0 <= r.hours < 24


def test_total_seconds_preserved():
    d = Duration(weeks=1, days=2, hours=30, minutes=125, seconds=3725.5)
    assert normalize(d).total_seconds() == d.total_seconds()
