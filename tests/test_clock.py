from datetime import datetime, timedelta, timezone

import pytest

from broker.clock import SimClock

START = datetime(2025, 3, 3, tzinfo=timezone.utc)


def test_moves_only_when_told():
    clock = SimClock(START)
    assert clock.now == START
    clock.advance(timedelta(days=7))
    assert clock.now == START + timedelta(days=7)


def test_cannot_go_backwards():
    clock = SimClock(START)
    with pytest.raises(ValueError):
        clock.advance(timedelta(seconds=-1))
    assert clock.now == START


def test_other_timezones_become_utc():
    plus_one = timezone(timedelta(hours=1))
    clock = SimClock(datetime(2025, 3, 3, 6, 29, tzinfo=plus_one))
    assert clock.now.isoformat() == "2025-03-03T05:29:00+00:00"


def test_time_without_zone_is_refused():
    with pytest.raises(ValueError):
        SimClock(datetime(2025, 3, 3))
