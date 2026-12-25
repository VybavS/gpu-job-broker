"""A clock that moves only when told to, so a week can be simulated in seconds."""

from datetime import datetime, timedelta, timezone


def to_utc(moment: datetime) -> datetime:
    """Convert to UTC. Times without a zone are refused rather than guessed."""
    if moment.tzinfo is None:
        raise ValueError("time must include a timezone")
    return moment.astimezone(timezone.utc)


class SimClock:
    def __init__(self, start: datetime):
        self._now = to_utc(start)

    @property
    def now(self) -> datetime:
        return self._now

    def restore(self, moment: datetime) -> None:
        """Continue from a saved time after a restart."""
        self._now = to_utc(moment)

    def advance(self, delta: timedelta) -> datetime:
        return self.advance_to(self._now + delta)

    def advance_to(self, moment: datetime) -> datetime:
        moment = to_utc(moment)
        if moment < self._now:
            raise ValueError("the clock cannot go backwards")
        self._now = moment
        return self._now
