"""Connects the scheduler and the store, and keeps simulated time moving.

Every change follows the same path: take the lock, change, tick, save, reply.
So two requests never change the state together, and a client never gets an answer
about something that is not on disk yet.
"""

import logging
import os
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta

from broker.clock import SimClock
from broker.provider import FakeProvider
from broker.scheduler import MAX_NODES_PER_TEAM, Scheduler
from broker.store import Store

log = logging.getLogger(__name__)

# Long jumps are split into steps, so nodes and retries are handled on time.
TICK = timedelta(minutes=1)

# The clock moves and saves every second. A long jump may hold it up for a few.
UNHEALTHY_AFTER_SECONDS = 15


@dataclass(frozen=True)
class Settings:
    db_path: str = "broker.db"
    speed: float = 60  # simulated seconds per real second, 0 stops the clock
    idle_minutes: float = 10
    max_nodes_per_team: int = MAX_NODES_PER_TEAM
    seed: int = 1
    start_time: str = "2025-03-03T00:00:00+00:00"  # only used for a new database

    def __post_init__(self):
        if self.speed < 0 or self.idle_minutes < 0 or self.max_nodes_per_team < 1:
            raise ValueError(f"invalid settings: {self}")

    @classmethod
    def from_env(cls) -> "Settings":
        """Each setting can be changed with a variable such as BROKER_IDLE_MINUTES."""
        values = {}
        for name, default in cls().__dict__.items():
            text = os.environ.get(f"BROKER_{name.upper()}")
            if text is not None:
                values[name] = type(default)(text)
        return cls(**values)


class Service:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.store = Store(settings.db_path)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_tick = time.monotonic()
        self._scheduler = self._new_scheduler()
        if self.store.load(self._scheduler):
            log.info(
                "event=state_restored jobs=%d nodes=%d sim_time=%s",
                len(self._scheduler.jobs),
                len(self._scheduler.provider.nodes),
                self._scheduler.clock.now.isoformat(),
            )
        else:
            self.store.save(self._scheduler)
            log.info("event=new_database path=%s", settings.db_path)

    def _new_scheduler(self) -> Scheduler:
        clock = SimClock(datetime.fromisoformat(self.settings.start_time))
        return Scheduler(
            clock,
            FakeProvider(clock, seed=self.settings.seed),
            max_nodes_per_team=self.settings.max_nodes_per_team,
            idle_timeout=timedelta(minutes=self.settings.idle_minutes),
        )

    @contextmanager
    def read(self) -> Iterator[Scheduler]:
        with self._lock:
            yield self._scheduler

    @contextmanager
    def change(self) -> Iterator[Scheduler]:
        with self._lock:
            yield self._scheduler
            self._scheduler.tick()
            self._save()

    def advance(self, duration: timedelta) -> None:
        """Move simulated time forward."""
        with self._lock:
            clock = self._scheduler.clock
            end = clock.now + duration
            while clock.now < end:
                clock.advance_to(min(clock.now + TICK, end))
                self._scheduler.tick()
            self._save()

    def _save(self) -> None:
        try:
            self.store.save(self._scheduler)
        except sqlite3.Error as error:
            log.error("event=save_failed error=%s", error)
            # Memory is now ahead of the disk. Go back to what was really saved.
            restored = self._new_scheduler()
            self.store.load(restored)
            self._scheduler = restored
            raise

    def start(self) -> None:
        if self.settings.speed > 0:
            self._thread = threading.Thread(target=self._run_clock, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join()
        with self._lock:
            self.store.close()

    def is_healthy(self) -> bool:
        """False if time has stopped moving, for example because saving fails."""
        return self.seconds_since_tick() < UNHEALTHY_AFTER_SECONDS

    def seconds_since_tick(self) -> float:
        """Always 0 when the clock is stopped on purpose."""
        return time.monotonic() - self._last_tick if self.settings.speed > 0 else 0.0

    def _run_clock(self) -> None:
        while not self._stop.wait(1):
            try:
                self.advance(timedelta(seconds=self.settings.speed))
                self._last_tick = time.monotonic()
            except Exception:
                log.exception("tick failed, trying again in a second")
