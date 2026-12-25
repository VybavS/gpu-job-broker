import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from broker.clock import SimClock
from broker.models import JobState, Priority
from broker.provider import FakeProvider
from broker.scheduler import KeyConflict, Scheduler
from broker.store import Store

START = datetime(2025, 3, 3, tzinfo=timezone.utc)
MINUTE = timedelta(minutes=1)


def new_scheduler():
    clock = SimClock(START)
    # An unreliable cloud, so outages and stuck nodes have to survive too.
    provider = FakeProvider(clock, seed=2, never_ready_rate=0.2, outage_rate=0.2)
    return Scheduler(clock, provider)


def everything(scheduler):
    provider = scheduler.provider
    return (
        scheduler.clock.now, scheduler.jobs, scheduler.unfinished, scheduler.launch_failures,
        scheduler.retry_launch_at, provider.nodes, provider.boot_plan,
        provider.attempts, provider.outage_until, provider.seed,
    )


def one_minute_of_work(scheduler, minute):
    if minute % 7 == 0:
        team = ["nlp", "vision", "speech"][minute % 3]
        scheduler.submit(team, [1, 2, 4, 8][minute % 4], 30, client_key=f"key-{minute}")
    scheduler.clock.advance(MINUTE)
    for job in scheduler.jobs.values():
        if job.state is JobState.RUNNING:
            if scheduler.clock.now - job.started_at >= 30 * MINUTE:
                scheduler.finish(job.id, JobState.SUCCEEDED)
    scheduler.tick()


def test_restarting_all_the_time_changes_nothing(tmp_path):
    never_stopped = new_scheduler()
    restarted = new_scheduler()
    path = tmp_path / "broker.db"
    store = Store(path)
    for minute in range(200):
        one_minute_of_work(never_stopped, minute)
        one_minute_of_work(restarted, minute)
        store.save(restarted)
        store.close()

        store = Store(path)
        restarted = new_scheduler()
        assert store.load(restarted)
        assert everything(restarted) == everything(never_stopped), minute
    states = {n.state.value for n in never_stopped.provider.nodes.values()}
    assert states >= {"ready", "terminated"}
    assert never_stopped.provider.attempts > len(never_stopped.provider.nodes)


def test_state_survives_a_process_that_dies_without_cleaning_up(tmp_path):
    path = tmp_path / "broker.db"
    script = """
import os, sys
sys.path.insert(0, sys.argv[2])
from test_store import *
scheduler, store = new_scheduler(), Store(sys.argv[1])
for minute in range(60):
    one_minute_of_work(scheduler, minute)
    store.save(scheduler)
scheduler.submit("nlp", 1, 30)  # never saved
os._exit(1)
"""
    tests = str(Path(__file__).parent)
    result = subprocess.run([sys.executable, "-c", script, str(path), tests])
    assert result.returncode == 1

    expected = new_scheduler()
    for minute in range(60):
        one_minute_of_work(expected, minute)
    restored = new_scheduler()
    assert Store(path).load(restored)
    assert everything(restored) == everything(expected)


def test_a_failed_save_leaves_the_previous_state(tmp_path):
    path = tmp_path / "broker.db"
    scheduler, store = new_scheduler(), Store(path)
    scheduler.submit("nlp", 1, 30, client_key="a")
    store.save(scheduler)

    scheduler.submit("nlp", 1, 30)
    broken = scheduler.submit("nlp", 1, 30)
    broken.client_key = "a"  # breaks the UNIQUE rule after job-2 was written
    with pytest.raises(sqlite3.IntegrityError):
        store.save(scheduler)

    restored = new_scheduler()
    Store(path).load(restored)
    assert list(restored.jobs) == ["job-1"]


def test_a_new_file_has_nothing_to_load(tmp_path):
    assert Store(tmp_path / "new.db").load(new_scheduler()) is False


def test_a_file_from_another_version_is_refused(tmp_path):
    path = tmp_path / "broker.db"
    store = Store(path)
    store.db.execute("PRAGMA user_version = 99")
    store.close()
    with pytest.raises(RuntimeError, match="schema 99"):
        Store(path)


def test_same_client_key_returns_the_same_job_even_after_a_restart(tmp_path):
    scheduler, store = new_scheduler(), Store(tmp_path / "broker.db")
    first = scheduler.submit("nlp", 1, 30, client_key="abc")
    assert scheduler.submit("nlp", 1, 30, client_key="abc") is first
    store.save(scheduler)

    restarted = new_scheduler()
    store.load(restarted)
    assert restarted.submit("nlp", 1, 30, client_key="abc").id == first.id
    assert len(restarted.jobs) == 1


def test_same_key_for_a_different_job_is_refused():
    scheduler = new_scheduler()
    scheduler.submit("nlp", 1, 30, client_key="abc")
    with pytest.raises(KeyConflict):
        scheduler.submit("nlp", 2, 30, client_key="abc")
    with pytest.raises(KeyConflict):
        scheduler.submit("nlp", 1, 30, Priority.HIGH, client_key="abc")
    assert len(scheduler.jobs) == 1


def test_keys_belong_to_one_team_and_are_optional():
    scheduler = new_scheduler()
    scheduler.submit("nlp", 1, 30, client_key="abc")
    scheduler.submit("vision", 1, 30, client_key="abc")
    scheduler.submit("nlp", 1, 30)
    scheduler.submit("nlp", 1, 30)
    assert len(scheduler.jobs) == 4
