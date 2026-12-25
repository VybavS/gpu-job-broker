from datetime import datetime, timedelta, timezone

import pytest

from broker.clock import SimClock
from broker.models import JobState, NodeState
from broker.provider import CapacityUnavailable, FakeProvider
from broker.scheduler import Scheduler

START = datetime(2025, 3, 3, tzinfo=timezone.utc)
MINUTE = timedelta(minutes=1)


def make_scheduler(**settings):
    clock = SimClock(START)
    settings = {"never_ready_rate": 0, "outage_rate": 0, **settings}
    return Scheduler(clock, FakeProvider(clock, **settings))


def run(scheduler, minutes):
    """Tick once a minute, as the running service will."""
    for _ in range(minutes):
        scheduler.clock.advance(MINUTE)
        scheduler.tick()


def alive_types(scheduler):
    return [n.type.name for n in scheduler.provider.alive_nodes()]


@pytest.mark.parametrize("jobs, expected", [
    ([1], ["gpu-s"]),
    ([2], ["gpu-m"]),
    ([4], ["gpu-m"]),
    ([8], ["gpu-l"]),
    ([1, 1, 2], ["gpu-m"]),
    ([1] * 9, ["gpu-l", "gpu-s"]),
    ([1, 8], ["gpu-l", "gpu-l"]),
])
def test_node_size_follows_the_waiting_jobs(jobs, expected):
    scheduler = make_scheduler()
    for gpus in jobs:
        scheduler.submit("nlp", gpus, 30)
    scheduler.tick()
    assert alive_types(scheduler) == expected


def test_job_starts_without_anyone_launching_a_node():
    scheduler = make_scheduler()
    job = scheduler.submit("nlp", 2, 30)
    scheduler.tick()
    run(scheduler, 8)
    assert job.state is JobState.RUNNING


def test_waiting_for_a_starting_node_does_not_launch_more():
    scheduler = make_scheduler()
    scheduler.submit("nlp", 1, 30)
    scheduler.tick()
    scheduler.tick()
    assert len(scheduler.provider.nodes) == 1


def test_each_team_gets_its_own_node():
    scheduler = make_scheduler()
    scheduler.submit("nlp", 1, 30)
    scheduler.submit("vision", 1, 30)
    scheduler.tick()
    assert {n.team for n in scheduler.provider.alive_nodes()} == {"nlp", "vision"}


def test_retries_wait_longer_while_there_is_no_capacity(monkeypatch):
    scheduler = make_scheduler()
    attempts = []

    def refuse(type_name):
        attempts.append((scheduler.clock.now - START) // MINUTE)
        raise CapacityUnavailable(type_name)

    monkeypatch.setattr(scheduler.provider, "launch_node", refuse)
    scheduler.submit("nlp", 1, 30)
    scheduler.tick()
    run(scheduler, 18)
    assert attempts == [0, 1, 3, 7, 12, 17]


def test_running_jobs_and_free_nodes_still_work_during_an_outage():
    scheduler = make_scheduler()
    first = scheduler.submit("nlp", 4, 30)
    scheduler.tick()
    run(scheduler, 8)
    scheduler.provider.outage_rate = 1
    second = scheduler.submit("nlp", 4, 30)
    scheduler.tick()
    assert scheduler.launch_failures == 1

    scheduler.finish(first.id, JobState.SUCCEEDED)
    scheduler.tick()
    assert second.state is JobState.RUNNING


def test_launching_recovers_and_the_delay_resets():
    scheduler = make_scheduler(outage_rate=1)
    job = scheduler.submit("nlp", 1, 30)
    scheduler.tick()
    scheduler.provider.outage_rate = 0
    run(scheduler, 30 + 5 + 8)  # longest outage, longest retry delay, longest startup
    assert job.state is JobState.RUNNING
    assert scheduler.launch_failures == 0 and scheduler.retry_launch_at is None


def test_node_that_never_becomes_ready_is_replaced_after_9_minutes():
    scheduler = make_scheduler(never_ready_rate=1)
    job = scheduler.submit("nlp", 1, 30)
    scheduler.tick()
    scheduler.provider.never_ready_rate = 0
    run(scheduler, 9)
    stuck, replacement = scheduler.provider.nodes.values()
    assert stuck.state is NodeState.TERMINATED
    assert replacement.state is NodeState.STARTING
    run(scheduler, 8)
    assert job.node_id == replacement.id


def test_node_limit_is_respected_and_does_not_delay_retries():
    scheduler = make_scheduler()
    for _ in range(12):
        scheduler.submit("nlp", 8, 30)
    scheduler.tick()
    assert alive_types(scheduler) == ["gpu-l"] * 10
    assert scheduler.retry_launch_at is None


@pytest.mark.parametrize("seed", [2, 3, 4, 5, 6])
def test_all_jobs_finish_even_with_a_very_unreliable_cloud(seed):
    scheduler = make_scheduler(outage_rate=0.3, never_ready_rate=0.3, seed=seed)
    for i in range(20):
        scheduler.submit("nlp", [1, 2, 4, 8][i % 4], 30)
    scheduler.tick()
    for _ in range(600):
        run(scheduler, 1)
        for job in list(scheduler.jobs.values()):
            if job.started_at and not job.is_finished:
                if scheduler.clock.now - job.started_at >= timedelta(minutes=30):
                    scheduler.finish(job.id, JobState.SUCCEEDED)
    assert {j.state for j in scheduler.jobs.values()} == {JobState.SUCCEEDED}
    # Check that the test really did hit bad nodes and refused launches.
    nodes = scheduler.provider.nodes.values()
    assert NodeState.TERMINATED in [n.state for n in nodes]
    assert scheduler.provider.attempts > len(nodes)
