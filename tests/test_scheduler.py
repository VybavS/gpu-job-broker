from datetime import datetime, timedelta, timezone
from random import Random

import pytest

from broker.clock import SimClock
from broker.models import InvalidTransition, JobState
from broker.provider import FakeProvider
from broker.scheduler import Scheduler

START = datetime(2025, 3, 3, tzinfo=timezone.utc)


@pytest.fixture
def scheduler():
    clock = SimClock(START)
    provider = FakeProvider(clock, never_ready_rate=0, outage_rate=0)
    # These tests are about placement, so idle nodes are kept.
    return Scheduler(clock, provider, idle_timeout=timedelta(days=1))


def ready_node(scheduler, team, type_name):
    node = scheduler.launch_for(team, type_name)
    scheduler.clock.advance(timedelta(minutes=8))
    scheduler.provider.refresh()
    return node


def test_job_waits_until_the_node_is_ready(scheduler):
    node = scheduler.launch_for("nlp", "gpu-s")
    job = scheduler.submit("nlp", 1, 30)
    scheduler.tick()
    assert job.state is JobState.QUEUED

    scheduler.clock.advance(timedelta(minutes=8))
    scheduler.tick()
    assert job.state is JobState.RUNNING
    assert job.node_id == node.id
    assert job.started_at == START + timedelta(minutes=8)


def test_same_team_shares_a_node_until_it_is_full(scheduler):
    ready_node(scheduler, "nlp", "gpu-m")
    jobs = [scheduler.submit("nlp", 2, 30) for _ in range(3)]
    scheduler.tick()
    assert [j.state for j in jobs] == [JobState.RUNNING, JobState.RUNNING, JobState.QUEUED]


@pytest.mark.parametrize("how", ["finish", "cancel"])
def test_gpus_are_reused_after_a_job_ends(scheduler, how):
    ready_node(scheduler, "nlp", "gpu-s")
    first, second = scheduler.submit("nlp", 1, 30), scheduler.submit("nlp", 1, 30)
    scheduler.tick()
    if how == "finish":
        scheduler.finish(first.id, JobState.SUCCEEDED)
    else:
        scheduler.cancel(first.id)
    scheduler.tick()
    assert second.state is JobState.RUNNING


def test_another_team_never_gets_the_node_even_when_it_is_idle(scheduler):
    ready_node(scheduler, "nlp", "gpu-l")
    first = scheduler.submit("nlp", 1, 30)
    other = scheduler.submit("vision", 1, 30)
    scheduler.tick()
    assert other.state is JobState.QUEUED

    scheduler.finish(first.id, JobState.SUCCEEDED)
    scheduler.tick()
    assert other.state is JobState.QUEUED


def test_fullest_node_that_fits_is_chosen(scheduler):
    ready_node(scheduler, "nlp", "gpu-l")
    small = ready_node(scheduler, "nlp", "gpu-m")
    job = scheduler.submit("nlp", 2, 30)
    scheduler.tick()
    assert job.node_id == small.id


def test_a_job_that_does_not_fit_does_not_block_smaller_ones(scheduler):
    ready_node(scheduler, "nlp", "gpu-m")
    big, small = scheduler.submit("nlp", 8, 30), scheduler.submit("nlp", 1, 30)
    scheduler.tick()
    assert (big.state, small.state) == (JobState.QUEUED, JobState.RUNNING)


def test_cancelled_queued_job_never_starts(scheduler):
    job = scheduler.submit("nlp", 1, 30)
    scheduler.cancel(job.id)
    ready_node(scheduler, "nlp", "gpu-s")
    scheduler.tick()
    assert job.state is JobState.CANCELLED and job.started_at is None
    with pytest.raises(InvalidTransition):
        scheduler.cancel(job.id)


def test_rejected_job_is_not_stored(scheduler):
    with pytest.raises(ValueError):
        scheduler.submit("nlp", 3, 30)
    assert scheduler.jobs == {}


def test_random_workload_never_breaks_capacity_or_isolation(scheduler):
    rng = Random(1)
    teams = ["nlp", "vision", "speech"]
    for i in range(9):
        ready_node(scheduler, teams[i % 3], ["gpu-s", "gpu-m", "gpu-l"][i // 3])
    for _ in range(300):
        scheduler.submit(rng.choice(teams), rng.choice([1, 2, 4, 8]), 30)
        running = [j for j in scheduler.jobs.values() if j.state is JobState.RUNNING]
        if running and rng.random() < 0.5:
            scheduler.finish(rng.choice(running).id, JobState.SUCCEEDED)
        scheduler.tick()
        for node in scheduler.provider.alive_nodes():
            assert scheduler.free_gpus(node) >= 0
            assert all(j.team == node.team for j in scheduler.running_on(node))
    assert sum(j.state is JobState.SUCCEEDED for j in scheduler.jobs.values()) > 50
