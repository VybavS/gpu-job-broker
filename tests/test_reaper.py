from datetime import datetime, timedelta, timezone

import pytest

from broker.clock import SimClock
from broker.models import JobState, NodeState
from broker.provider import FakeProvider
from broker.scheduler import Scheduler

START = datetime(2025, 3, 3, tzinfo=timezone.utc)


def make_scheduler(**settings):
    clock = SimClock(START)
    provider = FakeProvider(clock, never_ready_rate=0, outage_rate=0)
    return Scheduler(clock, provider, **settings)


def advance(scheduler, **duration):
    scheduler.clock.advance(timedelta(**duration))
    scheduler.tick()


def running_job(scheduler, team="nlp", gpus=1):
    job = scheduler.submit(team, gpus, 30)
    scheduler.tick()
    advance(scheduler, minutes=8)
    assert job.state is JobState.RUNNING
    return job, scheduler.provider.nodes[job.node_id]


@pytest.mark.parametrize("timeout", [0, 10, 25])
def test_idle_node_is_terminated_after_the_configured_time(timeout):
    scheduler = make_scheduler(idle_timeout=timedelta(minutes=timeout))
    job, node = running_job(scheduler)
    scheduler.finish(job.id, JobState.SUCCEEDED)
    advance(scheduler, minutes=timeout)
    assert node.state is NodeState.READY  # exactly N minutes is not more than N
    advance(scheduler, seconds=1)
    assert node.state is NodeState.TERMINATED
    assert node.ended_at == scheduler.clock.now


def test_busy_node_is_never_terminated():
    scheduler = make_scheduler()
    job, node = running_job(scheduler)
    for _ in range(48):
        advance(scheduler, hours=1)
    assert node.state is NodeState.READY and job.state is JobState.RUNNING


def test_a_new_job_resets_the_idle_time():
    scheduler = make_scheduler()
    first, node = running_job(scheduler)
    scheduler.finish(first.id, JobState.SUCCEEDED)
    advance(scheduler, minutes=9)
    second = scheduler.submit("nlp", 1, 30)
    scheduler.tick()
    assert second.node_id == node.id

    advance(scheduler, minutes=30)
    scheduler.finish(second.id, JobState.SUCCEEDED)
    advance(scheduler, minutes=9)
    assert node.state is NodeState.READY


def test_a_job_that_arrives_late_still_uses_the_idle_node():
    scheduler = make_scheduler()
    first, node = running_job(scheduler)
    scheduler.finish(first.id, JobState.SUCCEEDED)
    scheduler.clock.advance(timedelta(minutes=30))  # no tick has run meanwhile
    second = scheduler.submit("nlp", 1, 30)
    scheduler.tick()
    assert second.node_id == node.id


def test_node_whose_job_was_cancelled_before_it_started_is_terminated():
    scheduler = make_scheduler()
    job = scheduler.submit("nlp", 1, 30)
    scheduler.tick()
    scheduler.cancel(job.id)
    advance(scheduler, minutes=8)
    [node] = scheduler.provider.nodes.values()
    assert scheduler.idle_since(node) == node.ready_at
    advance(scheduler, minutes=11)
    assert node.state is NodeState.TERMINATED


def test_idle_node_is_released_early_when_another_team_needs_the_slot():
    scheduler = make_scheduler(max_nodes_per_team=10)
    jobs = [scheduler.submit("nlp", 8, 30) for _ in range(10)]
    scheduler.tick()
    advance(scheduler, minutes=8)
    scheduler.submit("vision", 1, 30)
    scheduler.tick()
    alive = scheduler.provider.alive_nodes
    assert {n.team for n in alive()} == {"nlp"}  # all busy, so vision waits

    scheduler.finish(jobs[3].id, JobState.SUCCEEDED)
    scheduler.tick()
    assert scheduler.provider.nodes[jobs[3].node_id].state is NodeState.TERMINATED
    assert [n.team for n in alive()].count("vision") == 1
    assert sum(j.state is JobState.RUNNING for j in jobs) == 9  # nobody was interrupted


def test_everything_is_shut_down_after_the_work_is_done():
    scheduler = make_scheduler()
    for _ in range(166):
        scheduler.submit("vision", 1, 30)
    scheduler.tick()
    for _ in range(300):
        advance(scheduler, minutes=1)
        for job in scheduler.jobs.values():
            if job.state is JobState.RUNNING:
                if scheduler.clock.now - job.started_at >= timedelta(minutes=30):
                    scheduler.finish(job.id, JobState.SUCCEEDED)
    assert all(j.state is JobState.SUCCEEDED for j in scheduler.jobs.values())
    assert scheduler.provider.alive_nodes() == []
