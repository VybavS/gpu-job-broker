from collections import Counter
from datetime import datetime, timedelta, timezone

import pytest

from broker.clock import SimClock
from broker.models import JobState, Priority
from broker.provider import FakeProvider
from broker.scheduler import Scheduler

START = datetime(2025, 3, 3, tzinfo=timezone.utc)
LOW, NORMAL, HIGH = Priority.LOW, Priority.NORMAL, Priority.HIGH


@pytest.fixture
def scheduler():
    clock = SimClock(START)
    return Scheduler(clock, FakeProvider(clock, never_ready_rate=0, outage_rate=0))


def advance(scheduler, **duration):
    scheduler.clock.advance(timedelta(**duration))
    scheduler.tick()


def nodes_per_team(scheduler):
    return Counter(n.team for n in scheduler.provider.alive_nodes())


def queue_of(scheduler, team="nlp"):
    return [job.id for job in scheduler.queues()[team]]


def fill_node(scheduler, type_name, job_sizes):
    """A ready node, already running jobs of these sizes."""
    scheduler.launch_for("nlp", type_name)
    jobs = [scheduler.submit("nlp", gpus, 30) for gpus in job_sizes]
    advance(scheduler, minutes=8)
    assert all(job.state is JobState.RUNNING for job in jobs)
    return jobs


def test_a_burst_cannot_take_every_node(scheduler):
    for _ in range(166):
        scheduler.submit("vision", 1, 30)
    scheduler.tick()
    assert nodes_per_team(scheduler) == {"vision": 8}

    late = scheduler.submit("nlp", 1, 30)
    scheduler.tick()
    advance(scheduler, minutes=8)
    assert late.state is JobState.RUNNING


def test_nodes_are_shared_evenly_when_teams_compete(scheduler):
    for team in ["vision", "nlp"]:  # vision asks first and for much more
        for _ in range({"vision": 20, "nlp": 5}[team]):
            scheduler.submit(team, 8, 30)
    scheduler.tick()
    assert nodes_per_team(scheduler) == {"vision": 5, "nlp": 5}


def test_team_holding_the_fewest_gpus_launches_first(scheduler):
    scheduler.launch_for("vision", "gpu-l")
    for _ in range(8):
        scheduler.launch_for("other", "gpu-s")
    # One slot is left. Vision asks first, but already holds a node.
    scheduler.submit("vision", 8, 30)
    scheduler.submit("vision", 8, 30)
    scheduler.submit("nlp", 1, 30)
    scheduler.tick()
    assert nodes_per_team(scheduler) == {"vision": 1, "other": 8, "nlp": 1}


def test_priority_orders_jobs_inside_a_team(scheduler):
    low = scheduler.submit("nlp", 1, 30, LOW)
    normal = scheduler.submit("nlp", 1, 30, NORMAL)
    high_1 = scheduler.submit("nlp", 1, 30, HIGH)
    high_2 = scheduler.submit("nlp", 1, 30, HIGH)
    assert queue_of(scheduler) == [high_1.id, high_2.id, normal.id, low.id]


def test_priority_gives_no_advantage_over_another_team(scheduler):
    for _ in range(9):
        scheduler.launch_for("other", "gpu-s")
    scheduler.submit("nlp", 1, 30, LOW)
    scheduler.submit("vision", 1, 30, HIGH)
    scheduler.tick()
    assert nodes_per_team(scheduler)["nlp"] == 1  # both hold nothing, nlp was first
    assert nodes_per_team(scheduler)["vision"] == 0


def test_high_priority_does_not_interrupt_a_running_job(scheduler):
    [running] = fill_node(scheduler, "gpu-s", [1])
    scheduler.submit("nlp", 1, 30, HIGH)
    scheduler.tick()
    assert running.state is JobState.RUNNING


def test_a_waiting_job_slowly_gains_priority(scheduler):
    low = scheduler.submit("nlp", 1, 30, LOW)
    scheduler.clock.advance(timedelta(hours=2))
    normal = scheduler.submit("nlp", 1, 30, NORMAL)
    assert queue_of(scheduler) == [low.id, normal.id]

    high = scheduler.submit("nlp", 1, 30, HIGH)
    assert queue_of(scheduler) == [high.id, low.id, normal.id]

    scheduler.clock.advance(timedelta(hours=2))
    new_high = scheduler.submit("nlp", 1, 30, HIGH)
    # All four now count as high, so the oldest goes first.
    assert queue_of(scheduler) == [low.id, normal.id, high.id, new_high.id]


def test_small_jobs_stop_overtaking_a_big_job_after_30_minutes(scheduler):
    scheduler.max_nodes_per_team = 1  # the big job can only use the existing node
    first, second = fill_node(scheduler, "gpu-l", [4, 4])
    big = scheduler.submit("nlp", 8, 30)

    scheduler.finish(first.id, JobState.SUCCEEDED)
    early = scheduler.submit("nlp", 4, 30)
    scheduler.tick()
    assert early.state is JobState.RUNNING  # fine: the big job has only just arrived

    advance(scheduler, minutes=30)
    scheduler.finish(second.id, JobState.SUCCEEDED)
    late = scheduler.submit("nlp", 4, 30)
    scheduler.tick()
    assert late.state is JobState.QUEUED  # its GPUs are being kept free

    scheduler.finish(early.id, JobState.SUCCEEDED)
    scheduler.tick()
    assert big.state is JobState.RUNNING and late.state is JobState.QUEUED


def small_nodes_and_a_queue(scheduler, queued):
    """The team is at its limit with two busy small nodes and more jobs waiting."""
    scheduler.max_nodes_per_team = 2
    for _ in range(2):
        scheduler.launch_for("nlp", "gpu-s")
    running = [scheduler.submit("nlp", 1, 30) for _ in range(2)]
    advance(scheduler, minutes=8)
    for _ in range(queued):
        scheduler.submit("nlp", 1, 30)
    scheduler.finish(running[0].id, JobState.SUCCEEDED)
    scheduler.tick()
    return running, sorted(n.type.name for n in scheduler.provider.alive_nodes())


def test_long_queue_replaces_a_small_node_without_interrupting_jobs(scheduler):
    running, node_types = small_nodes_and_a_queue(scheduler, queued=9)
    assert node_types == ["gpu-l", "gpu-s"]
    assert running[1].state is JobState.RUNNING


def test_short_queue_keeps_using_small_nodes(scheduler):
    _, node_types = small_nodes_and_a_queue(scheduler, queued=8)
    assert node_types == ["gpu-s", "gpu-s"]


def test_small_nodes_are_kept_during_an_outage_and_replaced_after_it(scheduler):
    other = scheduler.launch_for("vision", "gpu-s")
    scheduler.submit("vision", 1, 30)
    scheduler.submit("vision", 8, 30)  # needs a node, so the retry delay stays active
    scheduler.retry_launch_at = START + timedelta(minutes=20)
    running, node_types = small_nodes_and_a_queue(scheduler, queued=12)
    assert node_types == ["gpu-s", "gpu-s", "gpu-s"]

    advance(scheduler, minutes=12)  # the outage is over
    for job in scheduler.running_on(scheduler.provider.nodes[running[1].node_id]):
        scheduler.finish(job.id, JobState.SUCCEEDED)
    scheduler.tick()
    nlp_types = [n.type.name for n in scheduler.nodes_of("nlp")]
    assert "gpu-l" in nlp_types
    assert other.state.value == "ready"


def test_an_old_outage_does_not_stop_the_replacement_of_small_nodes(scheduler):
    # The team is at its limit, so no launch will ever succeed and clear the failure.
    scheduler.launch_failures = 1
    scheduler.retry_launch_at = START + timedelta(minutes=1)
    small_nodes_and_a_queue(scheduler, queued=20)
    for _ in range(3):
        advance(scheduler, minutes=1)
        for job in list(scheduler.unfinished.values()):
            if job.state is JobState.RUNNING:
                scheduler.finish(job.id, JobState.SUCCEEDED)
    assert "gpu-l" in [n.type.name for n in scheduler.nodes_of("nlp")]
