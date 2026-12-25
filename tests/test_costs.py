from datetime import datetime, timedelta, timezone
from random import Random

import pytest

from broker.clock import SimClock
from broker.costs import TeamCost, cost_report, node_cost
from broker.models import NODE_TYPES, Job, JobState, Node, NodeState, Priority
from broker.provider import FakeProvider
from broker.scheduler import Scheduler

T0 = datetime(2025, 3, 3, tzinfo=timezone.utc)


def at(minutes):
    return T0 + timedelta(minutes=minutes)


def make_node(id, team, type_name, launched, ended):
    return Node(id=id, type=NODE_TYPES[type_name], team=team, launched_at=at(launched),
                state=NodeState.TERMINATED, ended_at=None if ended is None else at(ended))


def make_job(team, gpus, node_id, started, finished, state=JobState.SUCCEEDED):
    return Job(id="j", team=team, gpus=gpus, estimated_minutes=30,
               priority=Priority.NORMAL, submitted_at=T0, state=state, node_id=node_id,
               started_at=at(started), finished_at=None if finished is None else at(finished))


def test_unused_time_is_paid_by_the_team_that_owns_the_node():
    # A gpu-m (4.50 per hour) for 2 hours. One job uses 2 of its 4 GPUs for 1 hour.
    nodes = [make_node("n1", "nlp", "gpu-m", 0, 120)]
    jobs = [make_job("nlp", 2, "n1", 30, 90)]
    report = cost_report(jobs, nodes, at(500))
    assert list(report) == ["nlp"]
    assert report["nlp"].gpu_hours == pytest.approx(2)
    assert report["nlp"].total_cost == pytest.approx(9.00)
    assert report["nlp"].used_cost == pytest.approx(2.25)
    assert report["nlp"].unused_cost == pytest.approx(6.75)
    assert report["nlp"].used_percent == pytest.approx(25)


def test_used_percent_without_any_cost_is_zero():
    assert TeamCost().used_percent == 0


@pytest.mark.parametrize("state", [JobState.FAILED, JobState.CANCELLED])
def test_failed_and_cancelled_jobs_count(state):
    nodes = [make_node("n1", "nlp", "gpu-s", 0, 60)]
    report = cost_report([make_job("nlp", 1, "n1", 0, 60, state)], nodes, at(60))
    assert report["nlp"].gpu_hours == pytest.approx(1)
    assert report["nlp"].unused_cost == pytest.approx(0)


def test_only_time_inside_the_window_counts():
    nodes = [make_node("n1", "nlp", "gpu-s", 0, 120), make_node("n2", "vision", "gpu-s", 0, 30)]
    jobs = [make_job("nlp", 1, "n1", 0, 90)]
    report = cost_report(jobs, nodes, at(500), start=at(60), end=at(180))
    assert list(report) == ["nlp"]  # vision's node had already ended
    assert report["nlp"].gpu_hours == pytest.approx(0.5)
    assert report["nlp"].total_cost == pytest.approx(1.00)


def test_running_job_and_node_count_up_to_now():
    nodes = [make_node("n1", "nlp", "gpu-s", 0, None)]
    jobs = [make_job("nlp", 1, "n1", 30, None, JobState.RUNNING)]
    report = cost_report(jobs, nodes, at(60))
    assert report["nlp"].total_cost == pytest.approx(1.00)
    assert report["nlp"].gpu_hours == pytest.approx(0.5)


def test_minimum_charge_is_unused_cost():
    report = cost_report([], [make_node("n1", "nlp", "gpu-s", 0, 3)], at(60))
    assert report["nlp"].unused_cost == pytest.approx(10 / 60)


def test_bad_windows_are_refused():
    with pytest.raises(ValueError):
        cost_report([], [], T0, start=at(10), end=at(10))
    with pytest.raises(ValueError):
        cost_report([], [], T0, start=datetime(2025, 3, 3))


def test_team_costs_add_up_to_the_provider_bill():
    clock = SimClock(T0)
    provider = FakeProvider(clock, seed=3, never_ready_rate=0.1, outage_rate=0.1)
    scheduler = Scheduler(clock, provider)
    rng = Random(1)
    for _ in range(1000):
        clock.advance(timedelta(minutes=1))
        if rng.random() < 0.2:
            scheduler.submit(rng.choice(["nlp", "vision", "speech"]), rng.choice([1, 2, 4, 8]), 30)
        for job in scheduler.jobs.values():
            if job.state is JobState.RUNNING and rng.random() < 0.03:
                scheduler.finish(job.id, JobState.SUCCEEDED)
        scheduler.tick()

    def report(**window):
        return cost_report(scheduler.jobs.values(), provider.nodes.values(), clock.now, **window)

    everything = report()
    bill = sum(node_cost(node, clock.now) for node in provider.nodes.values())
    assert bill > 50
    assert sum(team.total_cost for team in everything.values()) == pytest.approx(bill)
    assert all(team.unused_cost >= 0 for team in everything.values())

    # Two windows next to each other must add up, with nothing lost or counted twice.
    first, second = report(end=at(437)), report(start=at(437))
    for team, whole in everything.items():
        for field in ("gpu_hours", "used_cost", "unused_cost"):
            parts = getattr(first[team], field) + getattr(second[team], field)
            assert parts == pytest.approx(getattr(whole, field))
