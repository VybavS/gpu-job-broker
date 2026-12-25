from datetime import timedelta
from pathlib import Path

import pytest

from broker.clock import SimClock
from broker.models import JobState
from broker.provider import FakeProvider
from broker.replay import (
    FirstComeFirstServed,
    load_trace,
    percentile,
    replay,
    waits_by_team,
)
from broker.scheduler import Scheduler

TRACE = Path(__file__).parent.parent / "data" / "01a_trace.csv"
HEADER = "submitted_at,team,gpus,estimated_minutes,actual_minutes,priority,outcome\n"


def load(tmp_path, *lines):
    path = tmp_path / "trace.csv"
    path.write_text(HEADER + "\n".join(lines), encoding="utf-8")
    return load_trace(str(path))


def run(jobs, policy=Scheduler, **provider_settings):
    clock = SimClock(jobs[0].submitted_at)
    scheduler = policy(clock, FakeProvider(clock, **provider_settings))
    replay(jobs, scheduler)
    return scheduler


def test_bad_rows_are_left_out_and_reported(tmp_path):
    trace = load(
        tmp_path,
        "2025-03-03T10:00:00Z,nlp,1,30,20,normal,succeeded",
        "2025-03-03T10:00:00Z,nlp,3,30,20,normal,succeeded",
        "2025-03-03T10:00:00Z,nlp,1,30,0,normal,succeeded",
        "2025-03-03T10:00:00,nlp,1,30,20,normal,succeeded",
        "yesterday,nlp,1,30,20,normal,succeeded",
        "2025-03-03T10:00:00Z,nlp,1,30,20,urgent,succeeded",
        "2025-03-03T10:00:00Z,nlp,1",
    )
    assert len(trace.jobs) == 1
    assert [p.split(":")[0] for p in trace.problems] == [f"line {n}" for n in range(3, 9)]


def test_repeats_are_found_across_time_zones_but_near_repeats_are_kept(tmp_path):
    trace = load(
        tmp_path,
        "2025-03-05T18:01:00Z,nlp,2,60,22,normal,succeeded",
        "2025-03-05T19:01:00+01:00,nlp,2,60,22,normal,succeeded",
        "2025-03-05T18:01:00Z,nlp,2,60,23,normal,succeeded",
    )
    assert len(trace.jobs) == 2
    assert trace.problems == ["line 3: repeats line 2"]


def test_jobs_are_sorted_by_real_time(tmp_path):
    trace = load(
        tmp_path,
        "2025-03-03T10:00:00Z,late,1,30,20,normal,succeeded",
        "2025-03-03T10:30:00+01:00,early,1,30,20,normal,succeeded",
    )
    assert [job.team for job in trace.jobs] == ["early", "late"]


def test_wait_is_startup_time_and_the_job_runs_for_its_actual_minutes(tmp_path):
    trace = load(tmp_path, "2025-03-03T10:00:00Z,nlp,1,30,45,normal,failed")
    scheduler = run(trace.jobs, outage_rate=0, never_ready_rate=0)
    [job], [node] = scheduler.jobs.values(), scheduler.provider.nodes.values()
    assert job.state is JobState.FAILED
    assert job.finished_at - job.started_at == timedelta(minutes=45)
    # The job starts on the first tick after the node is ready.
    assert timedelta(0) <= job.started_at - node.ready_at < timedelta(minutes=1)
    assert 4 <= waits_by_team(scheduler)["nlp"][0] <= 9


def test_the_real_week_is_replayed_completely():
    trace = load_trace(str(TRACE))
    repeats = [p for p in trace.problems if "repeats" in p]
    assert (len(trace.jobs), len(repeats), len(trace.problems)) == (478, 14, 16)

    scheduler = run(trace.jobs)
    assert scheduler.provider.alive_nodes() == []
    expected = sorted((j.team, j.gpus, j.actual_minutes, j.outcome) for j in trace.jobs)
    replayed = sorted(
        (j.team, j.gpus, (j.finished_at - j.started_at) / timedelta(minutes=1), j.state)
        for j in scheduler.jobs.values()
    )
    assert replayed == expected


def test_percentiles_are_real_values():
    assert [percentile([4, 1, 3, 2], p) for p in (0, 50, 90, 100)] == [1, 2, 4, 4]


def test_a_missing_file_is_an_error():
    with pytest.raises(FileNotFoundError):
        load_trace("missing.csv")


def test_a_burst_delays_other_teams_only_without_fairness(tmp_path):
    burst = ["2025-03-03T10:00:00Z,vision,8,60,%d,normal,succeeded" % (60 + i) for i in range(30)]
    trace = load(tmp_path, *burst, "2025-03-03T10:05:00Z,nlp,1,30,20,normal,succeeded")
    good_cloud = {"outage_rate": 0, "never_ready_rate": 0}
    fair = waits_by_team(run(trace.jobs, **good_cloud))
    fcfs = waits_by_team(run(trace.jobs, FirstComeFirstServed, **good_cloud))
    assert fair["nlp"][0] < 10
    assert fcfs["nlp"][0] > 60
