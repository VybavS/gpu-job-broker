import logging
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from broker.api import create_app, is_worth_logging
from broker.clock import SimClock
from broker.metrics import metrics_text
from broker.models import JobState
from broker.provider import FakeProvider
from broker.scheduler import Scheduler
from broker.service import Settings

START = datetime(2025, 3, 3, tzinfo=timezone.utc)


def make_scheduler(**cloud):
    clock = SimClock(START)
    cloud = {"never_ready_rate": 0, "outage_rate": 0, **cloud}
    return Scheduler(clock, FakeProvider(clock, **cloud))


def advance(scheduler, minutes):
    scheduler.clock.advance(timedelta(minutes=minutes))
    scheduler.tick()


def metrics(scheduler):
    lines = metrics_text(scheduler, 0).splitlines()
    return {k: float(v) for k, v in (x.rsplit(" ", 1) for x in lines if x[0] != "#")}


def test_a_waiting_then_running_then_finished_job():
    scheduler = make_scheduler()
    job = scheduler.submit("nlp", 1, 30)
    scheduler.tick()
    scheduler.clock.advance(timedelta(minutes=3))
    now = metrics(scheduler)
    assert now['broker_queued_jobs{team="nlp"}'] == 1
    assert now['broker_longest_wait_seconds{team="nlp"}'] == 180
    assert now['broker_nodes{state="starting"}'] == 1

    advance(scheduler, 5)
    now = metrics(scheduler)
    assert now['broker_queued_jobs{team="nlp"}'] == 0
    assert now['broker_longest_wait_seconds{team="nlp"}'] == 0
    assert now['broker_running_jobs{team="nlp"}'] == 1
    assert now['broker_nodes{state="busy"}'] == 1
    assert now['broker_overrunning_jobs{team="nlp"}'] == 0

    scheduler.clock.advance(timedelta(minutes=61))
    assert metrics(scheduler)['broker_overrunning_jobs{team="nlp"}'] == 1

    scheduler.finish(job.id, JobState.FAILED)
    now = metrics(scheduler)
    assert now['broker_finished_jobs_total{team="nlp",state="failed"}'] == 1
    assert now['broker_nodes{state="idle"}'] == 1
    assert now['broker_cost{team="nlp",kind="used"}'] > 0


@pytest.mark.parametrize("cloud, name", [
    ({"outage_rate": 1}, "broker_launch_failures_in_a_row"),
    ({"never_ready_rate": 1}, "broker_nodes_never_ready_total"),
])
def test_cloud_problems_are_visible(cloud, name):
    scheduler = make_scheduler(**cloud)
    scheduler.submit("nlp", 1, 30)
    scheduler.tick()
    advance(scheduler, 9)
    assert metrics(scheduler)[name] >= 1


def test_every_decision_is_logged(caplog):
    caplog.set_level(logging.INFO, logger="broker")
    scheduler = make_scheduler()
    job = scheduler.submit("nlp", 1, 30)
    scheduler.tick()
    advance(scheduler, 8)
    scheduler.finish(job.id, JobState.SUCCEEDED)
    advance(scheduler, 11)
    events = [message.split()[0] for message in caplog.messages]
    assert events == [
        "event=job_submitted", "event=node_launched", "event=job_started",
        "event=job_ended", "event=node_terminated",
    ]
    assert "job=job-1 team=nlp node=node-1 waited_minutes=8" in caplog.messages[2]
    assert "reason=idle" in caplog.messages[-1]


def test_missing_capacity_is_a_warning(caplog):
    scheduler = make_scheduler(outage_rate=1)
    scheduler.submit("nlp", 1, 30)
    scheduler.tick()
    [record] = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert "event=launch_refused" in record.message
    assert "retry_in_minutes=1" in record.message


def test_metrics_page(tmp_path):
    with TestClient(create_app(Settings(db_path=str(tmp_path / "b.db"), speed=0))) as client:
        response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "broker_seconds_since_last_tick 0" in response.text


@pytest.mark.parametrize("path, kept", [("/healthz", False), ("/metrics", False), ("/jobs", True)])
def test_routine_requests_are_not_logged(path, kept):
    record = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, f"GET {path}", None, None)
    assert is_worth_logging(record) is kept
