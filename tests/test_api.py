import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from broker import __version__
from broker.api import create_app
from broker.service import Settings

JOB = {"team": "nlp", "gpus": 2, "estimated_minutes": 30}


@pytest.fixture
def settings(tmp_path):
    # Speed 0: time moves only through /time/advance.
    return Settings(db_path=str(tmp_path / "broker.db"), speed=0)


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as client:
        yield client


def advance(client, minutes):
    assert client.post("/time/advance", json={"minutes": minutes}).status_code == 200


def test_a_job_from_submission_to_the_bill(client):
    response = client.post("/jobs", json=JOB)
    assert response.status_code == 201
    job = response.json()
    assert (job["state"], job["priority"]) == ("queued", "normal")
    assert [j["id"] for j in client.get("/queue").json()["nlp"]] == [job["id"]]
    [node] = client.get("/nodes").json()
    assert (node["type"], node["state"], node["team"]) == ("gpu-m", "starting", "nlp")

    advance(client, 10)
    assert client.get(f"/jobs/{job['id']}").json()["state"] == "running"
    assert client.get("/queue").json() == {}
    [node] = client.get("/nodes").json()
    assert (node["free_gpus"], node["running_jobs"]) == (2, [job["id"]])

    advance(client, 50)
    done = client.post(f"/jobs/{job['id']}/finish", json={"outcome": "succeeded"})
    assert done.json()["state"] == "succeeded"
    advance(client, 60)
    assert client.get("/nodes").json() == []
    assert len(client.get("/nodes?include_ended=true").json()) == 1

    costs = client.get("/costs").json()
    assert costs["total_cost"] == costs["teams"]["nlp"]["total_cost"] > 4.50
    assert 0 < costs["teams"]["nlp"]["used_percent"] < 50  # 2 of 4 GPUs, plus idle time
    first_hour = client.get("/costs?start=2025-03-03T00:00:00Z&end=2025-03-03T01:00:00Z")
    assert first_hour.json()["total_cost"] == 4.50


def test_repeated_client_key(client):
    keyed = {**JOB, "client_key": "abc"}
    first, again = client.post("/jobs", json=keyed), client.post("/jobs", json=keyed)
    assert (first.status_code, again.status_code) == (201, 200)
    assert first.json()["id"] == again.json()["id"]
    assert client.post("/jobs", json={**keyed, "gpus": 4}).status_code == 409


def test_many_clients_at_once_with_the_same_key_create_one_job(client):
    with ThreadPoolExecutor(20) as pool:
        replies = list(pool.map(
            lambda _: client.post("/jobs", json={**JOB, "client_key": "abc"}), range(60)
        ))
    assert {r.json()["id"] for r in replies} == {"job-1"}
    assert [r.status_code for r in replies].count(201) == 1


@pytest.mark.parametrize("change", [
    {"gpus": 3}, {"gpus": 16}, {"estimated_minutes": 0}, {"team": ""}, {"team": "NLP"},
    {"priority": "urgent"}, {"gpu": 1}, {"estimated_minutes": 10**30},
])
def test_invalid_jobs_are_refused(client, change):
    assert client.post("/jobs", json={**JOB, **change}).status_code == 422
    assert client.get("/queue").json() == {}


def test_cancel_queued_and_running(client):
    queued = client.post("/jobs", json=JOB).json()["id"]
    assert client.post(f"/jobs/{queued}/cancel").json()["state"] == "cancelled"
    assert client.post(f"/jobs/{queued}/cancel").status_code == 409

    running = client.post("/jobs", json=JOB).json()["id"]
    advance(client, 10)
    assert client.get(f"/jobs/{running}").json()["state"] == "running"
    assert client.post(f"/jobs/{running}/cancel").json()["state"] == "cancelled"


def test_a_queued_job_cannot_be_finished(client):
    job = client.post("/jobs", json=JOB).json()["id"]
    assert client.post(f"/jobs/{job}/finish", json={"outcome": "failed"}).status_code == 409


def test_unknown_job_is_404(client):
    assert client.get("/jobs/nope").status_code == 404
    assert client.post("/jobs/nope/cancel").status_code == 404


@pytest.mark.parametrize("window", [
    "start=2025-03-04T00:00:00Z&end=2025-03-03T00:00:00Z", "start=2025-03-03T00:00:00",
])
def test_bad_cost_windows_are_refused(client, window):
    assert client.get(f"/costs?{window}").status_code == 422


def test_restart_keeps_jobs_nodes_time_and_costs(settings):
    paths = ["/jobs/job-1", "/nodes", "/queue", "/costs", "/time"]
    with TestClient(create_app(settings)) as client:
        client.post("/jobs", json=JOB)
        advance(client, 25)
        client.post("/jobs", json={**JOB, "gpus": 8})
        before = [client.get(path).json() for path in paths]
    with TestClient(create_app(settings)) as client:
        assert [client.get(path).json() for path in paths] == before


def test_a_job_that_could_not_be_saved_is_not_kept(settings):
    app = create_app(settings)
    with TestClient(app, raise_server_exceptions=False) as client:
        client.post("/jobs", json=JOB)
        store = app.state.service.store
        real_save = store.save

        def disk_full(scheduler):
            raise sqlite3.OperationalError("database or disk is full")

        store.save = disk_full
        assert client.post("/jobs", json=JOB).status_code == 500
        store.save = real_save
        assert client.get("/jobs/job-1").status_code == 200
        assert client.get("/jobs/job-2").status_code == 404
        assert client.post("/jobs", json=JOB).json()["id"] == "job-2"


def test_time_moves_by_itself(tmp_path):
    settings = Settings(db_path=str(tmp_path / "broker.db"), speed=600)
    with TestClient(create_app(settings)) as client:
        job = client.post("/jobs", json=JOB).json()["id"]
        deadline = time.monotonic() + 10
        while client.get(f"/jobs/{job}").json()["state"] != "running":
            assert time.monotonic() < deadline
            time.sleep(0.1)


def test_health_fails_when_saving_fails_and_recovers(settings, monkeypatch):
    monkeypatch.setattr("broker.service.UNHEALTHY_AFTER_SECONDS", 1.5)
    app = create_app(replace(settings, speed=60))
    with TestClient(app) as client:
        assert client.get("/healthz").json() == {"healthy": True, "version": __version__}
        store = app.state.service.store
        real_save = store.save

        def disk_full(scheduler):
            raise sqlite3.OperationalError("database or disk is full")

        store.save = disk_full
        time.sleep(2.7)
        assert client.get("/healthz").status_code == 503
        store.save = real_save
        time.sleep(1.2)
        assert client.get("/healthz").status_code == 200


def test_health_with_a_stopped_clock(client):
    assert client.get("/healthz").status_code == 200


def test_settings_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("BROKER_IDLE_MINUTES", "3")
    monkeypatch.setenv("BROKER_MAX_NODES_PER_TEAM", "4")
    settings = Settings.from_env()
    assert (settings.idle_minutes, settings.max_nodes_per_team) == (3, 4)
    monkeypatch.setenv("BROKER_SPEED", "-1")
    with pytest.raises(ValueError):
        Settings.from_env()
