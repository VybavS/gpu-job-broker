import pytest
from fastapi.testclient import TestClient

from broker import backup
from broker.api import create_app
from broker.service import Settings

JOB = {"team": "nlp", "gpus": 1, "estimated_minutes": 30}


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "broker.db"


def client(db_path):
    return TestClient(create_app(Settings(db_path=str(db_path), speed=0)))


def test_restore_brings_back_the_state_of_the_backup(db_path):
    with client(db_path) as api:
        api.post("/jobs", json=JOB)
        api.post("/time/advance", json={"minutes": 20})
        expected = [api.get(path).json() for path in ("/jobs/job-1", "/nodes", "/costs")]
        saved = backup.save(db_path)  # while the service is running
        api.post("/jobs/job-1/cancel")
        api.post("/jobs", json=JOB)

    replaced = backup.restore(saved, db_path)
    with client(db_path) as api:
        assert [api.get(p).json() for p in ("/jobs/job-1", "/nodes", "/costs")] == expected
        assert api.get("/jobs/job-2").status_code == 404

    # The replaced state is kept, in case the restore was a mistake.
    backup.restore(replaced, db_path)
    with client(db_path) as api:
        assert api.get("/jobs/job-2").status_code == 200


def test_a_damaged_backup_is_refused_and_changes_nothing(db_path, tmp_path):
    with client(db_path):
        pass
    before = db_path.read_bytes()
    damaged = tmp_path / "damaged.db"
    damaged.write_bytes(b"not a database" * 1000)
    with pytest.raises(SystemExit, match="not a usable database"):
        backup.restore(damaged, db_path)
    with pytest.raises(SystemExit, match="no such file"):
        backup.restore(tmp_path / "missing.db", db_path)
    assert db_path.read_bytes() == before


def test_only_the_newest_backups_are_kept(db_path):
    with client(db_path):
        pass
    saved = [backup.save(db_path) for _ in range(backup.KEEP + 2)]
    assert sorted((db_path.parent / "backups").iterdir()) == saved[2:]
