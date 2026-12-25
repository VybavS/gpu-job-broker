"""Saves the whole state in one SQLite file, so a restart loses nothing.

Every save is one transaction: after a crash the file holds the state of the last
completed save, never half of one. The fake cloud is saved in the same file, which
stands in for a real cloud that keeps its machines while this service is down.
"""

import sqlite3
from datetime import datetime

from broker.models import NODE_TYPES, Job, JobState, Node, NodeState, Priority
from broker.scheduler import Scheduler

SCHEMA_VERSION = 1

SCHEMA = f"""
BEGIN;
CREATE TABLE jobs (
    id TEXT PRIMARY KEY,
    team TEXT NOT NULL,
    gpus INTEGER NOT NULL,
    estimated_minutes INTEGER NOT NULL,
    priority INTEGER NOT NULL,
    submitted_at TEXT NOT NULL,
    state TEXT NOT NULL,
    node_id TEXT,
    started_at TEXT,
    finished_at TEXT,
    client_key TEXT,
    UNIQUE (team, client_key)
);
CREATE TABLE nodes (
    id TEXT PRIMARY KEY,
    type TEXT NOT NULL,
    team TEXT,
    launched_at TEXT NOT NULL,
    state TEXT NOT NULL,
    ready_at TEXT,
    ended_at TEXT,
    boot_due_at TEXT,
    boot_result TEXT
);
CREATE TABLE state (name TEXT PRIMARY KEY, value TEXT);
PRAGMA user_version = {SCHEMA_VERSION};
COMMIT;
"""


def to_text(moment: datetime | None) -> str | None:
    return moment.isoformat() if moment else None


def to_time(text: str | None) -> datetime | None:
    return datetime.fromisoformat(text) if text else None


class Store:
    def __init__(self, path: str):
        # Any request thread may use the connection, but the service allows one at a time.
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        version = self.db.execute("PRAGMA user_version").fetchone()[0]
        if version == 0:
            self.db.executescript(SCHEMA)
        elif version != SCHEMA_VERSION:
            self.db.close()
            raise RuntimeError(f"{path} has schema {version}, expected {SCHEMA_VERSION}")
        self._saved: dict[tuple, tuple] = {}  # rows already in the file

    def close(self) -> None:
        self.db.close()

    def save(self, scheduler: Scheduler) -> None:
        """Write everything that changed since the last save, in one transaction."""
        rows = self._rows(scheduler)
        changed = {key: row for key, row in rows.items() if self._saved.get(key) != row}
        with self.db:
            for (table, row_id), row in changed.items():
                # Not REPLACE INTO: if two jobs ever had the same client key, it
                # would silently delete one of them instead of raising an error.
                id_column = "name" if table == "state" else "id"
                self.db.execute(f"DELETE FROM {table} WHERE {id_column} = ?", (row_id,))
                marks = ", ".join("?" * len(row))
                self.db.execute(f"INSERT INTO {table} VALUES ({marks})", row)
        self._saved = rows

    def load(self, scheduler: Scheduler) -> bool:
        """Fill a new scheduler with the saved state. False if nothing was saved."""
        state = dict(self.db.execute("SELECT name, value FROM state").fetchall())
        if not state:
            return False
        provider = scheduler.provider
        scheduler.clock.restore(to_time(state["now"]))
        scheduler.launch_failures = int(state["launch_failures"])
        scheduler.retry_launch_at = to_time(state["retry_launch_at"])
        provider.seed = int(state["provider_seed"])
        provider.attempts = int(state["provider_attempts"])
        provider.outage_until = to_time(state["provider_outage_until"])

        # Sorting by length first puts job-2 before job-10.
        for row in self.db.execute("SELECT * FROM jobs ORDER BY length(id), id"):
            job = Job(
                id=row["id"],
                team=row["team"],
                gpus=row["gpus"],
                estimated_minutes=row["estimated_minutes"],
                priority=Priority(row["priority"]),
                submitted_at=to_time(row["submitted_at"]),
                state=JobState(row["state"]),
                node_id=row["node_id"],
                started_at=to_time(row["started_at"]),
                finished_at=to_time(row["finished_at"]),
                client_key=row["client_key"],
            )
            scheduler.add(job)
        for row in self.db.execute("SELECT * FROM nodes ORDER BY length(id), id"):
            provider.nodes[row["id"]] = Node(
                id=row["id"],
                type=NODE_TYPES[row["type"]],
                team=row["team"],
                launched_at=to_time(row["launched_at"]),
                state=NodeState(row["state"]),
                ready_at=to_time(row["ready_at"]),
                ended_at=to_time(row["ended_at"]),
            )
            if row["boot_due_at"]:
                provider.boot_plan[row["id"]] = (
                    to_time(row["boot_due_at"]),
                    NodeState(row["boot_result"]),
                )
        self._saved = self._rows(scheduler)
        return True

    @staticmethod
    def _rows(scheduler: Scheduler) -> dict[tuple, tuple]:
        """The whole state as rows, with values in the same order as the columns."""
        provider = scheduler.provider
        state = {
            "now": to_text(scheduler.clock.now),
            "launch_failures": str(scheduler.launch_failures),
            "retry_launch_at": to_text(scheduler.retry_launch_at),
            "provider_seed": str(provider.seed),
            "provider_attempts": str(provider.attempts),
            "provider_outage_until": to_text(provider.outage_until),
        }
        rows: dict[tuple, tuple] = {("state", k): (k, v) for k, v in state.items()}
        for j in scheduler.jobs.values():
            rows["jobs", j.id] = (
                j.id, j.team, j.gpus, j.estimated_minutes, int(j.priority),
                to_text(j.submitted_at), j.state.value, j.node_id,
                to_text(j.started_at), to_text(j.finished_at), j.client_key,
            )
        for n in provider.nodes.values():
            due, result = provider.boot_plan.get(n.id, (None, None))
            rows["nodes", n.id] = (
                n.id, n.type.name, n.team, to_text(n.launched_at), n.state.value,
                to_text(n.ready_at), to_text(n.ended_at),
                to_text(due), result.value if result else None,
            )
        return rows
