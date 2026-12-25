"""Jobs, nodes and the states they can be in. No scheduling logic lives here."""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum, IntEnum

ALLOWED_GPUS = (1, 2, 4, 8)


class Priority(IntEnum):
    LOW = 0
    NORMAL = 1
    HIGH = 2


class JobState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


# Every legal move. A state with no moves is final.
JOB_TRANSITIONS = {
    JobState.QUEUED: {JobState.RUNNING, JobState.CANCELLED},
    JobState.RUNNING: {JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED},
    JobState.SUCCEEDED: set(),
    JobState.FAILED: set(),
    JobState.CANCELLED: set(),
}


class InvalidTransition(Exception):
    """The job cannot move from its current state to the requested one."""


@dataclass
class Job:
    id: str
    team: str
    gpus: int
    estimated_minutes: int
    priority: Priority
    submitted_at: datetime
    state: JobState = JobState.QUEUED
    node_id: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    client_key: str | None = None  # chosen by the client to make retries safe

    def __post_init__(self):
        if not self.team.strip():
            raise ValueError("team is required")
        if self.gpus not in ALLOWED_GPUS:
            raise ValueError(f"gpus must be one of {ALLOWED_GPUS}, got {self.gpus}")
        if self.estimated_minutes <= 0:
            raise ValueError("estimated_minutes must be positive")

    @property
    def is_finished(self) -> bool:
        return not JOB_TRANSITIONS[self.state]

    def start(self, node_id: str, now: datetime) -> None:
        self._move_to(JobState.RUNNING)
        self.node_id = node_id
        self.started_at = now

    def finish(self, state: JobState, now: datetime) -> None:
        """End the job as succeeded, failed or cancelled."""
        if JOB_TRANSITIONS[state]:
            raise InvalidTransition(f"{state.value} is not a final state")
        self._move_to(state)
        self.finished_at = now

    def _move_to(self, state: JobState) -> None:
        if state not in JOB_TRANSITIONS[self.state]:
            raise InvalidTransition(f"job {self.id}: {self.state.value} -> {state.value}")
        self.state = state


@dataclass(frozen=True)
class NodeType:
    name: str
    gpus: int
    price_per_hour: float


NODE_TYPES = {
    t.name: t
    for t in (
        NodeType("gpu-s", 1, 1.00),
        NodeType("gpu-m", 4, 4.50),
        NodeType("gpu-l", 8, 8.50),
    )
}


class NodeState(str, Enum):
    STARTING = "starting"
    READY = "ready"
    FAILED = "failed"  # never became ready
    TERMINATED = "terminated"


@dataclass
class Node:
    id: str
    type: NodeType
    launched_at: datetime  # billing starts here, not when the node is ready
    team: str | None = None  # the only team that ever uses this node
    state: NodeState = NodeState.STARTING
    ready_at: datetime | None = None
    ended_at: datetime | None = None
