"""Accepts jobs and places them on nodes.

Team isolation: a node belongs to one team from launch until it is terminated.
Security's rule covers a team's data, not only its running jobs, and data can
stay on a disk after a job ends. So an idle node is never passed to another team.

Fairness between teams: nodes belong to teams, so what teams compete for is the
right to launch one. The team holding the fewest GPUs goes first, and no team may
hold more than max_nodes_per_team nodes, so a burst cannot take every slot. When a
team has a long queue but cannot launch more nodes, its small ones make way for
large ones, because the limit counts nodes and not GPUs.

Priority orders jobs inside one team only. If it worked across teams, every team
would mark every job high. It never interrupts a running job.
"""

import logging
from datetime import datetime, timedelta

from broker.clock import SimClock
from broker.models import NODE_TYPES, Job, JobState, Node, NodeState, Priority
from broker.provider import (
    MAX_ALIVE_NODES,
    CapacityUnavailable,
    FakeProvider,
    NodeLimitReached,
)

log = logging.getLogger(__name__)

# Minutes between launch attempts while there is no capacity. The last one repeats.
RETRY_DELAYS = (1, 2, 4, 5)

# Nodes are ready within 8 minutes or never. Waiting for the provider to report
# the failure at 15 minutes would only cost more money and delay the jobs.
STARTUP_TIMEOUT = timedelta(minutes=9)

# About as long as replacing a node takes (4 to 8 minutes), so a team that sends its
# next job soon does not wait for a new node, and idle time stays short.
IDLE_TIMEOUT = timedelta(minutes=10)

# Leaves 2 of the 10 slots for other teams. Chosen by replaying the trace, see
# docs/analysis.md.
MAX_NODES_PER_TEAM = 8

LARGEST_NODE_GPUS = max(t.gpus for t in NODE_TYPES.values())

# A waiting job gains one priority level each time this passes, so low priority
# means later, not never.
AGING_STEP = timedelta(hours=2)

# Small jobs may start ahead of a job that does not fit yet, but only until it has
# waited this long. After that they leave GPUs free for it.
OVERTAKING_LIMIT = timedelta(minutes=30)


class KeyConflict(Exception):
    """The client key was already used for a different job."""


def smallest_type_for(gpus: int) -> str:
    """The smallest node type with this many GPUs, or the largest if none has."""
    types = sorted(NODE_TYPES.values(), key=lambda t: t.gpus)
    return next((t.name for t in types if t.gpus >= gpus), types[-1].name)


def jobs_that_do_not_fit(jobs: list[Job], gaps: list[int]) -> list[Job]:
    """Fill the gaps (free GPUs per node) with jobs and return the jobs left over."""
    gaps = list(gaps)
    left_over = []
    for job in jobs:
        fitting = [gap for gap in gaps if gap >= job.gpus]
        if fitting:
            gaps.remove(min(fitting))
            gaps.append(min(fitting) - job.gpus)
        else:
            left_over.append(job)
    return left_over


class Scheduler:
    def __init__(
        self,
        clock: SimClock,
        provider: FakeProvider,
        max_nodes_per_team: int = MAX_NODES_PER_TEAM,
        idle_timeout: timedelta = IDLE_TIMEOUT,
    ):
        self.clock = clock
        self.provider = provider
        self.max_nodes_per_team = max_nodes_per_team
        self.idle_timeout = idle_timeout
        self.jobs: dict[str, Job] = {}
        # Every tick reads these many times, so finished jobs are kept out.
        self.unfinished: dict[str, Job] = {}
        self.launch_failures = 0  # in a row, because of missing capacity
        self.retry_launch_at: datetime | None = None

    def submit(
        self,
        team: str,
        gpus: int,
        estimated_minutes: int,
        priority: Priority = Priority.NORMAL,
        client_key: str | None = None,
    ) -> Job:
        """Add a job. Repeating a team's client key returns the original job."""
        job = Job(
            id=f"job-{len(self.jobs) + 1}",
            team=team,
            gpus=gpus,
            estimated_minutes=estimated_minutes,
            priority=priority,
            submitted_at=self.clock.now,
            client_key=client_key,
        )
        if original := self._job_with_same_key(job):
            return original
        self.add(job)
        self._log(
            "job_submitted", job=job.id, team=team, gpus=gpus, priority=priority.name.lower()
        )
        return job

    def add(self, job: Job) -> None:
        self.jobs[job.id] = job
        if not job.is_finished:
            self.unfinished[job.id] = job

    def _job_with_same_key(self, new: Job) -> Job | None:
        if new.client_key is None:
            return None
        for job in self.jobs.values():
            if (job.team, job.client_key) == (new.team, new.client_key):
                for field in ("gpus", "estimated_minutes", "priority"):
                    if getattr(job, field) != getattr(new, field):
                        raise KeyConflict(f"key already used by {job.id}, other {field}")
                return job
        return None

    def finish(self, job_id: str, state: JobState) -> Job:
        """End a job. Its GPUs are free from this moment."""
        job = self.jobs[job_id]
        job.finish(state, self.clock.now)
        del self.unfinished[job_id]
        self._log("job_ended", job=job.id, team=job.team, state=state.value)
        return job

    def cancel(self, job_id: str) -> Job:
        return self.finish(job_id, JobState.CANCELLED)

    def _log(self, event: str, level: int = logging.INFO, **fields) -> None:
        """One line per decision, as name=value pairs that are easy to search."""
        fields = {"event": event, "sim_time": f"{self.clock.now:%Y-%m-%dT%H:%M:%SZ}", **fields}
        log.log(level, " ".join(f"{name}={value}" for name, value in fields.items()))

    def _terminate(self, node: Node, reason: str, level: int = logging.INFO) -> None:
        self.provider.terminate_node(node.id)
        self._log("node_terminated", level, node=node.id, team=node.team, reason=reason)

    def tick(self) -> None:
        """Do all the work that is possible right now."""
        self.provider.refresh()
        self._give_up_on_stuck_nodes()
        outgrown = self._teams_that_outgrew_small_nodes()
        self._place_queued_jobs(outgrown)  # before the reaper, so idle nodes are used
        self._terminate_idle_nodes(outgrown)
        self._launch_nodes_for_waiting_jobs()

    def launch_for(self, team: str, type_name: str) -> Node:
        node = self.provider.launch_node(type_name)
        node.team = team
        self._log("node_launched", node=node.id, team=team, type=type_name)
        return node

    def running_on(self, node: Node) -> list[Job]:
        return [
            job
            for job in self.unfinished.values()
            if job.state is JobState.RUNNING and job.node_id == node.id
        ]

    def idle_since(self, node: Node) -> datetime | None:
        """When the node last became idle, or None if it is starting, busy or ended."""
        if node.state is not NodeState.READY or self.running_on(node):
            return None
        finished = [j.finished_at for j in self.jobs.values() if j.node_id == node.id]
        return max(finished, default=node.ready_at)

    def free_gpus(self, node: Node) -> int:
        return node.type.gpus - sum(job.gpus for job in self.running_on(node))

    def queues(self) -> dict[str, list[Job]]:
        """Queued jobs per team, in the order they should start."""
        queues: dict[str, list[Job]] = {}
        for job in self.unfinished.values():
            if job.state is JobState.QUEUED:
                queues.setdefault(job.team, []).append(job)
        for queue in queues.values():
            # Jobs with the same priority keep their submission order.
            queue.sort(key=self._current_priority, reverse=True)
        return queues

    def nodes_of(self, team: str) -> list[Node]:
        return [node for node in self.provider.alive_nodes() if node.team == team]

    def _waited(self, job: Job) -> timedelta:
        return self.clock.now - job.submitted_at

    def _current_priority(self, job: Job) -> int:
        return min(job.priority + self._waited(job) // AGING_STEP, Priority.HIGH)

    def _give_up_on_stuck_nodes(self) -> None:
        for node in self.provider.alive_nodes():
            age = self.clock.now - node.launched_at
            if node.state is NodeState.STARTING and age >= STARTUP_TIMEOUT:
                self._terminate(node, "never_ready", logging.WARNING)

    def _teams_that_outgrew_small_nodes(self) -> set[str]:
        """Teams with a long queue that can only grow by replacing small nodes."""
        if self._is_waiting_to_retry():
            return set()  # no capacity: a node given up now might not be replaced
        no_free_slot = len(self.provider.alive_nodes()) >= MAX_ALIVE_NODES
        return {
            team
            for team, queue in self.queues().items()
            if sum(job.gpus for job in queue) > LARGEST_NODE_GPUS
            and (no_free_slot or len(self.nodes_of(team)) >= self.max_nodes_per_team)
        }

    def _terminate_idle_nodes(self, outgrown: set[str]) -> None:
        for node in self.provider.alive_nodes():
            idle_since = self.idle_since(node)
            if idle_since is None:
                continue
            too_small = node.team in outgrown and node.type.gpus < LARGEST_NODE_GPUS
            if too_small or self.clock.now - idle_since > self.idle_timeout:
                self._terminate(node, "too_small" if too_small else "idle")

    def _release_longest_idle_node(self) -> bool:
        """Free a slot early for a waiting job. False if no node is idle."""
        idle = [n for n in self.provider.alive_nodes() if self.idle_since(n)]
        if not idle:
            return False
        self._terminate(min(idle, key=self.idle_since), "slot_needed")
        return True

    def _place_queued_jobs(self, outgrown: set[str]) -> None:
        for team, queue in self.queues().items():
            # Without new jobs, small nodes empty out and can be replaced.
            min_node_gpus = LARGEST_NODE_GPUS if team in outgrown else 1
            for job in queue:
                node = self._find_node(job, min_node_gpus)
                if node:
                    job.start(node.id, self.clock.now)
                    waited = self._waited(job) // timedelta(minutes=1)
                    self._log(
                        "job_started", job=job.id, team=team, node=node.id, waited_minutes=waited
                    )
                elif self._waited(job) >= OVERTAKING_LIMIT:
                    break

    def _launch_nodes_for_waiting_jobs(self) -> None:
        waiting = {
            team: jobs_that_do_not_fit(queue, self._starting_gpus(team))
            for team, queue in self.queues().items()
        }
        if not self._next_team_to_launch_for(waiting):
            self._forget_launch_failures()  # nobody needs a node any more
            return
        if self._is_waiting_to_retry():
            return
        while team := self._next_team_to_launch_for(waiting):
            type_name = smallest_type_for(sum(job.gpus for job in waiting[team]))
            try:
                node = self.launch_for(team, type_name)
            except NodeLimitReached:
                if self._release_longest_idle_node():
                    continue
                return  # not a fault: try again on the next tick
            except CapacityUnavailable:
                self._delay_next_launch()
                return
            self._forget_launch_failures()
            waiting[team] = jobs_that_do_not_fit(waiting[team], [node.type.gpus])

    def _next_team_to_launch_for(self, waiting: dict[str, list[Job]]) -> str | None:
        """The team holding the fewest GPUs, among teams that may launch a node."""
        teams = [
            team
            for team, jobs in waiting.items()
            if jobs and len(self.nodes_of(team)) < self.max_nodes_per_team
        ]
        return min(teams, key=self._gpus_held, default=None)

    def _gpus_held(self, team: str) -> int:
        """Counts idle and starting nodes too: they also use up the shared limit."""
        return sum(node.type.gpus for node in self.nodes_of(team))

    def _starting_gpus(self, team: str) -> list[int]:
        return [
            node.type.gpus
            for node in self.nodes_of(team)
            if node.state is NodeState.STARTING
        ]

    def _is_waiting_to_retry(self) -> bool:
        return self.retry_launch_at is not None and self.clock.now < self.retry_launch_at

    def _forget_launch_failures(self) -> None:
        self.launch_failures = 0
        self.retry_launch_at = None

    def _delay_next_launch(self) -> None:
        delay = RETRY_DELAYS[min(self.launch_failures, len(RETRY_DELAYS) - 1)]
        self.launch_failures += 1
        self.retry_launch_at = self.clock.now + timedelta(minutes=delay)
        self._log(
            "launch_refused",
            logging.WARNING,
            reason="no_capacity",
            failures=self.launch_failures,
            retry_in_minutes=delay,
        )

    def _find_node(self, job: Job, min_node_gpus: int) -> Node | None:
        """The fullest node that still fits, which keeps larger gaps for larger jobs."""
        candidates = [
            node
            for node in self.nodes_of(job.team)
            if node.state is NodeState.READY
            and node.type.gpus >= min_node_gpus
            and self.free_gpus(node) >= job.gpus
        ]
        return min(candidates, key=self.free_gpus, default=None)
