"""Accepts jobs and places them on nodes.

Team isolation: a node belongs to one team from launch until it is terminated.
Security's rule covers a team's data, not only its running jobs, and data can
stay on a disk after a job ends. So an idle node is never passed to another team.
"""

from datetime import datetime, timedelta

from broker.clock import SimClock
from broker.models import NODE_TYPES, Job, JobState, Node, NodeState, Priority
from broker.provider import CapacityUnavailable, FakeProvider, NodeLimitReached

# Wait 1, 2, 4, then 5 minutes between launch attempts while there is no capacity.
FIRST_RETRY_DELAY = timedelta(minutes=1)
MAX_RETRY_DELAY = timedelta(minutes=5)

# Nodes are ready within 8 minutes or never. Waiting for the provider to report
# the failure at 15 minutes would only cost more money and delay the jobs.
STARTUP_TIMEOUT = timedelta(minutes=9)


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
    def __init__(self, clock: SimClock, provider: FakeProvider):
        self.clock = clock
        self.provider = provider
        self.jobs: dict[str, Job] = {}
        self.launch_failures = 0  # in a row, because of missing capacity
        self.retry_launch_at: datetime | None = None

    def submit(
        self,
        team: str,
        gpus: int,
        estimated_minutes: int,
        priority: Priority = Priority.NORMAL,
    ) -> Job:
        job = Job(
            id=f"job-{len(self.jobs) + 1}",
            team=team,
            gpus=gpus,
            estimated_minutes=estimated_minutes,
            priority=priority,
            submitted_at=self.clock.now,
        )
        self.jobs[job.id] = job
        return job

    def finish(self, job_id: str, state: JobState) -> Job:
        """End a job. Its GPUs are free from this moment."""
        job = self.jobs[job_id]
        job.finish(state, self.clock.now)
        return job

    def cancel(self, job_id: str) -> Job:
        return self.finish(job_id, JobState.CANCELLED)

    def tick(self) -> None:
        """Do all the work that is possible right now."""
        self.provider.refresh()
        self._give_up_on_stuck_nodes()
        self._place_queued_jobs()
        self._launch_nodes_for_waiting_jobs()

    def launch_for(self, team: str, type_name: str) -> Node:
        node = self.provider.launch_node(type_name)
        node.team = team
        return node

    def running_on(self, node: Node) -> list[Job]:
        return [
            job
            for job in self.jobs.values()
            if job.state is JobState.RUNNING and job.node_id == node.id
        ]

    def free_gpus(self, node: Node) -> int:
        return node.type.gpus - sum(job.gpus for job in self.running_on(node))

    def queued_jobs(self) -> list[Job]:
        """Oldest first."""
        return [job for job in self.jobs.values() if job.state is JobState.QUEUED]

    def _give_up_on_stuck_nodes(self) -> None:
        for node in self.provider.alive_nodes():
            age = self.clock.now - node.launched_at
            if node.state is NodeState.STARTING and age >= STARTUP_TIMEOUT:
                self.provider.terminate_node(node.id)

    def _place_queued_jobs(self) -> None:
        # A job that does not fit is skipped, so it does not block others.
        for job in self.queued_jobs():
            node = self._find_node(job)
            if node:
                job.start(node.id, self.clock.now)

    def _launch_nodes_for_waiting_jobs(self) -> None:
        if self.retry_launch_at and self.clock.now < self.retry_launch_at:
            return
        queued = self.queued_jobs()
        for team in dict.fromkeys(job.team for job in queued):
            # Nodes that are already starting will take some of these jobs.
            starting = [
                node.type.gpus
                for node in self.provider.alive_nodes()
                if node.team == team and node.state is NodeState.STARTING
            ]
            waiting = jobs_that_do_not_fit([j for j in queued if j.team == team], starting)
            while waiting:
                type_name = smallest_type_for(sum(job.gpus for job in waiting))
                try:
                    node = self.launch_for(team, type_name)
                except NodeLimitReached:
                    return  # not a fault: try again on the next tick
                except CapacityUnavailable:
                    self._delay_next_launch()
                    return
                self.launch_failures = 0
                self.retry_launch_at = None
                waiting = jobs_that_do_not_fit(waiting, [node.type.gpus])

    def _delay_next_launch(self) -> None:
        delay = min(FIRST_RETRY_DELAY * 2**self.launch_failures, MAX_RETRY_DELAY)
        self.launch_failures += 1
        self.retry_launch_at = self.clock.now + delay

    def _find_node(self, job: Job) -> Node | None:
        """The fullest node that still fits, which keeps larger gaps for larger jobs."""
        candidates = [
            node
            for node in self.provider.alive_nodes()
            if node.state is NodeState.READY
            and node.team == job.team
            and self.free_gpus(node) >= job.gpus
        ]
        return min(candidates, key=self.free_gpus, default=None)
