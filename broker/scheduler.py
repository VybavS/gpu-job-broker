"""Accepts jobs and places them on nodes.

Team isolation: a node belongs to one team from launch until it is terminated.
Security's rule covers a team's data, not only its running jobs, and data can
stay on a disk after a job ends. So an idle node is never passed to another team.
"""

from broker.clock import SimClock
from broker.models import Job, JobState, Node, NodeState, Priority
from broker.provider import FakeProvider


class Scheduler:
    def __init__(self, clock: SimClock, provider: FakeProvider):
        self.clock = clock
        self.provider = provider
        self.jobs: dict[str, Job] = {}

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
        self._place_queued_jobs()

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

    def _place_queued_jobs(self) -> None:
        # Oldest first. A job that does not fit is skipped, so it does not block others.
        for job in self.jobs.values():
            if job.state is JobState.QUEUED:
                node = self._find_node(job)
                if node:
                    job.start(node.id, self.clock.now)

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
