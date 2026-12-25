"""What nodes cost and which team pays.

A node belongs to one team, so that team pays its whole bill, including startup,
idle time and GPUs that no job used. The team that causes unused time is the one
that can reduce it. Teams see that part separately as unused_cost.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta

from broker.clock import to_utc
from broker.models import Job, Node

MINIMUM_BILLED_SECONDS = 10 * 60


def billed_until(node: Node, now: datetime) -> datetime:
    minimum = node.launched_at + timedelta(seconds=MINIMUM_BILLED_SECONDS)
    return max(node.ended_at or now, minimum)


def billed_seconds(node: Node, now: datetime) -> float:
    """Seconds billed so far, from launch until the node ended (or now)."""
    return (billed_until(node, now) - node.launched_at).total_seconds()


def node_cost(node: Node, now: datetime) -> float:
    return billed_seconds(node, now) * node.type.price_per_hour / 3600


@dataclass
class TeamCost:
    gpu_hours: float = 0.0  # GPUs requested x hours run
    used_cost: float = 0.0  # the share of nodes that jobs were running on
    unused_cost: float = 0.0  # startup, idle time, empty GPUs, minimum charge

    @property
    def total_cost(self) -> float:
        return self.used_cost + self.unused_cost

    @property
    def used_percent(self) -> float:
        """How much of the team's spend went to running jobs."""
        return 100 * self.used_cost / self.total_cost if self.total_cost else 0.0


def cost_report(
    jobs: Iterable[Job],
    nodes: Iterable[Node],
    now: datetime,
    start: datetime | None = None,
    end: datetime | None = None,
) -> dict[str, TeamCost]:
    """Cost per team between start and end. Leaving both out covers everything.

    Only the time inside the window counts, so the reports of two windows next to
    each other add up to the report of both together.
    """
    start = to_utc(start) if start else None
    end = to_utc(end) if end else None
    if start and end and start >= end:
        raise ValueError("start must be before end")

    def hours_in_window(begin: datetime, finish: datetime) -> float:
        begin = max(begin, start) if start else begin
        finish = min(finish, end) if end else finish
        return max((finish - begin).total_seconds(), 0) / 3600

    report: dict[str, TeamCost] = {}
    nodes_by_id = {node.id: node for node in nodes}

    # First count every node as unused, then move the share that jobs used.
    for node in nodes_by_id.values():
        hours = hours_in_window(node.launched_at, billed_until(node, now))
        if hours:
            team = report.setdefault(node.team, TeamCost())
            team.unused_cost += hours * node.type.price_per_hour

    for job in jobs:
        if job.started_at is None:
            continue
        gpu_hours = job.gpus * hours_in_window(job.started_at, job.finished_at or now)
        if gpu_hours:
            node_type = nodes_by_id[job.node_id].type
            cost = gpu_hours * node_type.price_per_hour / node_type.gpus
            team = report[job.team]
            team.gpu_hours += gpu_hours
            team.used_cost += cost
            team.unused_cost -= cost
    return report
