"""Numbers for a monitoring tool, in the text format that Prometheus reads.

All of them are worked out from the saved state, so a restart does not reset them.
Durations of jobs are in simulated time.
"""

from datetime import timedelta

from broker.costs import cost_report
from broker.models import JobState, NodeState
from broker.scheduler import Scheduler

Samples = dict[tuple[tuple[str, str], ...], float]  # labels -> value


def metrics_text(scheduler: Scheduler, seconds_since_tick: float) -> str:
    provider, now = scheduler.provider, scheduler.clock.now
    jobs, nodes = scheduler.jobs.values(), provider.nodes.values()
    teams = sorted({job.team for job in jobs})
    lines: list[str] = []

    def add(name: str, help_text: str, samples: Samples | float, kind: str = "gauge") -> None:
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} {kind}")
        for labels, value in (samples if isinstance(samples, dict) else {(): samples}).items():
            label_text = ",".join(f'{key}="{text}"' for key, text in labels)
            lines.append(f"{name}{{{label_text}}} {value}" if labels else f"{name} {value}")

    def per_team() -> Samples:
        return {(("team", team),): 0 for team in teams}  # zero, so that alerts can clear

    queued, longest_wait, running, overrunning = (per_team() for _ in range(4))
    for job in scheduler.unfinished.values():
        team = (("team", job.team),)
        if job.state is JobState.QUEUED:
            queued[team] += 1
            waited = (now - job.submitted_at).total_seconds()
            longest_wait[team] = max(longest_wait[team], waited)
        else:
            running[team] += 1
            if now - job.started_at > 2 * timedelta(minutes=job.estimated_minutes):
                overrunning[team] += 1
    add("broker_queued_jobs", "Jobs waiting for a node.", queued)
    add("broker_longest_wait_seconds", "Wait so far of the oldest queued job.", longest_wait)
    add("broker_running_jobs", "Jobs running now.", running)
    add("broker_overrunning_jobs", "Jobs running over twice their estimate.", overrunning)

    finished: Samples = {}
    for job in jobs:
        if job.is_finished:
            labels = (("team", job.team), ("state", job.state.value))
            finished[labels] = finished.get(labels, 0) + 1
    add("broker_finished_jobs_total", "Jobs that ended.", finished, "counter")

    alive: Samples = {(("state", state),): 0 for state in ("starting", "busy", "idle")}
    for node in provider.alive_nodes():
        if node.state is NodeState.STARTING:
            state = "starting"
        else:
            state = "idle" if scheduler.idle_since(node) else "busy"
        alive[(("state", state),)] += 1
    never_ready = sum(1 for node in nodes if node.ended_at and not node.ready_at)
    add("broker_nodes", "Nodes that are alive and cost money.", alive)
    add("broker_nodes_launched_total", "Nodes launched.", len(nodes), "counter")
    add("broker_nodes_never_ready_total", "Nodes that never started.", never_ready, "counter")
    add(
        "broker_launch_failures_in_a_row",
        "Launches refused since the last success. Above 0 means no capacity.",
        scheduler.launch_failures,
    )

    costs: Samples = {}
    for team, cost in sorted(cost_report(jobs, nodes, now).items()):
        costs[(("team", team), ("kind", "used"))] = round(cost.used_cost, 4)
        costs[(("team", team), ("kind", "unused"))] = round(cost.unused_cost, 4)
    add("broker_cost", "Cost so far. Unused is idle time, startup and empty GPUs.", costs)

    add(
        "broker_seconds_since_last_tick",
        "Real seconds since the scheduler last ran and saved.",
        round(seconds_since_tick, 1),
    )
    return "\n".join(lines) + "\n"
