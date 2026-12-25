"""Replays a recorded week of jobs through the scheduler and reports the result.

Run it with:   python -m broker.replay data/01a_trace.csv
Compare with:  python -m broker.replay data/01a_trace.csv --compare
"""

import argparse
import csv
import heapq
import math
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import partial
from statistics import mean

from broker.clock import SimClock, to_utc
from broker.costs import TeamCost, cost_report
from broker.models import ALLOWED_GPUS, JobState, Priority
from broker.provider import MAX_ALIVE_NODES, FakeProvider
from broker.scheduler import IDLE_TIMEOUT, MAX_NODES_PER_TEAM, Scheduler

TICK = timedelta(minutes=1)  # the live service ticks at least this often too


@dataclass(frozen=True)
class TraceJob:
    submitted_at: datetime
    team: str
    gpus: int
    estimated_minutes: int
    actual_minutes: int  # only the simulator may use this, never the scheduler
    priority: Priority
    outcome: JobState

    @classmethod
    def parse(cls, row: dict[str, str]) -> "TraceJob":
        # Python 3.10 does not understand a trailing Z.
        submitted_at = datetime.fromisoformat(row["submitted_at"].replace("Z", "+00:00"))
        job = cls(
            submitted_at=to_utc(submitted_at),
            team=row["team"].strip(),
            gpus=int(row["gpus"]),
            estimated_minutes=int(row["estimated_minutes"]),
            actual_minutes=int(row["actual_minutes"]),
            priority=Priority[row["priority"].upper()],
            outcome=JobState(row["outcome"]),
        )
        if job.gpus not in ALLOWED_GPUS:
            raise ValueError(f"asks for {job.gpus} GPUs, allowed are {ALLOWED_GPUS}")
        if not job.team or job.estimated_minutes <= 0 or job.actual_minutes <= 0:
            raise ValueError("needs a team and positive durations")
        return job


@dataclass
class Trace:
    jobs: list[TraceJob] = field(default_factory=list)  # in time order
    problems: list[str] = field(default_factory=list)  # every row that was left out


def load_trace(path: str) -> Trace:
    """Read the file and leave out bad and repeated rows, noting each one.

    The trace has no job id. Rows that are identical once times are in UTC are
    treated as one job sent twice. In a burst a few of them may be real jobs.
    """
    trace = Trace()
    first_line: dict[TraceJob, int] = {}
    with open(path, newline="", encoding="utf-8") as file:
        for line, row in enumerate(csv.DictReader(file), start=2):
            try:
                job = TraceJob.parse(row)
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                trace.problems.append(f"line {line}: rejected, {error}")
                continue
            if job in first_line:
                trace.problems.append(f"line {line}: repeats line {first_line[job]}")
                continue
            first_line[job] = line
    trace.jobs = sorted(first_line, key=lambda job: job.submitted_at)
    return trace


class FirstComeFirstServed(Scheduler):
    """The policy to compare with: whoever waits longest goes first.

    It has no fairness, no priorities and no limit per team. Team isolation, node
    sizes, retries and the idle reaper are the same.
    """

    def __init__(self, clock: SimClock, provider: FakeProvider, **settings):
        settings["max_nodes_per_team"] = MAX_ALIVE_NODES
        super().__init__(clock, provider, **settings)

    def _current_priority(self, job) -> int:
        return 0

    def _next_team_to_launch_for(self, waiting) -> str | None:
        teams = [team for team, jobs in waiting.items() if jobs]
        return min(teams, key=lambda t: waiting[t][0].submitted_at, default=None)

    def _teams_that_outgrew_small_nodes(self) -> set[str]:
        return set()


POLICIES = {"fair": Scheduler, "fcfs": FirstComeFirstServed}


def replay(jobs: list[TraceJob], scheduler: Scheduler) -> None:
    """Run every job to its recorded end, then until every node is shut down."""
    clock = scheduler.clock
    waiting = list(reversed(jobs))  # next submission last, so pop() is cheap
    recorded: dict[str, TraceJob] = {}
    not_started: set[str] = set()
    endings: list[tuple[datetime, str]] = []

    def tick() -> None:
        scheduler.tick()
        for job_id in list(not_started):
            job = scheduler.jobs[job_id]
            if job.started_at:
                not_started.remove(job_id)
                ends_at = job.started_at + timedelta(minutes=recorded[job_id].actual_minutes)
                heapq.heappush(endings, (ends_at, job_id))

    while waiting or not_started or endings or scheduler.provider.alive_nodes():
        moments = [clock.now + TICK]
        if waiting:
            moments.append(waiting[-1].submitted_at)
        if endings:
            moments.append(endings[0][0])
        clock.advance_to(min(moments))

        while endings and endings[0][0] <= clock.now:
            _, job_id = heapq.heappop(endings)
            scheduler.finish(job_id, recorded[job_id].outcome)
        while waiting and waiting[-1].submitted_at <= clock.now:
            new = waiting.pop()
            job = scheduler.submit(new.team, new.gpus, new.estimated_minutes, new.priority)
            recorded[job.id] = new
            not_started.add(job.id)
            tick()  # like the API, which ticks after every request
        tick()


def percentile(values: Iterable[float], percent: float) -> float:
    """Nearest rank: always a wait that some job really had."""
    ordered = sorted(values)
    return ordered[max(math.ceil(len(ordered) * percent / 100), 1) - 1]


def waits_by_team(scheduler: Scheduler) -> dict[str, list[float]]:
    """Minutes from submission to start, per team."""
    waits: dict[str, list[float]] = {}
    for job in scheduler.jobs.values():
        minutes = (job.started_at - job.submitted_at).total_seconds() / 60
        waits.setdefault(job.team, []).append(minutes)
    return dict(sorted(waits.items()))


def print_report(scheduler: Scheduler) -> None:
    provider = scheduler.provider
    costs = cost_report(scheduler.jobs.values(), provider.nodes.values(), scheduler.clock.now)
    waits = waits_by_team(scheduler)
    total = TeamCost(
        gpu_hours=sum(c.gpu_hours for c in costs.values()),
        used_cost=sum(c.used_cost for c in costs.values()),
        unused_cost=sum(c.unused_cost for c in costs.values()),
    )
    everyone = [wait for team in waits.values() for wait in team]
    rows = [(team, waits[team], costs[team]) for team in waits] + [("ALL", everyone, total)]

    print("              ------- wait in minutes -------   started")
    print("team      jobs    p50    p90    p99    max   in 10 min  GPU-hours     cost   used")
    for team, w, cost in rows:
        in_time = 100 * sum(wait <= 10 for wait in w) / len(w)
        numbers = "".join(f"{percentile(w, p):7.1f}" for p in (50, 90, 99, 100))
        print(
            f"{team:<9}{len(w):>5}{numbers}{in_time:>11.0f}%"
            f"{cost.gpu_hours:>11.1f}{cost.total_cost:>9.2f}{cost.used_percent:>6.0f}%"
        )
    types = Counter(node.type.name for node in provider.nodes.values())
    print("\nnodes launched:", ", ".join(f"{n} {name}" for name, n in sorted(types.items())))


def run_policy(
    jobs: list[TraceJob], max_nodes_per_team: int, idle_minutes: float, policy: str, seed: int
) -> Scheduler:
    clock = SimClock(jobs[0].submitted_at)
    scheduler = POLICIES[policy](
        clock,
        FakeProvider(clock, seed=seed),
        max_nodes_per_team=max_nodes_per_team,
        idle_timeout=timedelta(minutes=idle_minutes),
    )
    replay(jobs, scheduler)
    return scheduler


def compare(run, seeds: int) -> None:
    """Average each policy over several seeds, because one run can be lucky."""
    print(f"average of {seeds} runs, each with different cloud failures\n")
    print("policy  team      p50 wait  p90 wait  max wait  in 10 min  total cost")
    pairs = [(policy, seed) for policy in POLICIES for seed in range(1, seeds + 1)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, *zip(*pairs)))
    for policy in POLICIES:
        runs = [result for (name, _), result in zip(pairs, results) if name == policy]
        waits = [waits_by_team(scheduler) for scheduler in runs]
        for team in waits[0]:
            w = [run_waits[team] for run_waits in waits]
            p50, p90, longest = (mean(percentile(x, p) for x in w) for p in (50, 90, 100))
            in_time = mean(100 * sum(m <= 10 for m in x) / len(x) for x in w)
            print(f"{policy:<8}{team:<9}{p50:>9.0f}{p90:>10.0f}{longest:>10.0f}{in_time:>10.0f}%")
        cost = mean(
            sum(
                c.total_cost
                for c in cost_report(
                    s.jobs.values(), s.provider.nodes.values(), s.clock.now
                ).values()
            )
            for s in runs
        )
        print(f"{policy:<8}{'ALL':<9}{'':>40}{cost:>12.2f}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a trace through the scheduler.")
    parser.add_argument("trace")
    parser.add_argument("--seed", type=int, default=1, help="for the fake cloud's failures")
    parser.add_argument("--idle-minutes", type=float, default=IDLE_TIMEOUT.seconds / 60)
    parser.add_argument("--max-nodes-per-team", type=int, default=MAX_NODES_PER_TEAM)
    parser.add_argument("--policy", choices=POLICIES, default="fair")
    parser.add_argument("--compare", action="store_true", help="compare all policies")
    parser.add_argument("--runs", type=int, default=5, help="runs per policy to compare")
    args = parser.parse_args()

    trace = load_trace(args.trace)
    print(f"{len(trace.jobs)} jobs to replay, {len(trace.problems)} rows left out:")
    for problem in trace.problems:
        print("  " + problem)
    print()

    run = partial(run_policy, trace.jobs, args.max_nodes_per_team, args.idle_minutes)
    if args.compare:
        compare(run, args.runs)
    else:
        print_report(run(args.policy, args.seed))


if __name__ == "__main__":
    main()
