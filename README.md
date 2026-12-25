# GPU Job Broker

[![CI](https://github.com/VybavS/gpu-job-broker/actions/workflows/ci.yml/badge.svg)](https://github.com/VybavS/gpu-job-broker/actions/workflows/ci.yml)

GPU Job Broker is a shared service that runs the computing jobs of several teams on rented
GPU nodes. It queues jobs, places them on nodes, starts and stops nodes to control cost, and
reports what each team spent.

This is a take-home exercise for the fictional company Northwind Labs. The cloud provider
and the clock are simulated: nothing real is rented and no real job runs.

**Contents:** [Quick start](#quick-start) | [API](#api) | [Configuration](#configuration) |
[Architecture](#architecture) | [Design decisions](#design-decisions) |
[Results](#results) | [Operations](#operations) | [Testing](#testing) |
[Limitations](#limitations-and-next-steps) | [About this submission](#about-this-submission)

## Quick start

### With Docker

```bash
git clone https://github.com/VybavS/gpu-job-broker.git
cd gpu-job-broker
docker compose up --build --wait
```

Open http://localhost:8000/docs for the interactive API. One real second is one simulated
minute, so a submitted job starts after 5 to 9 seconds. `docker compose down` stops the
service and keeps its data.

To check the running service from the outside:

```bash
python3 scripts/smoke_test.py
```

### With Python 3.10 or later

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --require-hashes -r requirements-dev.txt
pip install --no-deps -e .

python -m pytest                                          # tests
python -m broker.replay data/01a_trace.csv                # replay the week
python -m broker.replay data/01a_trace.csv --compare      # compare two policies
uvicorn broker.api:create_app --factory                   # run the service
```

## API

| Method and path | Purpose |
|---|---|
| `POST /jobs` | Submit a job |
| `GET /jobs/{id}` | Get a job |
| `POST /jobs/{id}/cancel` | Cancel a queued or running job |
| `POST /jobs/{id}/finish` | Report that a running job `succeeded` or `failed` |
| `GET /queue` | Queued jobs per team, next job first |
| `GET /nodes` | Nodes that are alive. `?include_ended=true` adds past nodes |
| `GET /costs` | GPU-hours and cost per team. `?start=` and `?end=` limit the time window |
| `GET /time`, `POST /time/advance` | Read the simulated time, or jump ahead by `minutes` |
| `GET /healthz`, `GET /metrics` | Health check and Prometheus metrics |

Submit a job:

```bash
curl -X POST http://localhost:8000/jobs -H "Content-Type: application/json" \
  -d '{"team": "nlp", "gpus": 2, "estimated_minutes": 30, "priority": "high", "client_key": "run-42"}'
```

| Field | Rules |
|---|---|
| `team` | Lower-case letters, digits and hyphens |
| `gpus` | 1, 2, 4 or 8 |
| `estimated_minutes` | 1 to 43200 (30 days) |
| `priority` | `low`, `normal` (default) or `high` |
| `client_key` | Optional. Sending the same key again returns the original job |

| Status | Meaning |
|---|---|
| 201 / 200 | Job created / job already existed for this `client_key` |
| 404 | No such job |
| 409 | Conflicts with the current state, for example cancelling a finished job, or a `client_key` already used for a different job |
| 422 | Invalid input |

Times need a time zone, for example `2025-03-03T00:00:00Z`. A job ends only when `finish` or
`cancel` is called, because nothing real runs. In the replay, the simulator does this.

## Configuration

Settings are environment variables. With Docker Compose, the first three can be set in a
`.env` file.

| Variable | Default | Meaning |
|---|---|---|
| `BROKER_SPEED` | 60 | Simulated seconds per real second. 0 stops the clock |
| `BROKER_IDLE_MINUTES` | 10 | A node idle for longer than this is terminated |
| `BROKER_MAX_NODES_PER_TEAM` | 8 | Most nodes one team can hold, out of 10 |
| `BROKER_DB_PATH` | `broker.db` | Database file. `/data/broker.db` in the container |
| `BROKER_SEED` | 1 | Seed for the simulated cloud failures of a new database |
| `BROKER_START_TIME` | 2025-03-03 00:00 UTC | Simulated start time of a new database |

## Architecture

```
 HTTP client             CSV trace
     |                       |
  api.py                 replay.py
     |                       |
 service.py                  |        one change at a time, saved before the reply
     |       \               |
 store.py     +--- scheduler.py ---- costs.py, metrics.py
 (SQLite)              |
                  provider.py         simulated cloud, with failures
```

The scheduler runs a short cycle after every request and at least once per simulated minute:

1. Ask the provider which nodes are ready or have failed.
2. Give up on nodes that are still starting after 9 minutes.
3. Place queued jobs on their team's nodes.
4. Terminate idle nodes.
5. Launch nodes for the jobs that still wait.

All state is saved in one SQLite transaction before a request is answered. After a restart,
the service continues from the same simulated time, with the same jobs, nodes and costs.

## Design decisions

### Weighing the four opinions

| Who | What they want | Decision |
|---|---|---|
| Security | No team's data on a machine with another team's job | **Always enforced.** A leak cannot be undone, while cost and waiting can |
| ML engineers | Start within 10 minutes | **A goal, not a promise.** A node alone takes 4 to 8 minutes to start |
| Finance | Less idle cost, clear accountability | **Idle nodes are ended after 10 minutes, and the owning team pays for them** |
| Platform team | No weekly pages | **One alert pages someone.** Provider failures are retried without help |

### Policies

- **One team per node.** A node belongs to one team until it is terminated, even while idle,
  because data can stay on its disk after a job ends. This costs more, since teams cannot use
  each other's free GPUs.
- **Fairness.** Teams compete for the right to launch nodes. The team holding the fewest GPUs
  goes first, however many jobs it has submitted. No team can hold more than 8 of the 10
  nodes, so a burst cannot shut out the others.
- **Priority.** It orders jobs inside one team only. Across teams, everyone would soon mark
  every job as high. It never interrupts a running job, because that would waste paid work.
- **No endless waiting.** A queued job gains one priority level every 2 hours. Smaller jobs
  may overtake a larger one only until it has waited 30 minutes.
- **Provider failures.** Launches are retried after 1, 2, 4 and then every 5 minutes. Running
  jobs, and queued jobs that fit on existing nodes, are not affected.
- **Cost of idle time.** The team that owns a node pays its whole bill, including startup,
  idle time and empty GPUs. Only that team can reduce it. The report shows this part as
  `unused_cost`, and all teams together always add up to the provider's bill.
- **SQLite and a single process.** This is the least to operate for a small team. The price is
  a few seconds without service during a deployment.

### Assumptions

- A capacity outage starts on about 5% of launches, lasts 5 to 30 minutes and affects all node
  types. The brief only says that failures come in bursts.
- A node that never becomes ready is billed until it is given up, or for 15 minutes at most.
- Identical rows in the trace are one job sent twice. The other data problems are listed in
  the [analysis](docs/analysis.md#data-problems-and-what-we-did).
- The estimated duration is stored and used to report overrunning jobs, but not to schedule.
  Half of the jobs in the trace run longer than estimated, one of them 48 times longer.

## Results

One week of 478 jobs, average of 5 runs, compared with first come, first served (FCFS):

| Team | Median wait | 90th percentile | Longest wait | Longest wait, FCFS |
|---|---|---|---|---|
| forecast | 1 min | 13 min | 33 min | 33 min |
| nlp | 6 min | 14 min | 43 min | 33 min |
| platform | 0 min | 9 min | 20 min | 121 min |
| speech | 6 min | 16 min | 35 min | 105 min |
| vision | 49 min | 109 min | 125 min | 142 min |
| **Total cost** | | | **3,155** | **3,097** |

For 2% more cost, a burst of about 166 jobs from one team no longer delays the platform and
speech teams by up to two hours. Vision itself still waits, because its burst needs about 160
GPUs at once and 10 nodes have at most 80. See the [full analysis](docs/analysis.md).

## Operations

The [runbook](docs/runbook.md) covers daily tasks and the response to each alert.

| Task | How |
|---|---|
| Deploy a version | `scripts/deploy.sh <tag>`: backs up, deploys, and returns to the previous version if the new one is not healthy |
| Roll back | `scripts/deploy.sh <older tag>` |
| Back up | `docker compose exec broker python -m broker.backup save` |
| Monitor | `docker compose --profile monitoring up -d`, then http://localhost:9090/alerts |
| Read the decisions | `docker compose logs -f broker` |

The container runs as an unprivileged user with a read-only file system. Its port is open to
the local machine only. Base image, libraries and CI actions are pinned to exact versions.

## Testing

| Check, on every push | What it covers |
|---|---|
| Tests on Python 3.10, 3.13 and 3.14 | Scheduling rules, billing, restarts, API, replay |
| Alert rules | Alerts fire when they should and stay silent in a normal week |
| Container | Builds, passes the smoke test, and keeps its data when its process is killed |

`docker build --target test .` runs the tests without a local Python installation.

## Limitations and next steps

Left out to stay within the time limit, most important first:

1. **No login.** Anyone who can reach the API can act for any team. Next: a token per team.
2. **Alerts are not delivered.** They are visible in Prometheus. Next: Alertmanager, connected
   to the on-call tool.
3. **Images are not published.** They are built on the host. Next: push each tested version
   from CI to a registry.
4. **Backups are not scheduled.** The runbook describes the hourly job and the off-site copy.
5. **Interruptible nodes are not used.** At 35% of the price, they are the largest saving left.
   Next: use them for low-priority jobs, and queue a job again when its node is taken back.
6. **A third team can still wait.** Two teams with long jobs can hold all 10 nodes, because
   running jobs are never interrupted.
7. **One process only.** More would need a shared database, such as PostgreSQL.

## About this submission

**Time.** 25 December 2026, about 11:20 to 13:40 (IST): roughly 2 hours 20 minutes, including
time spent with AI tools. In addition, the brief was read and planned the day before, and a
final review, three bug fixes and this README were done after 13:40.

**How it was built.** I worked in small steps and decided at each one what to build and which
policy to adopt, including team isolation, fairness, who pays for idle time, how to treat
repeated rows in the trace, and which Python versions to support. I ran the service and its
tests and committed each step.

**AI tools.** I used Claude Code as a coding assistant for planning, code, tests, bug fixes and
documentation.
