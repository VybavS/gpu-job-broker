"""The HTTP API. Start it with: uvicorn broker.api:create_app --factory"""

import logging
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from broker import __version__
from broker.costs import cost_report
from broker.metrics import metrics_text
from broker.models import InvalidTransition, Job, JobState, Node, Priority
from broker.scheduler import KeyConflict, Scheduler
from broker.service import Service, Settings

PriorityName = Literal["low", "normal", "high"]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelled field is an error


class NewJob(Input):
    team: str = Field(pattern=r"^[a-z0-9-]+$", max_length=50, examples=["nlp"])
    gpus: Literal[1, 2, 4, 8]
    estimated_minutes: int = Field(gt=0, le=30 * 24 * 60)
    priority: PriorityName = "normal"
    client_key: str | None = Field(
        None, min_length=1, max_length=200,
        description="Send the same key again to retry safely: it never adds a second job.",
    )


class Finish(Input):
    outcome: Literal["succeeded", "failed"]


class Advance(Input):
    minutes: int = Field(gt=0, le=7 * 24 * 60)


class JobOut(BaseModel):
    id: str
    team: str
    gpus: int
    estimated_minutes: int
    priority: PriorityName
    state: JobState
    node_id: str | None
    submitted_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    client_key: str | None

    @classmethod
    def of(cls, job: Job) -> "JobOut":
        return cls(**{**vars(job), "priority": job.priority.name.lower()})


class NodeOut(BaseModel):
    id: str
    type: str
    team: str | None
    state: str
    gpus: int
    free_gpus: int
    launched_at: datetime
    ready_at: datetime | None
    ended_at: datetime | None
    running_jobs: list[str]

    @classmethod
    def of(cls, node: Node, scheduler: Scheduler) -> "NodeOut":
        return cls(
            id=node.id, type=node.type.name, team=node.team, state=node.state.value,
            gpus=node.type.gpus, free_gpus=scheduler.free_gpus(node),
            launched_at=node.launched_at, ready_at=node.ready_at, ended_at=node.ended_at,
            running_jobs=[job.id for job in scheduler.running_on(node)],
        )


class CostOut(BaseModel):
    gpu_hours: float
    used_cost: float
    unused_cost: float
    total_cost: float
    used_percent: float


class CostReport(BaseModel):
    start: datetime | None
    end: datetime | None
    total_cost: float
    teams: dict[str, CostOut]


class TimeOut(BaseModel):
    now: datetime


class Health(BaseModel):
    healthy: bool
    version: str


def set_up_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s level=%(levelname)s %(message)s"))
    logger = logging.getLogger("broker")
    logger.handlers = [handler]
    logger.setLevel(logging.INFO)


def is_worth_logging(record: logging.LogRecord) -> bool:
    """Health checks and metrics are requested all the time and would hide the rest."""
    return not any(path in record.getMessage() for path in ("/healthz", "/metrics"))


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    set_up_logging()
    logging.getLogger("uvicorn.access").addFilter(is_worth_logging)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = Service(settings)
        app.state.service.start()
        yield
        app.state.service.stop()

    app = FastAPI(title="GPU Job Broker", version=__version__, lifespan=lifespan)

    def service() -> Service:
        return app.state.service

    def find_job(scheduler: Scheduler, job_id: str) -> Job:
        if job_id not in scheduler.jobs:
            raise HTTPException(404, f"no job {job_id}")
        return scheduler.jobs[job_id]

    def end_job(job_id: str, state: JobState) -> JobOut:
        with service().change() as scheduler:
            job = find_job(scheduler, job_id)
            try:
                scheduler.finish(job.id, state)
            except InvalidTransition as error:
                raise HTTPException(409, str(error))
        return JobOut.of(job)

    @app.get("/healthz")
    def get_health(response: Response) -> Health:
        """200 while the service works, 503 once it can no longer schedule or save."""
        healthy = service().is_healthy()
        if not healthy:
            response.status_code = 503
        return Health(healthy=healthy, version=__version__)

    @app.get("/metrics", response_class=PlainTextResponse)
    def get_metrics() -> str:
        """For Prometheus: queue, waits, nodes, failures and cost."""
        with service().read() as scheduler:
            return metrics_text(scheduler, service().seconds_since_tick())

    @app.post("/jobs", status_code=201)
    def submit_job(new: NewJob, response: Response) -> JobOut:
        """Returns 201 for a new job, or 200 with the original job for a repeated key."""
        with service().change() as scheduler:
            count = len(scheduler.jobs)
            try:
                job = scheduler.submit(
                    new.team, new.gpus, new.estimated_minutes,
                    Priority[new.priority.upper()], new.client_key,
                )
            except KeyConflict as error:
                raise HTTPException(409, str(error))
            if len(scheduler.jobs) == count:
                response.status_code = 200
        return JobOut.of(job)

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str) -> JobOut:
        with service().read() as scheduler:
            return JobOut.of(find_job(scheduler, job_id))

    @app.post("/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> JobOut:
        """Cancel a queued or running job."""
        return end_job(job_id, JobState.CANCELLED)

    @app.post("/jobs/{job_id}/finish")
    def finish_job(job_id: str, body: Finish) -> JobOut:
        """Report that a running job has ended. Nothing real runs, so someone must say so."""
        return end_job(job_id, JobState(body.outcome))

    @app.get("/queue")
    def list_queue() -> dict[str, list[JobOut]]:
        """Queued jobs per team, next job first."""
        with service().read() as scheduler:
            return {
                team: [JobOut.of(job) for job in jobs]
                for team, jobs in scheduler.queues().items()
            }

    @app.get("/nodes")
    def list_nodes(include_ended: bool = False) -> list[NodeOut]:
        with service().read() as scheduler:
            nodes = scheduler.provider.nodes.values()
            return [
                NodeOut.of(n, scheduler) for n in nodes if include_ended or not n.ended_at
            ]

    @app.get("/costs")
    def get_costs(
        start: Annotated[datetime | None, Query(examples=["2025-03-03T00:00:00Z"])] = None,
        end: Annotated[datetime | None, Query(examples=["2025-03-10T00:00:00Z"])] = None,
    ) -> CostReport:
        """GPU-hours and cost per team. Without start and end it covers everything."""
        with service().read() as scheduler:
            try:
                report = cost_report(
                    scheduler.jobs.values(), scheduler.provider.nodes.values(),
                    scheduler.clock.now, start, end,
                )
            except ValueError as error:
                raise HTTPException(422, str(error))
        fields = CostOut.model_fields
        return CostReport(
            start=start,
            end=end,
            total_cost=round(sum(t.total_cost for t in report.values()), 2),
            teams={
                team: CostOut(**{f: round(getattr(cost, f), 2) for f in fields})
                for team, cost in sorted(report.items())
            },
        )

    @app.get("/time")
    def get_time() -> TimeOut:
        with service().read() as scheduler:
            return TimeOut(now=scheduler.clock.now)

    @app.post("/time/advance")
    def advance_time(body: Advance) -> TimeOut:
        """Jump ahead in simulated time, up to a week."""
        service().advance(timedelta(minutes=body.minutes))
        return get_time()

    return app
