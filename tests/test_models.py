from datetime import datetime, timedelta, timezone

import pytest

from broker.models import InvalidTransition, Job, JobState, Priority

T0 = datetime(2025, 3, 3, tzinfo=timezone.utc)
T1 = T0 + timedelta(minutes=5)
FINAL_STATES = [JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED]


def make_job(**changes):
    values = dict(id="j1", team="nlp", gpus=2, estimated_minutes=30,
                  priority=Priority.NORMAL, submitted_at=T0)
    return Job(**{**values, **changes})


@pytest.mark.parametrize("final", FINAL_STATES)
def test_running_job_can_end_in_any_final_state(final):
    job = make_job()
    job.start("n1", T0)
    job.finish(final, T1)
    assert (job.state, job.node_id, job.started_at, job.finished_at) == (final, "n1", T0, T1)
    assert job.is_finished


def test_queued_job_can_be_cancelled_without_starting():
    job = make_job()
    job.finish(JobState.CANCELLED, T1)
    assert job.started_at is None and job.is_finished


@pytest.mark.parametrize("state", [JobState.SUCCEEDED, JobState.FAILED, JobState.RUNNING])
def test_queued_job_cannot_finish_any_other_way(state):
    job = make_job()
    with pytest.raises(InvalidTransition):
        job.finish(state, T1)
    assert job.state is JobState.QUEUED and job.finished_at is None


@pytest.mark.parametrize("final", FINAL_STATES)
def test_finished_job_cannot_change(final):
    job = make_job()
    job.start("n1", T0)
    job.finish(final, T0)
    with pytest.raises(InvalidTransition):
        job.start("n2", T1)
    with pytest.raises(InvalidTransition):
        job.finish(JobState.CANCELLED, T1)
    assert (job.state, job.node_id, job.finished_at) == (final, "n1", T0)


@pytest.mark.parametrize("bad", [{"gpus": 3}, {"gpus": 16}, {"gpus": 0},
                                 {"estimated_minutes": 0}, {"team": " "}])
def test_invalid_jobs_are_refused(bad):
    with pytest.raises(ValueError):
        make_job(**bad)
