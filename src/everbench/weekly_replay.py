"""Publish weekly scores from replayed models and recorded API outputs."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import Session, sessionmaker

from everbench import archive, archive_store, artifacts, model_store
from everbench.records import utc_week_start
from everbench.schema import ArchiveManifest, ModelArtifact, ModelRegistration, WeeklyModelScore
from everbench.tasks import TaskDefinition


@dataclass(frozen=True, kw_only=True)
class ReplayInputs:
    scored: ArchiveManifest
    warmup: ArchiveManifest | None
    registration: ModelRegistration
    artifact: ModelArtifact


def _next_replay(
    *, session: Session, task_name: str, now: datetime, retry: tuple[date, str] | None
) -> ReplayInputs | None:
    archives = {
        manifest.event_date: manifest
        for manifest in archive_store.task_archives(session=session, task_name=task_name)
        if manifest.format_version >= 2
    }
    registrations = model_store.weekly_registrations(session=session, task_name=task_name)
    earliest = utc_week_start(timestamp=now) - timedelta(weeks=7)
    existing = {
        (week, model, created): error
        for week, model, created, error in session.execute(
            select(
                WeeklyModelScore.week_start,
                WeeklyModelScore.model_id,
                WeeklyModelScore.model_created_at,
                WeeklyModelScore.error,
            ).where(
                WeeklyModelScore.task_name == task_name,
                WeeklyModelScore.week_start >= (retry[0] if retry else earliest),
            )
        )
    }
    for week_start, scored in archives.items():
        warmup = archives.get(week_start - timedelta(weeks=1))
        if (retry is None and week_start < earliest) or (retry is not None and week_start != retry[0]):
            continue
        week_end = datetime.combine(week_start + timedelta(weeks=1), time.min, tzinfo=UTC)
        for registration, replayable in registrations:
            key = (week_start, registration.model_id, registration.created_at)
            if retry is not None:
                if registration.model_id != retry[1] or existing.get(key) is None:
                    continue
            elif key in existing:
                continue
            if registration.created_at >= week_end or (replayable and warmup is None):
                continue
            artifact = session.get(ModelArtifact, registration.artifact_id)
            if artifact is None:
                continue
            return ReplayInputs(
                scored=scored, warmup=warmup if replayable else None, registration=registration, artifact=artifact
            )
    return None


def score_next_week(
    *, sessions: sessionmaker[Session], task: TaskDefinition, now: datetime, retry: tuple[date, str] | None = None
) -> bool:
    """Finalize one eligible model and week."""
    with sessions() as session:
        inputs = _next_replay(session=session, task_name=task.TASK_NAME, now=now, retry=retry)
    if inputs is None:
        return False

    # Storage errors leave the week eligible for the next automatic attempt.
    scored = archive.read_archive(location=inputs.scored.path)
    warmup = archive.read_archive(location=inputs.warmup.path) if inputs.warmup is not None else None
    failure = None
    try:
        if warmup is None:
            result = archive.score_recorded_predictions(
                task=task, data=scored, week_start=inputs.scored.event_date, model=inputs.registration
            )
        else:
            model = artifacts.loads(payload=inputs.artifact.payload, signature=inputs.artifact.signature)
            result = archive.replay_archive(task=task, uploaded_model=model, path=scored, warmup_path=warmup)
    except Exception as error:
        failure = str(error)[:1_000]
        result = {"metrics": {}, "predictions": 0, "targets": 0, "labels": 0, "unavailable_predictions": 0}
        logging.exception("weekly scoring failed for %s / %s", task.TASK_NAME, inputs.registration.model_id)

    outcome = {
        "metrics": result["metrics"],
        "predictions": result["predictions"],
        "targets": result["targets"],
        "scored": result["labels"],
        "unavailable_predictions": result["unavailable_predictions"],
        "error": failure,
    }
    statement = insert(WeeklyModelScore).values(
        task_name=task.TASK_NAME,
        week_start=inputs.scored.event_date,
        model_id=inputs.registration.model_id,
        model_created_at=inputs.registration.created_at,
        artifact_id=inputs.artifact.artifact_id,
        archive_sha256=inputs.scored.content_sha256,
        warmup_sha256=inputs.warmup.content_sha256 if inputs.warmup is not None else None,
        **outcome,
    )
    with sessions.begin() as session:
        if retry is None:
            session.execute(statement.on_conflict_do_nothing())
        else:
            session.execute(
                statement.on_conflict_do_update(
                    index_elements=["task_name", "week_start", "model_id", "model_created_at"],
                    set_=outcome,
                    where=WeeklyModelScore.error.is_not(None),
                )
            )
    return True
