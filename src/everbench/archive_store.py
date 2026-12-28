"""Database operations for durable event archives."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from typing import Any

from sqlalchemy import bindparam, delete, func, select, text
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import Session

from everbench import event_store
from everbench.records import utc_week_start
from everbench.schema import JSON_TYPE, ArchiveManifest, ArchiveWeekSeal, BenchmarkEvent, BenchmarkLabel, UTCDateTime

WEEK_MEMBERSHIP = """(
    event.archive_week = :week_start
    OR (event.archive_week IS NULL AND event.inserted_at >= :start AND event.inserted_at < :end)
)"""


def task_archives(*, session: Session, task_name: str) -> list[ArchiveManifest]:
    return list(
        session.scalars(
            select(ArchiveManifest)
            .where(ArchiveManifest.task_name == task_name)
            .order_by(ArchiveManifest.event_date.desc(), ArchiveManifest.created_at.desc())
        )
    )


def task_archive(*, session: Session, task_name: str, content_sha256: str) -> ArchiveManifest | None:
    return session.scalar(
        select(ArchiveManifest).where(
            ArchiveManifest.task_name == task_name, ArchiveManifest.content_sha256 == content_sha256
        )
    )


def archive_for_week(*, session: Session, task_name: str, event_date: date) -> ArchiveManifest | None:
    return session.scalar(
        select(ArchiveManifest).where(
            ArchiveManifest.task_name == task_name,
            ArchiveManifest.event_date == event_date,
        )
    )


def next_archive_week(*, session: Session, task_name: str, cutoff: datetime) -> date | None:
    """Return the oldest unpublished observation week with live rows."""
    published = select(ArchiveManifest.event_date).where(ArchiveManifest.task_name == task_name)
    assigned = session.scalar(
        select(BenchmarkEvent.archive_week)
        .where(
            BenchmarkEvent.task_name == task_name,
            BenchmarkEvent.archive_week < cutoff.date(),
            BenchmarkEvent.archive_week.not_in(published),
        )
        .order_by(BenchmarkEvent.archive_week)
        .limit(1)
    )
    legacy = session.scalar(
        select(BenchmarkEvent.inserted_at)
        .where(
            BenchmarkEvent.task_name == task_name,
            BenchmarkEvent.archive_week.is_(None),
            BenchmarkEvent.inserted_at < cutoff,
            func.date(BenchmarkEvent.inserted_at, "weekday 0", "-6 days").not_in(published),
        )
        .order_by(BenchmarkEvent.inserted_at)
        .limit(1)
    )
    legacy_week = utc_week_start(timestamp=legacy) if legacy else None
    return min((week for week in (assigned, legacy_week) if week is not None), default=None)


def seal_week(*, session: Session, task_name: str, week_start: date) -> None:
    session.execute(insert(ArchiveWeekSeal).values(task_name=task_name, week_start=week_start).on_conflict_do_nothing())


def _week_bounds(*, week_start: date) -> tuple[datetime, datetime]:
    start = datetime.combine(week_start, datetime.min.time(), tzinfo=UTC)
    return start, start + timedelta(days=7)


def archive_week_ready(*, session: Session, task_name: str, week_start: date) -> bool:
    """Return whether every event in the observation week is complete."""
    start, end = _week_bounds(week_start=week_start)
    incomplete = session.scalar(
        text(
            f"""SELECT EXISTS (
                   SELECT 1
                     FROM benchmark_events AS event
                     LEFT JOIN benchmark_labels AS label USING (task_name, event_id)
                    WHERE event.task_name = :task_name
                      AND {WEEK_MEMBERSHIP}
                      AND (
                          label.event_id IS NULL OR EXISTS (
                              SELECT 1 FROM benchmark_models AS model
                               WHERE model.task_name = event.task_name AND model.active
                                 AND event.sequence >= model.start_sequence
                                 AND {event_store._model_processing_pending_clause()}
                          )
                      )
               )"""
        ).bindparams(
            bindparam("start", type_=UTCDateTime()),
            bindparam("end", type_=UTCDateTime()),
        ),
        {"task_name": task_name, "start": start, "end": end, "week_start": week_start.isoformat()},
    )
    return not bool(incomplete)


def archive_rows(*, session: Session, task_name: str, week_start: date) -> list[dict[str, Any]]:
    """Load one complete observation week in deterministic replay order."""
    start, end = _week_bounds(week_start=week_start)
    parameters = {"task_name": task_name, "start": start, "end": end, "week_start": week_start.isoformat()}
    rows = session.execute(
        text(
            f"""SELECT event.event_id, event.sequence, event.event_time, event.inserted_at, event.event,
                      event.replay_order AS observation_order, label.y, label.reason, label.available_at,
                      ready.replay_order AS resolution_order, ready.ready_at
               FROM benchmark_events AS event
               JOIN benchmark_labels AS label USING (task_name, event_id)
               LEFT JOIN benchmark_ready_labels AS ready USING (task_name, event_id)
               WHERE event.task_name = :task_name
                 AND {WEEK_MEMBERSHIP}
                 AND NOT EXISTS (
                   SELECT 1 FROM benchmark_models AS model
                   WHERE model.task_name = event.task_name AND model.active
                     AND event.sequence >= model.start_sequence
                     AND {event_store._model_processing_pending_clause()}
                 )
               ORDER BY event.inserted_at, event.sequence"""
        )
        .bindparams(bindparam("start", type_=UTCDateTime()), bindparam("end", type_=UTCDateTime()))
        .columns(
            event=JSON_TYPE,
            y=JSON_TYPE,
            event_time=UTCDateTime(),
            inserted_at=UTCDateTime(),
            available_at=UTCDateTime(),
            ready_at=UTCDateTime(),
            predictions=JSON_TYPE,
        ),
        parameters,
    ).mappings()
    archive = {row["event_id"]: dict(row, predictions=[]) for row in rows}
    if not archive:
        return []
    predictions = session.execute(
        text(
            f"""SELECT event.event_id, model.model_id, model.created_at AS model_created_at, model.artifact_id,
                       state.predicted_at, state.prediction_status, state.prediction
                FROM benchmark_events AS event
                JOIN benchmark_model_events AS state USING (task_name, event_id)
                JOIN benchmark_models AS model ON model.task_name = state.task_name AND model.model_id = state.model_id
                WHERE event.task_name = :task_name AND {WEEK_MEMBERSHIP}"""
        )
        .bindparams(bindparam("start", type_=UTCDateTime()), bindparam("end", type_=UTCDateTime()))
        .columns(model_created_at=UTCDateTime(), predicted_at=UTCDateTime()),
        parameters,
    )
    for prediction in predictions:
        row = archive.get(prediction.event_id)
        if row is None:
            continue
        # SQLite can store numeric JSON as numbers. Serialize those directly
        # in Python to preserve their precision. Other outputs already contain JSON text.
        value = prediction.prediction
        row["predictions"].append(
            {
                "model_id": prediction.model_id,
                "model_created_at": prediction.model_created_at.isoformat(),
                "artifact_id": prediction.artifact_id,
                "predicted_at": prediction.predicted_at.isoformat(),
                "status": prediction.prediction_status,
                "prediction_json": json.dumps(value) if isinstance(value, int | float) else value,
            }
        )
    for row in archive.values():
        row["predictions"].sort(key=lambda result: result["model_id"])
    return list(archive.values())


def record_archive(
    *,
    session: Session,
    content_sha256: str,
    task_name: str,
    event_date: date,
    path: str,
    row_count: int,
    byte_size: int,
    label_count: int | None = None,
    format_version: int = 1,
    live_rows_retained: bool = False,
) -> bool:
    inserted = session.scalar(
        insert(ArchiveManifest)
        .values(
            content_sha256=content_sha256,
            task_name=task_name,
            event_date=event_date,
            path=path,
            row_count=row_count,
            byte_size=byte_size,
            label_count=row_count if label_count is None else label_count,
            format_version=format_version,
            live_rows_retained=live_rows_retained,
        )
        .on_conflict_do_nothing(index_elements=["task_name", "event_date"])
        .returning(ArchiveManifest.content_sha256)
    )
    return inserted is not None


def next_retained_archive(*, session: Session, task_name: str, cutoff: datetime) -> ArchiveManifest | None:
    """Return the oldest published week past SQLite retention."""
    return session.scalar(
        select(ArchiveManifest)
        .where(
            ArchiveManifest.task_name == task_name,
            ArchiveManifest.live_rows_retained,
            ArchiveManifest.event_date <= (cutoff - timedelta(weeks=1)).date(),
        )
        .order_by(ArchiveManifest.event_date)
        .limit(1)
    )


def purge_retained_archive(*, session: Session, manifest: ArchiveManifest) -> int:
    """Remove a sealed cohort after confirming it matches the published manifest."""
    start, end = _week_bounds(week_start=manifest.event_date)
    ids = list(
        session.scalars(
            text(
                f"""SELECT event.event_id FROM benchmark_events AS event
                    WHERE event.task_name = :task_name AND {WEEK_MEMBERSHIP}"""
            ).bindparams(bindparam("start", type_=UTCDateTime()), bindparam("end", type_=UTCDateTime())),
            {
                "task_name": manifest.task_name,
                "week_start": manifest.event_date.isoformat(),
                "start": start,
                "end": end,
            },
        )
    )
    if len(ids) != manifest.row_count:
        raise RuntimeError(f"retained row count does not match archive {manifest.content_sha256}")
    purge_archived_events(session=session, task_name=manifest.task_name, event_ids=ids)
    manifest.live_rows_retained = False
    return len(ids)


def purge_archived_events(*, session: Session, task_name: str, event_ids: list[str]) -> None:
    """Only call after a manifest was committed for a durable archive target."""
    if not event_ids:
        return
    for offset in range(0, len(event_ids), 500):
        ids = event_ids[offset : offset + 500]
        session.execute(
            delete(BenchmarkLabel).where(BenchmarkLabel.task_name == task_name, BenchmarkLabel.event_id.in_(ids))
        )
        session.execute(
            delete(BenchmarkEvent).where(BenchmarkEvent.task_name == task_name, BenchmarkEvent.event_id.in_(ids))
        )
