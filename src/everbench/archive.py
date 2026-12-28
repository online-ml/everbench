"""Archive completed benchmark rows to replayable Parquet files."""

from __future__ import annotations

import hashlib
import io
import json
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time, timedelta
from functools import lru_cache, partial
from heapq import merge
from itertools import chain
from pathlib import Path
from typing import Any

from river.metrics import ROCAUC
from sqlalchemy.orm import Session, sessionmaker

from everbench import archive_store, event_store
from everbench.config import CONFIG
from everbench.metrics import ExactROCAUC, MetricTracker
from everbench.models import PickledModel, metric_inputs_for, prediction_for
from everbench.records import LabelledExample
from everbench.replay import ArchiveExample, read_examples, replay
from everbench.schema import ModelRegistration
from everbench.tasks import TaskDefinition


@dataclass(frozen=True, kw_only=True)
class PublishedArchive:
    content_sha256: str
    path: str
    row_count: int
    byte_size: int


def storage_configured() -> bool:
    return CONFIG.s3_bucket_name is not None or CONFIG.archive_root is not None


@lru_cache
def _s3_client():
    import boto3

    if not CONFIG.s3_bucket_name or not CONFIG.s3_endpoint_url:
        raise RuntimeError("S3_BUCKET_NAME and S3_ENDPOINT_URL are required for R2 archive storage")
    return boto3.client(
        "s3",
        endpoint_url=CONFIG.s3_endpoint_url,
        region_name=CONFIG.s3_region,
        aws_access_key_id=os.getenv("S3_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("S3_SECRET_ACCESS_KEY"),
        verify=CONFIG.s3_ca_bundle,
    )


def _publish(*, task_name: str, week_start: str, content_sha256: str, payload: bytes) -> tuple[str, int]:
    """Publish immutable archive bytes to R2, or a local development directory."""
    filename = f"events-{content_sha256}.parquet"
    if CONFIG.s3_bucket_name:
        key = f"task={task_name}/week={week_start}/{filename}"
        _s3_client().put_object(
            Bucket=CONFIG.s3_bucket_name, Key=key, Body=payload, ContentType="application/octet-stream"
        )
        return f"s3://{CONFIG.s3_bucket_name}/{key}", len(payload)
    if CONFIG.archive_root is None:
        raise RuntimeError("configure S3_BUCKET_NAME or EVERBENCH_ARCHIVE_ROOT for durable archives")
    directory = CONFIG.archive_root / f"task={task_name}" / f"week={week_start}"
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / filename
    if not output.exists():
        temporary = output.with_suffix(".parquet.tmp")
        temporary.write_bytes(payload)
        temporary.replace(output)
    return str(output), output.stat().st_size


def _s3_location(*, location: str) -> tuple[str, str] | None:
    if not location.startswith("s3://"):
        return None
    bucket, key = location.removeprefix("s3://").split("/", 1)
    if bucket != CONFIG.s3_bucket_name:
        raise FileNotFoundError("archive is not in the configured R2 bucket")
    return bucket, key


def read_archive(*, location: str) -> bytes:
    if remote := _s3_location(location=location):
        bucket, key = remote
        body = _s3_client().get_object(Bucket=bucket, Key=key)["Body"]
        try:
            return body.read()
        finally:
            body.close()
    return Path(location).read_bytes()


def stream_archive(*, location: str, chunk_size: int = 1024 * 1024) -> Iterator[bytes]:
    """Yield an archive without buffering the entire object in web-process memory."""
    if remote := _s3_location(location=location):
        bucket, key = remote
        body = _s3_client().get_object(Bucket=bucket, Key=key)["Body"]
        try:
            yield from body.iter_chunks(chunk_size=chunk_size)
        finally:
            body.close()
        return
    with Path(location).open("rb") as source:
        while chunk := source.read(chunk_size):
            yield chunk


def archive_size(*, location: str) -> int:
    if remote := _s3_location(location=location):
        bucket, key = remote
        return int(_s3_client().head_object(Bucket=bucket, Key=key)["ContentLength"])
    return Path(location).stat().st_size


def _observation_order(*, observation: ArchiveExample) -> int:
    if observation.observation_order is None:
        raise ValueError("warm-up requires archives with recorded availability order")
    return observation.observation_order


def _score_cohorts(
    *, observations: Iterable[ArchiveExample], week_start: date, include_warmup: bool
) -> Iterator[ArchiveExample]:
    week_end = week_start + timedelta(days=7)
    first_week = week_start - timedelta(days=7) if include_warmup else week_start
    for observation in observations:
        if observation.origin_at is None:
            raise ValueError("weekly scoring requires the observation's source timestamp")
        day = observation.origin_at.astimezone(UTC).date()
        if first_week <= day < week_end:
            score = day >= week_start
            yield observation if score == observation.score else replace(observation, score=score)


def _archive_tracker(*, task: TaskDefinition, exact: bool) -> MetricTracker:
    tracker = MetricTracker.fresh(problem_type=task.PROBLEM_TYPE, prototypes=task.METRICS)
    if exact:
        for name, metric in tracker.metrics.items():
            if isinstance(metric, ROCAUC):
                tracker.metrics[name] = ExactROCAUC(pos_val=metric.pos_val)
    return tracker


def score_recorded_predictions(
    *, task: TaskDefinition, data: bytes, week_start: date, model: ModelRegistration
) -> dict[str, Any]:
    """Score the original API outputs on the labeled edits they cover."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(pa.BufferReader(data))
    columns = ["event_origin_at", "label"]
    if "predictions" in parquet.schema_arrow.names:
        columns.append("predictions")
    week_end = week_start + timedelta(days=7)
    created_at = model.created_at.isoformat()
    tracker = _archive_tracker(task=task, exact=True)
    inputs_for = partial(metric_inputs_for, task=task)
    observations = predictions = targets = 0
    for batch in parquet.iter_batches(columns=columns):
        for row in batch.to_pylist():
            day = datetime.fromisoformat(row["event_origin_at"]).astimezone(UTC).date()
            if not week_start <= day < week_end:
                continue
            observations += 1
            target = row["label"]
            targets += target is not None
            for prediction in row.get("predictions", ()):
                if (
                    prediction["model_id"] == model.model_id
                    and prediction["model_created_at"] == created_at
                    and prediction["artifact_id"] == model.artifact_id
                    and prediction["status"] == "predicted"
                ):
                    predictions += 1
                    if target is not None:
                        tracker.update(
                            y_true=target, prediction=json.loads(prediction["prediction_json"]), inputs_for=inputs_for
                        )
                    break
    return {
        "predictions": predictions,
        "targets": targets,
        "labels": tracker.observations,
        "metrics": tracker.values(),
        "unavailable_predictions": observations - predictions,
    }


def replay_archive(
    *, task: TaskDefinition, uploaded_model: Any, path: Path | bytes, warmup_path: Path | bytes | None = None
) -> dict[str, Any]:
    """Backtest an uploaded model against an archive.

    Ordered archives replay receipt and resolution in their recorded order.
    Warm-up observations contribute to learning and the scored archive supplies
    the metric population. Legacy archives replay using their timestamps.
    """
    model = PickledModel(model_id="backtest", model=uploaded_model)
    remaining = read_examples(path=path)
    first = next(remaining, None)
    observations = chain(() if first is None else (first,), remaining)
    ordered = first is not None and first.observation_order is not None
    tracker = _archive_tracker(task=task, exact=ordered)
    week_start = first.archive_week if first is not None else None
    if warmup_path is not None:
        if not ordered:
            raise ValueError("warm-up requires archives with recorded availability order")
        warmup = read_examples(path=warmup_path, score=False)
        warmup_first = next(warmup, None)
        if week_start is not None and (
            warmup_first is None or warmup_first.archive_week != week_start - timedelta(weeks=1)
        ):
            raise ValueError("warm-up archive must be the immediately preceding UTC week")
        observations = merge(
            chain(() if warmup_first is None else (warmup_first,), warmup),
            observations,
            key=lambda observation: _observation_order(observation=observation),
        )
    if week_start is not None:
        observations = _score_cohorts(
            observations=observations, week_start=week_start, include_warmup=warmup_path is not None
        )
    result = replay(
        observations=observations,
        predict=partial(prediction_for, task=task, model=model),
        score=lambda *, target, prediction: tracker.update(
            y_true=target,
            prediction=prediction,
            inputs_for=partial(metric_inputs_for, task=task),
        ),
        learn=model.learn_one if model.supports_learning else None,
    )
    report = {
        "predictions": result.predictions,
        "labels": tracker.observations,
        "metrics": tracker.values(),
        "timing_seconds": {
            "predict": result.predict_seconds,
            "learn": result.learn_seconds,
            "total": result.predict_seconds + result.learn_seconds,
        },
    }
    if ordered:
        report.update(
            targets=result.targets,
            warmup_predictions=result.warmup_predictions,
            unavailable_predictions=result.unavailable_predictions,
        )
    return report


def _record(*, row: dict, format_version: int) -> dict:
    """Use JSON strings for task-varying raw event payloads while keeping tabular columns."""
    record = {
        "event_id": row["event_id"],
        # ``event_sequence`` makes same-timestamp replay deterministic. It is
        # the durable ordering assigned when Everbench accepted the event.
        "event_sequence": row["sequence"],
        "event_available_at": row["inserted_at"].isoformat(),
        "payload_json": json.dumps(row["event"], sort_keys=True, separators=(",", ":")),
        "label": row["y"],
        "label_reason": row["reason"],
        "label_available_at": row["available_at"].isoformat(),
        "predictions": row["predictions"],
    }
    if format_version == 2:
        record.update(
            observation_order=row["observation_order"],
            resolution_order=row["resolution_order"],
            event_origin_at=row["event_time"].isoformat(),
            label_source_at=record["label_available_at"],
            label_available_at=row["ready_at"].isoformat(),
        )
    return record


def _publish_records(*, task_name: str, week_start: date, records: list[dict]) -> PublishedArchive:
    import pyarrow as pa
    import pyarrow.parquet as pq

    identity = {"task_name": task_name, "records": records}
    table = pa.Table.from_pylist(records)
    # Empty lists and skipped predictions must have the same schema as scores.
    prediction_type = pa.list_(
        pa.struct(
            [
                ("artifact_id", pa.string()),
                ("model_created_at", pa.string()),
                ("model_id", pa.string()),
                ("predicted_at", pa.string()),
                ("prediction_json", pa.string()),
                ("status", pa.string()),
            ]
        )
    )
    index = table.schema.get_field_index("predictions")
    table = table.set_column(index, "predictions", table.column(index).cast(prediction_type))
    if "observation_order" in table.column_names:
        identity["week_start"] = week_start.isoformat()
        table = table.replace_schema_metadata({b"everbench.week_start": week_start.isoformat().encode()})
    content_sha256 = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    buffer = io.BytesIO()
    pq.write_table(table, buffer, compression="zstd")
    location, byte_size = _publish(
        task_name=task_name, week_start=week_start.isoformat(), content_sha256=content_sha256, payload=buffer.getvalue()
    )
    return PublishedArchive(content_sha256=content_sha256, path=location, row_count=len(records), byte_size=byte_size)


def archive_week_closed(*, week_start: date, cutoff: datetime) -> bool:
    """Return whether an entire UTC availability week is past the cutoff."""
    week_end = datetime.combine(week_start + timedelta(days=7), time.min, UTC)
    return cutoff >= week_end


def archive_cutoff(*, task: TaskDefinition, now: datetime) -> datetime:
    """Wait for the task's labeling horizon before publishing the archive."""
    label_delay = timedelta(seconds=task.label_policy.close_after_seconds if task.label_policy else 0)
    return now - label_delay


def archive_once(*, sessions: sessionmaker[Session], task: TaskDefinition) -> int:
    """Archive one complete observation week into one Parquet file.

    Files have a deterministic content-hash name. A crash after file creation
    and before committing the manifest can therefore be safely retried without
    creating a duplicate replay dataset.
    """
    if not storage_configured():
        raise RuntimeError("configure S3_BUCKET_NAME or EVERBENCH_ARCHIVE_ROOT for durable archives")
    cutoff = archive_cutoff(task=task, now=datetime.now(UTC))
    with sessions() as session:
        week_start = archive_store.next_archive_week(session=session, task_name=task.TASK_NAME, cutoff=cutoff)
        if week_start is None:
            return 0
        if not archive_week_closed(week_start=week_start, cutoff=cutoff):
            return 0
    with sessions.begin() as session:
        event_store.lock_task_ingest(session=session, task_name=task.TASK_NAME)
        if archive_store.archive_for_week(session=session, task_name=task.TASK_NAME, event_date=week_start):
            return 0
        if not archive_store.archive_week_ready(session=session, task_name=task.TASK_NAME, week_start=week_start):
            return 0
        archive_store.seal_week(session=session, task_name=task.TASK_NAME, week_start=week_start)
    with sessions() as session:
        rows = archive_store.archive_rows(session=session, task_name=task.TASK_NAME, week_start=week_start)
    if not rows:
        return 0
    has_replay_order = all(
        row["observation_order"] is not None and row["resolution_order"] is not None and row["ready_at"] is not None
        for row in rows
    )
    format_version = 2 if has_replay_order else 1
    if has_replay_order:
        rows.sort(key=lambda row: row["observation_order"])
    records = [_record(row=row, format_version=format_version) for row in rows]
    published = _publish_records(task_name=task.TASK_NAME, week_start=week_start, records=records)
    with sessions.begin() as session:
        inserted = archive_store.record_archive(
            session=session,
            content_sha256=published.content_sha256,
            task_name=task.TASK_NAME,
            event_date=week_start,
            path=published.path,
            row_count=published.row_count,
            byte_size=published.byte_size,
            label_count=sum(row["y"] is not None for row in rows),
            format_version=format_version,
            live_rows_retained=True,
        )
        if not inserted:
            existing = archive_store.archive_for_week(session=session, task_name=task.TASK_NAME, event_date=week_start)
            if existing is None or existing.content_sha256 != published.content_sha256:
                raise RuntimeError(f"archive week {task.TASK_NAME}/{week_start} already has a different file")
    return published.row_count if inserted else 0


def purge_expired_archive(*, sessions: sessionmaker[Session], task: TaskDefinition, now: datetime) -> int:
    """Purge one published cohort after its SQLite retention period ends."""
    cutoff = now - timedelta(days=CONFIG.archive_after_days)
    with sessions() as session:
        manifest = archive_store.next_retained_archive(session=session, task_name=task.TASK_NAME, cutoff=cutoff)
    if manifest is None:
        return 0
    if archive_size(location=manifest.path) != manifest.byte_size:
        raise ValueError(f"archive {manifest.content_sha256} has an unexpected byte count")
    with sessions.begin() as session:
        event_store.lock_task_ingest(session=session, task_name=task.TASK_NAME)
        current = archive_store.task_archive(
            session=session, task_name=task.TASK_NAME, content_sha256=manifest.content_sha256
        )
        if current is None or not current.live_rows_retained:
            return 0
        return archive_store.purge_retained_archive(session=session, manifest=current)


def latest_labelled_examples(*, manifests: list, limit: int = 5) -> list[LabelledExample]:
    """Read recent examples from the newest weekly archive files."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    examples: list[LabelledExample] = []
    for manifest in manifests:
        if len(examples) >= limit:
            break
        parquet = pq.ParquetFile(pa.BufferReader(read_archive(location=manifest.path)))
        for index in range(parquet.num_row_groups - 1, -1, -1):
            rows = parquet.read_row_group(index, columns=["event_id", "payload_json", "label"]).to_pylist()
            for row in reversed(rows):
                if row["label"] is None:
                    continue
                examples.append(
                    LabelledExample(
                        event_id=row["event_id"], payload=json.loads(row["payload_json"]), target=row["label"]
                    )
                )
                if len(examples) == limit:
                    break
            if len(examples) == limit:
                break
    return list(reversed(examples))
