"""The production archiver runs to completion in a separate interpreter."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from sqlalchemy import select

from everbench import event_store
from everbench.db import make_session_factory
from everbench.records import Observation, utc_week_start
from everbench.schema import ArchiveManifest, Base, BenchmarkEvent


def test_archive_once_command_publishes_and_purges_in_child(*, tmp_path: Path) -> None:
    database = tmp_path / "everbench.db"
    sessions = make_session_factory(url=f"sqlite:///{database}")
    Base.metadata.create_all(sessions.kw["bind"])
    boundary = utc_week_start(timestamp=datetime.now(UTC) - timedelta(weeks=2))
    monday = datetime.combine(boundary, datetime.min.time(), tzinfo=UTC)
    old = monday - timedelta(seconds=1)
    with sessions.begin() as session:
        event_store.add_events(
            session=session,
            task_name="dummy",
            events=[Observation(event_id="old", timestamp=old.timestamp(), payload={"value": 1})],
        )
        event = session.get(BenchmarkEvent, {"task_name": "dummy", "event_id": "old"})
        assert event is not None
        event.inserted_at = monday + timedelta(seconds=1)
        source_label_at = old + timedelta(minutes=5)
        event_store.add_labels(
            session=session,
            task_name="dummy",
            labels=[event_store.LabelInput(event_id="old", y=1, reason="test", available_at=source_label_at)],
            policy=None,
        )

    task_file = Path(__file__).resolve().parents[1] / "tasks/dummy/task.py"
    command = [sys.executable, "-m", "everbench.cli", "archive-once", str(task_file)]
    environment = os.environ | {
        "DATABASE_URL": f"sqlite:///{database}",
        "EVERBENCH_ARCHIVE_ROOT": str(tmp_path / "archives"),
        # Keep a local .env from selecting the production object store.
        "S3_BUCKET_NAME": "",
    }
    assert subprocess.check_output(command, text=True, env=environment).strip() == "1"
    assert subprocess.check_output(command, text=True, env=environment).strip() == "0"
    with sessions() as session:
        assert session.get(BenchmarkEvent, {"task_name": "dummy", "event_id": "old"}) is not None
        assert session.scalars(select(ArchiveManifest)).one().live_rows_retained

    purge = [sys.executable, "-m", "everbench.cli", "purge-archive-once", str(task_file)]
    assert subprocess.check_output(purge, text=True, env=environment).strip() == "1"
    assert subprocess.check_output(purge, text=True, env=environment).strip() == "0"

    with sessions() as session:
        assert session.get(BenchmarkEvent, {"task_name": "dummy", "event_id": "old"}) is None
        manifest = session.scalars(select(ArchiveManifest)).one()
        assert not manifest.live_rows_retained
        assert manifest.format_version == 2
        assert manifest.event_date == boundary - timedelta(weeks=1)
        (row,) = pq.read_table(manifest.path).to_pylist()
    assert row["observation_order"] < row["resolution_order"]
    assert row["label_source_at"] == source_label_at.isoformat()
    assert datetime.fromisoformat(row["label_available_at"]) > source_label_at
    assert row["predictions"] == []
    prediction_type = pq.read_schema(manifest.path).field("predictions").type
    assert prediction_type.value_type.field("prediction_json").type == pa.string()
    with sessions.begin() as session:
        event_store.add_events(
            session=session,
            task_name="dummy",
            events=[Observation(event_id="late", timestamp=old.timestamp(), payload={})],
        )
        late = session.get(BenchmarkEvent, ("dummy", "late"))
        assert late is not None
        assert late.event_time == old
        assert late.archive_week == utc_week_start(timestamp=late.inserted_at)
    sessions.kw["bind"].dispose()
