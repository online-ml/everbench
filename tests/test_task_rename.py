from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from alembic.config import Config
from sqlalchemy import select, text

from alembic import command
from everbench import archive_store, event_store, model_store, reporting
from everbench.db import make_session_factory
from everbench.records import Observation
from everbench.schema import Base, ModelEventState, ReadyLabel, StreamCursor, WeeklyModelScore


def test_task_rename_preserves_linked_rows(*, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    database_url = f"sqlite:///{tmp_path / 'everbench.db'}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    sessions = make_session_factory(url=database_url)
    engine = sessions.kw["bind"]
    Base.metadata.create_all(engine)
    old = "wiki-liftwing"
    new = "enwiki-revert-risk"
    event_id = "enwiki:123"
    now = datetime.now(UTC)
    with sessions.begin() as session:
        reporting.register_tasks(session=session, task_names=[old, "dummy"])
        model, _ = model_store.register_model(
            session=session, task_name=old, model_id="baseline", owner="test", artifact_id="fixture"
        )
        event_store.add_events(
            session=session,
            task_name=old,
            events=[Observation(event_id=event_id, timestamp=now.timestamp(), payload={})],
        )
        event_store.add_predictions(session=session, task_name=old, model_id="baseline", predictions={event_id: 0.8})
        event_store.add_labels(
            session=session,
            task_name=old,
            labels=[event_store.LabelInput(event_id=event_id, y=1, reason="test")],
        )
        event_store.save_stream_cursor(session=session, task_name=old, stream_name="events", event_id="cursor")
        session.add(
            WeeklyModelScore(
                task_name=old,
                week_start=date(2026, 12, 21),
                model_id=model.model_id,
                model_created_at=model.created_at,
                artifact_id="fixture",
                archive_sha256="b" * 64,
                warmup_sha256="a" * 64,
                metrics={"ROCAUC": 0.8},
                predictions=50,
                targets=50,
                scored=50,
                unavailable_predictions=0,
            )
        )
        archive_store.record_archive(
            session=session,
            content_sha256="a" * 64,
            task_name=old,
            event_date=date(2026, 12, 14),
            path="/data/archives/task=wiki-liftwing/old.parquet",
            row_count=100,
            byte_size=1000,
        )

    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    config.set_main_option("path_separator", "os")
    command.stamp(config, "0024_weekly_rocauc")
    command.upgrade(config, "0025_rename_enwiki_task")

    with sessions() as session:
        assert reporting.task_names(session=session) == ["dummy", new]
        prediction = session.get(ModelEventState, (new, event_id, "baseline"))
        assert prediction is not None and prediction.prediction == 0.8
        assert session.get(ReadyLabel, (new, event_id)) is not None
        cursor = session.get(StreamCursor, (new, "events"))
        assert cursor is not None and cursor.event_id == "cursor"
        score = session.scalar(select(WeeklyModelScore).where(WeeklyModelScore.task_name == new))
        assert score is not None and score.metrics["ROCAUC"] == 0.8 and score.scored == 50
        (manifest,) = archive_store.task_archives(session=session, task_name=new)
        assert manifest.path == "/data/archives/task=wiki-liftwing/old.parquet"
        assert not session.execute(text("PRAGMA foreign_key_check")).first()
    engine.dispose()
