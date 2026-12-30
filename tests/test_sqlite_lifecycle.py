from __future__ import annotations

import json
import runpy
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from math import log
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any, cast
from uuid import uuid4

import pyarrow.parquet as pq
import pytest
from river import metrics
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from everbench import archive, archive_store, artifacts, event_store, model_store, reporting, weekly, weekly_replay
from everbench.config import CONFIG
from everbench.db import make_session_factory
from everbench.learner import learn_once
from everbench.live_scores import LiveScores
from everbench.models import PredictionUnavailable
from everbench.records import Observation, utc_week_start
from everbench.schema import (
    ArchiveManifest,
    Base,
    BenchmarkEvent,
    BenchmarkLabel,
    ModelEventState,
    ModelRegistration,
    ReadyLabel,
    TaskRegistration,
    WeeklyModelScore,
)
from everbench.tasks import LabelPolicy, TaskDefinition, load_task


class BrokenModel:
    def predict_one(self, *, event_id: str, event: dict[str, Any]) -> float:
        del event_id, event
        raise RuntimeError("intentional test failure")


class WorkingModel:
    def predict_one(self, *, event_id: str, event: dict[str, Any]) -> float:
        del event_id, event
        return 0.5


class SelectiveModel:
    def predict_one(self, *, event_id: str, event: dict[str, Any]) -> float:
        del event
        if event_id == "unavailable":
            raise PredictionUnavailable("upstream could not score this event")
        return 0.75


class CountingModel:
    def __init__(self) -> None:
        self.learned = []

    def predict_one(self, *, event_id: str, event: dict) -> float:
        return 0.0

    def learn_one(self, *, event_id: str, event: dict, label: float) -> None:
        self.learned.append(event_id)


@pytest.fixture(scope="module")
def sessions(tmp_path_factory: pytest.TempPathFactory) -> Iterator[sessionmaker[Session]]:  # noqa: PLR0917 -- pytest fixture
    path = tmp_path_factory.mktemp("sqlite-lifecycle") / "everbench.db"
    factory = make_session_factory(url=f"sqlite:///{path}")
    Base.metadata.create_all(factory.kw["bind"])
    yield factory
    bind = factory.kw.get("bind")
    if bind is not None:
        bind.dispose()


@pytest.fixture(autouse=True)
def signing_key(*, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVERBENCH_MODEL_SIGNING_KEY", "sqlite-test-signing-key")


def test_archive_keeps_predictions_before_purging_live_rows(
    *, sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    task_name = f"archive-test-{uuid4()}"
    event_id = "event"
    inserted_at = datetime.now(UTC) - timedelta(days=15)
    week_start = inserted_at.date() - timedelta(days=inserted_at.weekday())
    with sessions.begin() as session:
        event_store.add_events(
            session=session,
            task_name=task_name,
            events=[
                Observation(
                    event_id=event_id,
                    timestamp=(inserted_at - timedelta(seconds=1)).timestamp(),
                    payload={"value": 1.0},
                )
            ],
        )
        event = session.get(BenchmarkEvent, {"task_name": task_name, "event_id": event_id})
        assert event is not None
        event.inserted_at = inserted_at
        event_store.add_labels(
            session=session,
            task_name=task_name,
            labels=[event_store.LabelInput(event_id=event_id, y=1, reason="test")],
            policy=None,
        )
        payload = artifacts.dumps(model=WorkingModel())
        artifact = model_store.store_artifact(
            session=session, payload=payload, signature=artifacts.sign(payload=payload), metadata={}
        )
        registration, _ = model_store.register_model(
            session=session, task_name=task_name, model_id="retired", owner="test", artifact_id=artifact.artifact_id
        )
        registration.active = False
        skipped, _ = model_store.register_model(
            session=session, task_name=task_name, model_id="missing", owner="test", artifact_id=artifact.artifact_id
        )
        skipped.active = False
        scalar, _ = model_store.register_model(
            session=session, task_name=task_name, model_id="scalar", owner="test", artifact_id=artifact.artifact_id
        )
        scalar.active = False
        session.flush()
        artifact_id = artifact.artifact_id
        model_created_at = registration.created_at.isoformat()
        scalar_prediction = 0.12345678901234568
        session.add_all(
            [
                ModelEventState(
                    task_name=task_name,
                    event_id=event_id,
                    model_id="retired",
                    prediction={"positive": 0.75, "negative": 0.25},
                    prediction_status="predicted",
                    predicted_at=inserted_at,
                ),
                ModelEventState(
                    task_name=task_name,
                    event_id=event_id,
                    model_id="missing",
                    prediction_status="skipped",
                    prediction_reason="unavailable",
                ),
                ModelEventState(
                    task_name=task_name,
                    event_id=event_id,
                    model_id="scalar",
                    prediction=scalar_prediction,
                    prediction_status="predicted",
                ),
            ]
        )

    monkeypatch.setattr(
        archive,
        "CONFIG",
        replace(
            CONFIG,
            archive_root=tmp_path,
            s3_bucket_name=None,
            archive_after_days=7,
        ),
    )

    task = cast(TaskDefinition, SimpleNamespace(TASK_NAME=task_name, label_policy=None))
    assert archive.archive_once(sessions=sessions, task=task) == 1
    assert archive.archive_once(sessions=sessions, task=task) == 0
    boundary = datetime.combine(week_start + timedelta(weeks=1), datetime.min.time(), tzinfo=UTC)
    assert archive.purge_expired_archive(sessions=sessions, task=task, now=boundary + timedelta(days=6)) == 0
    with sessions() as session:
        assert reporting.task_stats(session=session, task_name=task_name) == {"events": 1, "labels": 1}
        assert session.get(BenchmarkEvent, (task_name, event_id)) is not None
    assert archive.purge_expired_archive(sessions=sessions, task=task, now=boundary + timedelta(days=7)) == 1

    with sessions() as session:
        assert session.get(BenchmarkEvent, {"task_name": task_name, "event_id": event_id}) is None
        assert session.get(BenchmarkLabel, {"task_name": task_name, "event_id": event_id}) is None
        assert reporting.task_stats(session=session, task_name=task_name) == {"events": 1, "labels": 1}
        assert (
            session.get(
                ModelEventState,
                {"task_name": task_name, "event_id": event_id, "model_id": "retired"},
            )
            is None
        )
        manifests = list(session.scalars(select(ArchiveManifest).where(ArchiveManifest.task_name == task_name)))
        assert len(manifests) == 1
        assert manifests[0].row_count == 1
        (row,) = pq.read_table(manifests[0].path, columns=["predictions"]).to_pylist()
        missing, predicted, scalar = row["predictions"]
        assert missing["model_id"] == "missing"
        assert missing["status"] == "skipped"
        assert missing["prediction_json"] is None
        assert json.loads(predicted.pop("prediction_json")) == {"positive": 0.75, "negative": 0.25}
        assert predicted == {
            "artifact_id": artifact_id,
            "model_created_at": model_created_at,
            "model_id": "retired",
            "predicted_at": inserted_at.isoformat(),
            "status": "predicted",
        }
        assert scalar["model_id"] == "scalar"
        assert json.loads(scalar["prediction_json"]) == scalar_prediction
        assert (
            archive_store.archive_for_week(session=session, task_name=task_name, event_date=manifests[0].event_date)
            == manifests[0]
        )
        assert manifests[0].event_date == week_start
        assert not archive_store.record_archive(
            session=session,
            content_sha256="f" * 64,
            task_name=task_name,
            event_date=manifests[0].event_date,
            path="different.parquet",
            row_count=1,
            byte_size=1,
        )


def test_task_stats_include_archives_and_exclude_orphan_labels(*, sessions: sessionmaker[Session]) -> None:
    task_name = f"stats-test-{uuid4()}"
    with sessions.begin() as session:
        event_store.add_events(
            session=session,
            task_name=task_name,
            events=[Observation(event_id="live", timestamp=datetime.now(UTC).timestamp(), payload={"value": 1.0})],
        )
        event_store.add_labels(
            session=session,
            task_name=task_name,
            labels=[
                event_store.LabelInput(event_id="live", y=1, reason="test"),
                event_store.LabelInput(event_id="orphan", y=1, reason="test"),
            ],
            policy=None,
        )
        session.add(
            ArchiveManifest(
                content_sha256=uuid4().hex,
                task_name=task_name,
                event_date=datetime.now(UTC).date(),
                path="test.parquet",
                row_count=7,
                byte_size=1,
            )
        )

    with sessions() as session:
        assert reporting.task_stats(session=session, task_name=task_name) == {"events": 8, "labels": 8}

    with sessions.begin() as session:
        event_store.add_events(
            session=session,
            task_name=task_name,
            events=[Observation(event_id="live", timestamp=datetime.now(UTC).timestamp(), payload={"value": 1.0})],
        )
        event_store.add_labels(
            session=session,
            task_name=task_name,
            labels=[event_store.LabelInput(event_id="live", y=1, reason="test")],
            policy=None,
        )

    with sessions() as session:
        assert reporting.task_stats(session=session, task_name=task_name) == {"events": 8, "labels": 8}


def test_task_names_are_registered_once_and_sorted(*, sessions: sessionmaker[Session]) -> None:
    prefix = f"task-names-{uuid4()}"
    first, second = (f"{prefix}-{suffix}" for suffix in ("a", "b"))
    with sessions.begin() as session:
        reporting.register_tasks(session=session, task_names=[second, first])
        reporting.register_tasks(session=session, task_names=[first])

    with sessions() as session:
        names = reporting.task_names(session=session)

    assert names == sorted(set(names))
    assert {first, second} <= set(names)


def test_task_counts_follow_committed_matched_events(*, sessions: sessionmaker[Session]) -> None:
    task_name = f"counter-lifecycle-test-{uuid4()}"
    with sessions.begin() as session:
        event_store.add_labels(
            session=session,
            task_name=task_name,
            labels=[event_store.LabelInput(event_id="first", y=1, reason="early")],
            policy=None,
        )

    with sessions() as session:
        assert reporting.task_stats(session=session, task_name=task_name) == {"events": 0, "labels": 0}

    with sessions.begin() as session:
        event_store.add_events(
            session=session,
            task_name=task_name,
            events=[
                Observation(event_id="first", timestamp=datetime.now(UTC).timestamp(), payload={}),
                Observation(event_id="second", timestamp=datetime.now(UTC).timestamp(), payload={}),
            ],
        )

    with sessions() as session:
        assert reporting.task_stats(session=session, task_name=task_name) == {"events": 2, "labels": 1}

    with pytest.raises(RuntimeError, match="roll back"):
        with sessions.begin() as session:
            event_store.add_events(
                session=session,
                task_name=task_name,
                events=[Observation(event_id="third", timestamp=datetime.now(UTC).timestamp(), payload={})],
            )
            raise RuntimeError("roll back")

    with sessions.begin() as session:
        event = session.get(BenchmarkEvent, {"task_name": task_name, "event_id": "first"})
        assert event is not None
        session.delete(event)

    with sessions() as session:
        assert reporting.task_stats(session=session, task_name=task_name) == {"events": 1, "labels": 0}
        assert session.get(BenchmarkLabel, {"task_name": task_name, "event_id": "first"}) is not None


def test_task_stats_reflect_writes_in_the_same_session(*, sessions: sessionmaker[Session]) -> None:
    task_name = f"counter-session-test-{uuid4()}"
    with sessions.begin() as session:
        reporting.register_tasks(session=session, task_names=[task_name])
        task = session.get(TaskRegistration, task_name)
        assert task is not None
        assert reporting.task_stats(session=session, task_name=task_name) == {"events": 0, "labels": 0}
        event_store.add_events(
            session=session,
            task_name=task_name,
            events=[Observation(event_id="event", timestamp=datetime.now(UTC).timestamp(), payload={})],
        )
        assert reporting.task_stats(session=session, task_name=task_name) == {"events": 1, "labels": 0}


def test_failed_model_does_not_block_healthy_model(
    *, sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    from everbench import learner

    monkeypatch.setattr(
        learner,
        "CONFIG",
        replace(CONFIG, model_checkpoint_seconds=0.000001, model_retry_initial_seconds=3_600),
    )
    task_name = f"model-test-{uuid4()}"
    task = replace(load_task(path="tasks/dummy/task.py"), TASK_NAME=task_name, METRICS=(metrics.Accuracy(),))
    with sessions.begin() as session:
        for model_id, model in (("broken", BrokenModel()), ("working", WorkingModel())):
            payload = artifacts.dumps(model=model)
            artifact = model_store.store_artifact(
                session=session, payload=payload, signature=artifacts.sign(payload=payload), metadata={}
            )
            model_store.register_model(
                session=session, task_name=task_name, model_id=model_id, owner="test", artifact_id=artifact.artifact_id
            )
        event_store.add_events(
            session=session,
            task_name=task_name,
            events=[Observation(event_id="event", timestamp=datetime.now(UTC).timestamp(), payload={"value": 1.0})],
        )

    with sessions.begin() as session:
        learn_once(session=session, task=task)

    with sessions() as session:
        broken = session.get(ModelRegistration, {"task_name": task_name, "model_id": "broken"})
        assert broken is not None
        assert broken.failure_count == 1
        assert broken.active
        assert broken.disabled_until is not None
        assert (
            session.get(
                ModelEventState,
                {"task_name": task_name, "event_id": "event", "model_id": "working"},
            )
            is not None
        )
        leaderboard = {row["model_id"]: row for row in reporting.task_leaderboard(session=session, task_name=task_name)}
        assert leaderboard["working"]["model_bytes"] > 0
        assert leaderboard["working"]["created_at"] is not None
        assert leaderboard["broken"]["error_count"] == 1
        assert leaderboard["broken"]["skipped"] == 1

    with sessions.begin() as session:
        event_store.add_labels(
            session=session,
            task_name=task_name,
            labels=[event_store.LabelInput(event_id="event", y=1, reason="test")],
            policy=None,
        )
        learn_once(session=session, task=task)

    with sessions() as session:
        leaderboard = {row["model_id"]: row for row in reporting.task_leaderboard(session=session, task_name=task_name)}
        assert leaderboard["broken"]["error_count"] == 1
        assert leaderboard["broken"]["skipped"] == 2
        checkpoint = model_store.latest_snapshot(session=session, task_name=task_name, model_id="broken")
        assert checkpoint is not None
        assert checkpoint.checkpoint_ready_sequence is not None
        assert event_store.completed_labelled_events(session=session, task_name=task_name, event_ids=["event"]) == [
            "event"
        ]


def test_prediction_unavailable_skips_only_one_event(*, sessions: sessionmaker[Session]) -> None:
    task_name = f"prediction-unavailable-{uuid4()}"
    task = replace(
        load_task(path="tasks/dummy/task.py"),
        TASK_NAME=task_name,
        METRICS=(metrics.Accuracy(), metrics.ROCAUC()),
    )
    with sessions.begin() as session:
        payload = artifacts.dumps(model=SelectiveModel())
        artifact = model_store.store_artifact(
            session=session, payload=payload, signature=artifacts.sign(payload=payload), metadata={}
        )
        model_store.register_model(
            session=session, task_name=task_name, model_id="selective", owner="test", artifact_id=artifact.artifact_id
        )
        event_store.add_events(
            session=session,
            task_name=task_name,
            events=[
                Observation(event_id=event_id, timestamp=datetime.now(UTC).timestamp(), payload={})
                for event_id in ("unavailable", "predicted")
            ],
        )
        results = learn_once(session=session, task=task)

    assert [(result.predicted, result.skipped) for result in results] == [(1, 1)]
    with sessions() as session:
        registration = model_store.model_registration(session=session, task_name=task_name, model_id="selective")
        assert registration is not None
        assert registration.failure_count == 0
        assert registration.error_count == 0
        assert registration.skipped_predictions == 1
        unavailable = session.get(
            ModelEventState,
            {"task_name": task_name, "event_id": "unavailable", "model_id": "selective"},
        )
        predicted = session.get(
            ModelEventState,
            {"task_name": task_name, "event_id": "predicted", "model_id": "selective"},
        )
        assert unavailable is not None and unavailable.prediction_status == "skipped"
        assert unavailable.prediction_reason == "prediction-unavailable"
        assert predicted is not None and predicted.prediction_status == "predicted"

    with sessions.begin() as session:
        event_store.add_labels(
            session=session,
            task_name=task_name,
            labels=[event_store.LabelInput(event_id="predicted", y=1, reason="test")],
        )
        results = learn_once(session=session, task=task)
        assert results[0].evaluated == 1
        score = session.scalar(select(WeeklyModelScore).where(WeeklyModelScore.task_name == task_name))
        assert score is None


def test_weekly_replay_scores_only_the_source_week_and_survives_model_removal(
    *, sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    task = replace(load_task(path="tasks/enwiki_revert_risk/task.py"), TASK_NAME=f"weekly-rocauc-{uuid4()}")
    now = datetime.now(UTC)
    scored_week = utc_week_start(timestamp=now - timedelta(weeks=2))
    start = datetime.combine(scored_week, datetime.min.time(), tzinfo=UTC)
    sunday = start + timedelta(days=6, hours=23, minutes=59)
    monday = start + timedelta(weeks=1)
    model_path = tmp_path / "model.py"
    model_path.write_text(
        "class Model:\n"
        "    def predict_one(self, *, event_id, event):\n"
        "        return 0.5\n\n"
        "def build_model():\n"
        "    return Model()\n"
    )
    events = [
        Observation(event_id="warmup", timestamp=(start - timedelta(minutes=1)).timestamp(), payload={}),
        Observation(event_id="positive", timestamp=sunday.timestamp(), payload={}),
        Observation(event_id="negative", timestamp=sunday.timestamp(), payload={}),
        Observation(event_id="unknown", timestamp=sunday.timestamp(), payload={}),
    ]
    with sessions.begin() as session:
        event_store.add_events(session=session, task_name=task.TASK_NAME, events=events)
        for event_id in ("positive", "negative", "unknown"):
            event = session.get(BenchmarkEvent, (task.TASK_NAME, event_id))
            assert event is not None
            event.inserted_at = monday + timedelta(seconds=5)
        event_store.add_labels(
            session=session,
            task_name=task.TASK_NAME,
            labels=[
                event_store.LabelInput(event_id=identifier, y=target, reason="test")
                for identifier, target in (("warmup", 0), ("positive", 1), ("negative", 0), ("unknown", None))
            ],
        )
        payload = artifacts.dumps(model=runpy.run_path(str(model_path))["build_model"]())
        artifact = model_store.store_artifact(
            session=session, payload=payload, signature=artifacts.sign(payload=payload), metadata={}
        )
        registration, _ = model_store.register_model(
            session=session, task_name=task.TASK_NAME, model_id="weekly", owner="test", artifact_id=artifact.artifact_id
        )
        registration.created_at = start - timedelta(days=1)

    with sessions() as session:
        assert scored_week in weekly.leaderboard(session=session, task=task, now=monday)["pending_weeks"]
        assert (
            scored_week
            not in weekly.leaderboard(session=session, task=task, now=monday + timedelta(days=2, minutes=2))[
                "pending_weeks"
            ]
        )

    monkeypatch.setattr(archive, "CONFIG", replace(CONFIG, archive_root=tmp_path, s3_bucket_name=None))
    assert archive.archive_once(sessions=sessions, task=task) == 1
    assert archive.archive_once(sessions=sessions, task=task) == 3

    def unavailable(**kwargs):
        raise OSError("Temporary storage failure")

    def broken(**kwargs):
        raise ValueError("Invalid prediction")

    with monkeypatch.context() as patch:
        patch.setattr(archive, "read_archive", unavailable)
        with pytest.raises(OSError, match="Temporary storage failure"):
            weekly_replay.score_next_week(sessions=sessions, task=task, now=now)
    with sessions() as session:
        view = weekly.leaderboard(session=session, task=task, now=now)
        assert view["rows"][0]["missing"][scored_week] == "Awaiting scoring"
    with monkeypatch.context() as patch:
        patch.setattr(archive, "replay_archive", broken)
        assert weekly_replay.score_next_week(sessions=sessions, task=task, now=now)
    with sessions() as session:
        view = weekly.leaderboard(session=session, task=task, now=now)
        assert view["rows"][0]["missing"][scored_week] == "Scoring failed"
    assert not weekly_replay.score_next_week(sessions=sessions, task=task, now=now)
    assert weekly_replay.score_next_week(sessions=sessions, task=task, now=now, retry=(scored_week, "weekly"))
    assert not weekly_replay.score_next_week(sessions=sessions, task=task, now=now)

    with sessions.begin() as session:
        score = session.scalar(select(WeeklyModelScore).where(WeeklyModelScore.task_name == task.TASK_NAME))
        assert score is not None
        assert score.week_start == scored_week
        assert (score.predictions, score.targets, score.scored) == (3, 2, 2)
        assert score.metrics["ROCAUC"] == 0.5
        files = {
            entry.content_sha256: {"path": entry.path, "content_sha256": entry.content_sha256}
            for entry in archive_store.task_archives(session=session, task_name=task.TASK_NAME)
        }
        assert score.warmup_sha256 is not None
        dataset = tmp_path / "dataset.json"
        dataset.write_text(
            json.dumps(
                {"protocol": "weekly", "scored": files[score.archive_sha256], "warmup": files[score.warmup_sha256]}
            )
        )
        evaluator = Path(__file__).resolve().parents[1] / "tasks/enwiki_revert_risk/auto/prepare.py"
        local = json.loads(
            subprocess.check_output(
                [sys.executable, str(evaluator), "evaluate", "--dataset", str(dataset), "--model", str(model_path)],
                text=True,
            )
        )
        assert (local["scored_archive_id"], local["warmup_archive_id"]) == (score.archive_sha256, score.warmup_sha256)
        assert local["metrics"] == score.metrics
        assert (local["labels"], local["targets"]) == (score.scored, score.targets)
        assert model_store.delete_model(session=session, task_name=task.TASK_NAME, model_id="weekly")
        view = weekly.leaderboard(session=session, task=task, now=now)
        assert view["ranking_week"] == scored_week
        assert view["rows"][0]["scores"] == {
            scored_week: {"value": 0.5, "observations": 2, "targets": 2, "complete": True}
        }


def test_weekly_reference_scores_recorded_predictions_with_partial_coverage(
    *, sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    task = replace(load_task(path="tasks/enwiki_revert_risk/task.py"), TASK_NAME=f"weekly-reference-{uuid4()}")
    now = datetime.now(UTC)
    week = utc_week_start(timestamp=now - timedelta(weeks=2))
    start = datetime.combine(week, datetime.min.time(), tzinfo=UTC)
    labels = {"positive": 1, "negative": 0, "missing": 1, "unknown": None}
    with sessions.begin() as session:
        event_store.add_events(
            session=session,
            task_name=task.TASK_NAME,
            events=[
                Observation(event_id=event_id, timestamp=(start + timedelta(hours=1)).timestamp(), payload={})
                for event_id in labels
            ],
        )
        payload = artifacts.dumps(model=BrokenModel())
        artifact = model_store.store_artifact(
            session=session, payload=payload, signature=artifacts.sign(payload=payload), metadata={"replayable": False}
        )
        registration, _ = model_store.register_model(
            session=session, task_name=task.TASK_NAME, model_id="api", owner="test", artifact_id=artifact.artifact_id
        )
        registration.created_at = start - timedelta(days=1)
        session.flush()
        event_store.add_predictions(
            session=session,
            task_name=task.TASK_NAME,
            model_id="api",
            predictions={"positive": 0.51, "negative": 0.50, "unknown": 0.60},
        )
        event_store.add_prediction_skips(
            session=session, task_name=task.TASK_NAME, model_id="api", event_ids=["missing"]
        )
        event_store.add_labels(
            session=session,
            task_name=task.TASK_NAME,
            labels=[
                event_store.LabelInput(event_id=event_id, y=target, reason="test")
                for event_id, target in labels.items()
            ],
        )

    monkeypatch.setattr(archive, "CONFIG", replace(CONFIG, archive_root=tmp_path, s3_bucket_name=None))
    assert archive.archive_once(sessions=sessions, task=task) == 4
    assert weekly_replay.score_next_week(sessions=sessions, task=task, now=now)
    assert not weekly_replay.score_next_week(sessions=sessions, task=task, now=now)

    with sessions() as session:
        score = session.scalar(select(WeeklyModelScore).where(WeeklyModelScore.task_name == task.TASK_NAME))
        assert score is not None
        assert score.warmup_sha256 is None
        assert score.error is None
        assert (score.week_start, score.predictions, score.targets, score.scored) == (week, 3, 3, 2)
        assert score.metrics["ROCAUC"] == 1.0
        manifest = archive_store.archive_for_week(session=session, task_name=task.TASK_NAME, event_date=week)
        assert manifest is not None
        labeled = [row for row in pq.read_table(manifest.path).to_pylist() if row["label"] is not None]
        assert len(labeled) == score.targets
        assert sum(any(p["status"] == "predicted" for p in row["predictions"]) for row in labeled) == score.scored
        view = weekly.leaderboard(session=session, task=task, now=now)
        (row,) = view["rows"]
        assert row["active"] and row["recorded"]
        assert row["scores"][week] == {"value": 1.0, "observations": 2, "targets": 3, "complete": False}


@pytest.mark.parametrize(
    ("directory", "predictions", "targets", "expected"),
    [
        ("buoy_wave_height", (1.0, 3.0), (2.0, 6.0), 2.0),
        ("airport_visibility", (0.8, 0.2), (True, False), -log(0.8)),
        ("enwiki_revert_risk", (0.8, 0.2), (True, False), 1.0),
    ],
)
def test_live_scores_use_the_forecast_week_and_refresh_as_labels_arrive(
    *, sessions: sessionmaker[Session], directory: str, predictions: tuple, targets: tuple, expected: float
) -> None:
    task = replace(load_task(path=f"tasks/{directory}/task.py"), TASK_NAME=f"live-{uuid4()}")
    start = datetime(2026, 12, 28, tzinfo=UTC)
    now = start + timedelta(minutes=10)
    event_times = {
        "sunday": start - timedelta(minutes=1),
        "first": start,
        "second": start,
        "unavailable": start,
        "skipped": start,
    }
    with sessions.begin() as session:
        payload = artifacts.dumps(model=WorkingModel())
        artifact = model_store.store_artifact(
            session=session, payload=payload, signature=artifacts.sign(payload=payload), metadata={}
        )
        registration, _ = model_store.register_model(
            session=session, task_name=task.TASK_NAME, model_id="test", owner="test", artifact_id=artifact.artifact_id
        )
        registration.created_at = start - timedelta(days=1)
        event_store.add_events(
            session=session,
            task_name=task.TASK_NAME,
            events=[
                Observation(event_id=event_id, timestamp=timestamp.timestamp(), payload={})
                for event_id, timestamp in event_times.items()
            ],
        )
        event_store.add_predictions(
            session=session,
            task_name=task.TASK_NAME,
            model_id="test",
            predictions={
                "first": predictions[0],
                "second": predictions[1],
                "sunday": predictions[1],
                "unavailable": predictions[0],
            },
        )
        event_store.add_prediction_skips(
            session=session, task_name=task.TASK_NAME, model_id="test", event_ids=["skipped"]
        )
        event_store.add_labels(
            session=session,
            task_name=task.TASK_NAME,
            labels=[
                event_store.LabelInput(event_id="first", y=targets[0], reason="test", available_at=now),
                event_store.LabelInput(event_id="unavailable", y=None, reason="test", available_at=now),
                event_store.LabelInput(event_id="skipped", y=targets[0], reason="test", available_at=now),
            ],
        )

    scorer = LiveScores(task=task)
    scorer.refresh(sessions=sessions, now=now, stop=Event())
    (initial,) = scorer.snapshot["scores"]
    assert initial["observations"] == 1
    if directory == "enwiki_revert_risk":
        assert initial["value"] is None

    with sessions.begin() as session:
        event_store.add_labels(
            session=session,
            task_name=task.TASK_NAME,
            labels=[
                event_store.LabelInput(event_id="sunday", y=targets[1], reason="test", available_at=now),
                event_store.LabelInput(event_id="second", y=targets[1], reason="test", available_at=now),
            ],
        )

    scorer.refresh(sessions=sessions, now=now, stop=Event())
    scorer.refresh(sessions=sessions, now=now, stop=Event())
    with sessions() as session:
        view = weekly.leaderboard(session=session, task=task, now=now, live_scores=scorer.snapshot)
    (row,) = view["rows"]
    current = row["scores"][start.date()]
    assert current["value"] == pytest.approx(expected)
    assert current["observations"] == 2
    assert current["provisional"]
    assert row["scores"][(start - timedelta(weeks=1)).date()]["observations"] == 1

    restarted = LiveScores(task=task)
    restarted.refresh(sessions=sessions, now=now, stop=Event())
    assert restarted.snapshot == scorer.snapshot


def test_weekly_leaderboard_ranks_the_configured_metric(*, sessions: sessionmaker[Session]) -> None:
    task = replace(
        load_task(path="tasks/dummy/task.py"),
        TASK_NAME=f"weekly-log-loss-{uuid4()}",
        METRICS=(metrics.Accuracy(), metrics.LogLoss()),
        WEEKLY_LEADERBOARD_METRIC="LogLoss",
    )
    now = datetime.now(UTC)
    scored_week = utc_week_start(timestamp=now - timedelta(weeks=2))
    with sessions.begin() as session:
        for model_id, loss in (("a-higher-loss", 2.3), ("b-lower-loss", 0.1)):
            session.add(
                WeeklyModelScore(
                    task_name=task.TASK_NAME,
                    week_start=scored_week,
                    model_id=model_id,
                    model_created_at=now,
                    artifact_id="fixture",
                    archive_sha256="scored",
                    warmup_sha256="warmup",
                    metrics={"LogLoss": loss},
                    predictions=1,
                    targets=1,
                    scored=1,
                    unavailable_predictions=0,
                )
            )
        session.flush()
        view = weekly.leaderboard(session=session, task=task, now=now)
        assert view["metric_name"] == "LogLoss"
        assert not view["bigger_is_better"]
        assert [row["model_id"] for row in view["rows"]] == ["b-lower-loss", "a-higher-loss"]
        assert view["rows"][0]["scores"][scored_week]["value"] == 0.1


def test_learner_does_not_hold_writer_lock_during_prediction(
    *, sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    from everbench import learner

    task_name = f"prediction-lock-{uuid4()}"
    concurrent_task_name = f"concurrent-write-{uuid4()}"
    task = replace(load_task(path="tasks/dummy/task.py"), TASK_NAME=task_name, METRICS=(metrics.Accuracy(),))
    with sessions.begin() as session:
        payload = artifacts.dumps(model=WorkingModel())
        artifact = model_store.store_artifact(
            session=session, payload=payload, signature=artifacts.sign(payload=payload), metadata={}
        )
        model_store.register_model(
            session=session, task_name=task_name, model_id="model", owner="test", artifact_id=artifact.artifact_id
        )
        event_store.add_events(
            session=session,
            task_name=task_name,
            events=[Observation(event_id="event", timestamp=datetime.now(UTC).timestamp(), payload={})],
        )

    def predict_during_concurrent_write(**_kwargs) -> float:
        with sessions.begin() as concurrent_session:
            reporting.register_tasks(session=concurrent_session, task_names=[concurrent_task_name])
        return 0.5

    monkeypatch.setattr(learner, "prediction_for", predict_during_concurrent_write)
    learner.learner(sessions=sessions, task=task, once=True, heartbeat=False)

    with sessions() as session:
        assert session.get(TaskRegistration, concurrent_task_name) is not None
        state = session.get(ModelEventState, {"task_name": task_name, "event_id": "event", "model_id": "model"})
        assert state is not None and state.prediction_status == "predicted"


def test_deleted_model_ids_start_fresh_registrations(*, sessions: sessionmaker[Session]) -> None:
    task_name = f"retired-model-test-{uuid4()}"
    with sessions.begin() as session:
        payload = artifacts.dumps(model=WorkingModel())
        artifact = model_store.store_artifact(
            session=session, payload=payload, signature=artifacts.sign(payload=payload), metadata={}
        )
        model_store.register_model(
            session=session, task_name=task_name, model_id="original", owner="test", artifact_id=artifact.artifact_id
        )
        assert model_store.delete_model(session=session, task_name=task_name, model_id="original")

    with sessions() as session:
        assert reporting.task_leaderboard(session=session, task_name=task_name) == []
        registration, created = model_store.register_model(
            session=session, task_name=task_name, model_id="original", owner="test", artifact_id=artifact.artifact_id
        )
        assert created
        assert registration.model_id == "original"


def test_event_completion_requires_a_model_checkpoint(*, sessions: sessionmaker[Session]) -> None:
    task_name = f"checkpoint-test-{uuid4()}"
    event_id = "event"
    with sessions.begin() as session:
        payload = artifacts.dumps(model=WorkingModel())
        artifact = model_store.store_artifact(
            session=session, payload=payload, signature=artifacts.sign(payload=payload), metadata={}
        )
        registration, _ = model_store.register_model(
            session=session, task_name=task_name, model_id="model", owner="test", artifact_id=artifact.artifact_id
        )
        event_store.add_events(
            session=session,
            task_name=task_name,
            events=[Observation(event_id=event_id, timestamp=datetime.now(UTC).timestamp(), payload={"value": 1.0})],
        )
        event_store.add_labels(
            session=session,
            task_name=task_name,
            labels=[event_store.LabelInput(event_id=event_id, y=1, reason="test")],
            policy=None,
        )
        event_store.add_prediction_skips(session=session, task_name=task_name, model_id="model", event_ids=[event_id])
        event_store.add_trainings(session=session, task_name=task_name, model_id="model", event_ids=[event_id])

        assert event_store.completed_labelled_events(session=session, task_name=task_name, event_ids=[event_id]) == []

        label_record = session.get(BenchmarkLabel, {"task_name": task_name, "event_id": event_id})
        event = session.get(BenchmarkEvent, {"task_name": task_name, "event_id": event_id})
        ready = session.get(ReadyLabel, {"task_name": task_name, "event_id": event_id})
        assert label_record is not None and event is not None and ready is not None
        model_store.advance_model_checkpoint(
            session=session,
            task_name=task_name,
            registration=registration,
            previous_sequence=0,
            ready_sequence=ready.sequence,
        )
        assert event_store.completed_labelled_events(session=session, task_name=task_name, event_ids=[event_id]) == [
            event_id
        ]


def test_archive_purge_accepts_more_than_sqlite_parameter_limit(*, sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        archive_store.purge_archived_events(
            session=session,
            task_name=f"large-archive-purge-test-{uuid4()}",
            event_ids=[f"event-{index}" for index in range(65_536)],
        )


def test_stream_cursor_is_updated_atomically(*, sessions: sessionmaker[Session]) -> None:
    task_name = f"cursor-test-{uuid4()}"
    with sessions.begin() as session:
        event_store.save_stream_cursor(session=session, task_name=task_name, stream_name="events", event_id="first")
        event_store.save_stream_cursor(session=session, task_name=task_name, stream_name="events", event_id="second")

    with sessions() as session:
        assert event_store.stream_cursor(session=session, task_name=task_name, stream_name="events") == "second"


def test_duplicate_old_event_does_not_erase_an_existing_positive_label(*, sessions: sessionmaker[Session]) -> None:
    task_name = f"duplicate-label-test-{uuid4()}"
    timestamp = (datetime.now(UTC) - timedelta(days=2)).timestamp()
    with sessions.begin() as session:
        event_store.add_events(
            session=session,
            task_name=task_name,
            events=[Observation(event_id="event", timestamp=timestamp, payload={"value": 1.0})],
        )
        event_store.add_labels(
            session=session,
            task_name=task_name,
            labels=[event_store.LabelInput(event_id="event", y=1, reason="positive")],
            policy=None,
        )

    with sessions.begin() as session:
        inserted = event_store.add_events(
            session=session,
            task_name=task_name,
            events=[Observation(event_id="event", timestamp=timestamp, payload={"value": 999.0})],
            policy=LabelPolicy(delay_seconds=60),
        )
        assert inserted == []

    with sessions() as session:
        label = session.get(BenchmarkLabel, {"task_name": task_name, "event_id": "event"})
        assert label is not None
        assert label.y == 1


def test_positive_horizon_uses_source_availability_time(*, sessions: sessionmaker[Session]) -> None:
    task_name = f"source-time-label-test-{uuid4()}"
    event_time = datetime.now(UTC) - timedelta(days=4)
    with sessions.begin() as session:
        event_store.add_events(
            session=session,
            task_name=task_name,
            events=[
                Observation(event_id="timely", timestamp=event_time.timestamp(), payload={"value": 1.0}),
                Observation(event_id="late", timestamp=event_time.timestamp(), payload={"value": 2.0}),
            ],
        )
        inserted = event_store.add_labels(
            session=session,
            task_name=task_name,
            labels=[
                event_store.LabelInput(
                    event_id="timely", y=1, reason="positive", available_at=event_time + timedelta(hours=47)
                ),
                event_store.LabelInput(
                    event_id="late", y=1, reason="positive", available_at=event_time + timedelta(hours=49)
                ),
            ],
            policy=LabelPolicy(delay_seconds=48 * 60 * 60),
        )
        assert inserted == ["timely"]

    with sessions() as session:
        assert session.get(BenchmarkLabel, {"task_name": task_name, "event_id": "timely"}) is not None
        assert session.get(BenchmarkLabel, {"task_name": task_name, "event_id": "late"}) is None


def test_pending_positive_horizon_uses_source_availability_time(*, sessions: sessionmaker[Session]) -> None:
    task_name = f"pending-source-time-label-test-{uuid4()}"
    event_time = datetime.now(UTC) - timedelta(days=4)
    with sessions.begin() as session:
        event_store.add_labels(
            session=session,
            task_name=task_name,
            labels=[
                event_store.LabelInput(
                    event_id="timely", y=1, reason="positive", available_at=event_time + timedelta(hours=47)
                ),
                event_store.LabelInput(
                    event_id="late", y=1, reason="positive", available_at=event_time + timedelta(hours=49)
                ),
            ],
            policy=LabelPolicy(delay_seconds=48 * 60 * 60),
        )
        event_store.add_events(
            session=session,
            task_name=task_name,
            events=[
                Observation(event_id="timely", timestamp=event_time.timestamp(), payload={"value": 1.0}),
                Observation(event_id="late", timestamp=event_time.timestamp(), payload={"value": 2.0}),
            ],
            policy=LabelPolicy(delay_seconds=48 * 60 * 60),
        )

    with sessions() as session:
        assert session.get(BenchmarkLabel, {"task_name": task_name, "event_id": "timely"}) is not None
        assert session.get(BenchmarkLabel, {"task_name": task_name, "event_id": "late"}) is None


def test_orphan_label_retention_does_not_remove_matched_labels(*, sessions: sessionmaker[Session]) -> None:
    task_name = f"orphan-label-test-{uuid4()}"
    cutoff = datetime.now(UTC) + timedelta(seconds=1)
    with sessions.begin() as session:
        event_store.add_events(
            session=session,
            task_name=task_name,
            events=[Observation(event_id="matched", timestamp=datetime.now(UTC).timestamp(), payload={"value": 1.0})],
        )
        event_store.add_labels(
            session=session,
            task_name=task_name,
            labels=[
                event_store.LabelInput(event_id="matched", y=1, reason="test"),
                event_store.LabelInput(event_id="orphan", y=1, reason="test"),
            ],
            policy=None,
        )
        assert event_store.purge_orphan_labels(session=session, task_name=task_name, cutoff=cutoff) == 1

    with sessions() as session:
        assert session.get(BenchmarkLabel, {"task_name": task_name, "event_id": "matched"}) is not None
        assert session.get(BenchmarkLabel, {"task_name": task_name, "event_id": "orphan"}) is None


def test_deleting_registration_cascades_all_model_event_state(*, sessions: sessionmaker[Session]) -> None:
    task_name = f"delete-cascade-test-{uuid4()}"
    with sessions.begin() as session:
        payload = artifacts.dumps(model=WorkingModel())
        artifact = model_store.store_artifact(
            session=session, payload=payload, signature=artifacts.sign(payload=payload), metadata={}
        )
        model_store.register_model(
            session=session, task_name=task_name, model_id="model", owner="test", artifact_id=artifact.artifact_id
        )
        session.flush()
        event_store.add_events(
            session=session,
            task_name=task_name,
            events=[Observation(event_id="event", timestamp=datetime.now(UTC).timestamp(), payload={"value": 1.0})],
        )
        event_store.add_predictions(session=session, task_name=task_name, model_id="model", predictions={"event": 0.5})

    with sessions.begin() as session:
        assert model_store.delete_model(session=session, task_name=task_name, model_id="model")

    with sessions() as session:
        assert (
            session.get(
                ModelEventState,
                {"task_name": task_name, "event_id": "event", "model_id": "model"},
            )
            is None
        )


def test_forecast_snapshot_resolves_four_polls_ahead_and_missing_target_is_archived(
    *, sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from everbench.tasks import load_task

    task_name = f"forecast-test-{uuid4()}"
    task = replace(
        load_task(path="tasks/dummy/task.py"),
        TASK_NAME=task_name,
        label_policy=LabelPolicy(delay_seconds=3300, tolerance_seconds=600),
    )
    origin = datetime.now(UTC) - timedelta(days=15)
    policy = task.label_policy
    assert policy is not None
    with sessions.begin() as session:
        event_store.add_events(
            session=session,
            task_name=task_name,
            events=[
                Observation(
                    event_id="origin", timestamp=origin.timestamp(), payload={}, entity_key="station", value=12
                ),
                Observation(event_id="missing", timestamp=origin.timestamp(), payload={}, entity_key="absent", value=5),
            ],
            policy=policy,
        )
        event_store.add_events(
            session=session,
            task_name=task_name,
            events=[
                Observation(
                    event_id="early",
                    timestamp=(origin + timedelta(minutes=45)).timestamp(),
                    payload={},
                    entity_key="station",
                    value=99,
                ),
                Observation(
                    event_id="target",
                    timestamp=(origin + timedelta(minutes=60)).timestamp(),
                    payload={},
                    entity_key="station",
                    value=0,
                ),
            ],
            policy=policy,
        )
        resolved = session.get(BenchmarkLabel, {"task_name": task_name, "event_id": "origin"})
        assert resolved is not None and resolved.y == 0
        event_store.resolve_due(session=session, task_name=task_name, policy=policy)
        # Missing targets remain durable resolutions, never synthetic zeroes.
        missing = session.get(BenchmarkLabel, {"task_name": task_name, "event_id": "missing"})
        assert missing is not None and missing.y is None and missing.reason == "target-unavailable"
        for row in session.scalars(select(BenchmarkEvent).where(BenchmarkEvent.task_name == task_name)):
            row.inserted_at = origin
    with sessions() as session:
        assert reporting.task_stats(session=session, task_name=task_name) == {"events": 4, "labels": 1}
    monkeypatch.setattr(
        archive, "CONFIG", replace(CONFIG, archive_root=tmp_path, s3_bucket_name=None, archive_after_days=0)
    )
    assert archive.archive_once(sessions=sessions, task=task) == 4
    with sessions() as session:
        assert reporting.task_stats(session=session, task_name=task_name) == {"events": 4, "labels": 1}
        manifest = session.scalar(select(ArchiveManifest).where(ArchiveManifest.task_name == task_name))
        assert manifest is not None and manifest.label_count == 1
        from everbench.replay import read_examples

        rows = list(read_examples(path=Path(manifest.path)))
        assert sum(row.target is None for row in rows) == 3


@pytest.mark.parametrize("seconds,matched", [(3299, False), (3300, True), (3600, True), (3900, True), (3901, False)])
def test_forecast_target_window(*, sessions: sessionmaker[Session], seconds: int, matched: bool) -> None:
    task_name = f"forecast-window-{uuid4()}"
    policy = LabelPolicy(delay_seconds=3300, tolerance_seconds=600)
    origin = datetime.now(UTC).timestamp()
    with sessions.begin() as session:
        event_store.add_events(
            session=session,
            task_name=task_name,
            policy=policy,
            events=[Observation(event_id="origin", timestamp=origin, payload={}, entity_key="station", value=12)],
        )
        event_store.add_events(
            session=session,
            task_name=task_name,
            policy=policy,
            events=[
                Observation(event_id="later", timestamp=origin + seconds, payload={}, entity_key="station", value=3)
            ],
        )
        label = session.get(BenchmarkLabel, {"task_name": task_name, "event_id": "origin"})
        assert (label is not None) == matched
        if label is not None:
            assert label.y == 3
            event_store.add_events(
                session=session,
                task_name=task_name,
                policy=policy,
                events=[
                    Observation(event_id="last", timestamp=origin + 3900, payload={}, entity_key="station", value=99)
                ],
            )
            session.refresh(label)
            assert label.y == 3


def test_restart_preserves_learning_before_pause_and_skips_disabled_targets(
    *, sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    from everbench import learner

    task_name = f"pause-recovery-{uuid4()}"
    task = replace(load_task(path="tasks/dummy/task.py"), TASK_NAME=task_name)
    cache = {}
    monkeypatch.setattr(learner, "CONFIG", replace(CONFIG, model_checkpoint_seconds=3600))
    with sessions.begin() as session:
        payload = artifacts.dumps(model=CountingModel())
        artifact = model_store.store_artifact(
            session=session, payload=payload, signature=artifacts.sign(payload=payload), metadata={}
        )
        model_store.register_model(
            session=session, task_name=task_name, model_id="model", owner="test", artifact_id=artifact.artifact_id
        )
        model_store.save_pickle_snapshot(
            session=session, task_name=task_name, model_id="model", payload=payload, checkpoint_ready_sequence=0
        )
        event_store.add_events(
            session=session,
            task_name=task_name,
            events=[
                Observation(event_id=identifier, timestamp=datetime.now(UTC).timestamp(), payload={})
                for identifier in ("learned", "unavailable", "disabled")
            ],
        )
        learner.learn_once(session=session, task=task, cache=cache)
    with sessions.begin() as session:
        event_store.add_labels(
            session=session,
            task_name=task_name,
            labels=[
                event_store.LabelInput(event_id="learned", y=1, reason="test"),
                event_store.LabelInput(event_id="unavailable", y=None, reason="target-unavailable"),
            ],
        )
        learner.learn_once(session=session, task=task, cache=cache)
        assert cache["model"].model.model.learned == ["learned"]
        assert cache["model"].tracker.observations == 1
        registration = model_store.model_registration(session=session, task_name=task_name, model_id="model")
        assert registration is not None
        registration.disabled_until = datetime.now(UTC) + timedelta(hours=1)
    with sessions.begin() as session:
        event_store.add_labels(
            session=session,
            task_name=task_name,
            labels=[event_store.LabelInput(event_id="disabled", y=99, reason="test")],
        )
        learner.learn_once(session=session, task=task, cache=cache)
        snapshot = model_store.latest_snapshot(session=session, task_name=task_name, model_id="model")
        assert snapshot is not None and snapshot.checkpoint_ready_sequence == 0
        registration = model_store.model_registration(session=session, task_name=task_name, model_id="model")
        assert registration is not None
        registration.disabled_until = None
    # Restart with no new data. Recovery must still checkpoint its restored learning.
    monkeypatch.setattr(learner, "CONFIG", replace(CONFIG, model_checkpoint_seconds=0.000001))
    with sessions.begin() as session:
        learner.learn_once(session=session, task=task, cache={})
        snapshot = model_store.latest_snapshot(session=session, task_name=task_name, model_id="model")
        assert snapshot is not None and snapshot.checkpoint_ready_sequence > 0
        artifact = model_store.artifact(session=session, artifact_id=snapshot.artifact_id)
        assert artifact is not None
        restored = artifacts.loads(payload=artifact.payload, signature=artifact.signature)
        assert restored.learned == ["learned"]
        assert (
            len(
                event_store.completed_labelled_events(
                    session=session, task_name=task_name, event_ids=["learned", "unavailable", "disabled"]
                )
            )
            == 3
        )


@pytest.mark.parametrize("seconds,expected", [(1799, None), (1800, 0), (1920, 0), (1921, None)])
def test_forecast_matching_respects_station_and_horizon_after_restart(
    *, sessions: sessionmaker[Session], seconds: int, expected: int | None
) -> None:
    task_name = f"forecast-window-{uuid4()}"
    origin = datetime.now(UTC) - timedelta(hours=1)
    policy = LabelPolicy(delay_seconds=1800, tolerance_seconds=120)
    with sessions.begin() as session:
        event_store.add_events(
            session=session,
            task_name=task_name,
            policy=policy,
            events=[Observation(event_id="origin", timestamp=origin.timestamp(), payload={}, entity_key="A", value=5)],
        )
    with sessions.begin() as session:
        event_store.add_events(
            session=session,
            task_name=task_name,
            policy=policy,
            events=[
                Observation(
                    event_id="other-station", timestamp=origin.timestamp() + 1800, payload={}, entity_key="B", value=99
                )
            ],
        )
        assert session.get(BenchmarkLabel, {"task_name": task_name, "event_id": "origin"}) is None
        event_store.add_events(
            session=session,
            task_name=task_name,
            policy=policy,
            events=[
                Observation(
                    event_id="target", timestamp=origin.timestamp() + seconds, payload={}, entity_key="A", value=0
                )
            ],
        )
        label = session.get(BenchmarkLabel, {"task_name": task_name, "event_id": "origin"})
        assert (label.y if label is not None else None) == expected
        event_store.resolve_due(session=session, task_name=task_name, policy=policy)
        label = session.get(BenchmarkLabel, {"task_name": task_name, "event_id": "origin"})
        assert label is not None and label.y == expected
        # Retries and later source updates cannot overwrite a finalized resolution.
        event_store.add_labels(
            session=session,
            task_name=task_name,
            labels=[event_store.LabelInput(event_id="origin", y=50, reason="retry")],
        )
        session.refresh(label)
        assert label.y == expected


def test_synthetic_labels_use_source_time_despite_poll_jitter(
    *, sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    from everbench.records import LabelInput
    from everbench.sources import PollingSource

    task = replace(load_task(path="tasks/dummy/task.py"), TASK_NAME=f"synthetic-deadline-{uuid4()}")
    source = task.sources[0]
    assert isinstance(source, PollingSource)
    monkeypatch.setattr(time, "time", lambda: 1_000.1)
    first = next(iter(source.poll(client=None)))
    assert isinstance(first, Observation)
    with sessions.begin() as session:
        event_store.add_events(session=session, task_name=task.TASK_NAME, events=[first], policy=task.label_policy)
    monkeypatch.setattr(time, "time", lambda: 1_003.3)
    labels = [record for record in source.poll(client=None) if isinstance(record, LabelInput)]
    with sessions.begin() as session:
        assert event_store.add_labels(
            session=session, task_name=task.TASK_NAME, labels=labels, policy=task.label_policy
        ) == [first.event_id]
