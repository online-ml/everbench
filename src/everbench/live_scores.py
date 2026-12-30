"""Incrementally score recorded predictions for the weeks still receiving labels."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from math import isfinite
from threading import Event
from typing import Any, TypedDict

from river.metrics import ROCAUC
from sqlalchemy import bindparam, text
from sqlalchemy.orm import Session, sessionmaker

from everbench.config import CONFIG
from everbench.metrics import ExactROCAUC
from everbench.models import metric_inputs_for
from everbench.records import utc_week_start
from everbench.schema import JSON_TYPE, UTCDateTime
from everbench.tasks import TaskDefinition


class LiveScore(TypedDict):
    week: str
    model_id: str
    created_at: str
    observations: int
    value: float | None


class LiveLeaderboard(TypedDict):
    metric_name: str
    scores: list[LiveScore]


@dataclass(kw_only=True)
class _Tracker:
    metric: Any
    observations: int = 0
    value: float | None = None
    scored_observations: int = 0

    def score(self) -> float | None:
        if self.scored_observations != self.observations:
            value = float(self.metric.get())
            self.value = value if isfinite(value) else None
            self.scored_observations = self.observations
        return self.value


class LiveScores:
    def __init__(self, *, task: TaskDefinition) -> None:
        self.task = task
        self.cursor: int | None = None
        self.trackers: dict[tuple[date, str, datetime], _Tracker] = {}
        self.snapshot: LiveLeaderboard = {"metric_name": task.WEEKLY_LEADERBOARD_METRIC, "scores": []}

    def _initial_cursor(self, *, session: Session, oldest: date) -> int:
        return int(
            session.scalar(
                text(
                    """SELECT COALESCE(
                           (SELECT MIN(ready.sequence)
                              FROM benchmark_events AS event
                              JOIN benchmark_ready_labels AS ready USING (task_name, event_id)
                             WHERE event.task_name = :task_name AND event.event_time >= :start AND ready.has_target),
                           (SELECT MAX(sequence) + 1 FROM benchmark_ready_labels WHERE task_name = :task_name),
                           1
                       ) - 1"""
                ).bindparams(bindparam("start", type_=UTCDateTime())),
                {"task_name": self.task.TASK_NAME, "start": datetime.combine(oldest, time.min, tzinfo=UTC)},
            )
        )

    def refresh(self, *, sessions: sessionmaker[Session], now: datetime, stop: Event) -> None:
        current = utc_week_start(timestamp=now)
        oldest = current - timedelta(weeks=1)
        if self.cursor is None:
            with sessions() as session:
                self.cursor = self._initial_cursor(session=session, oldest=oldest)
        self.trackers = {key: tracker for key, tracker in self.trackers.items() if key[0] >= oldest}
        while not stop.is_set():
            # Predictions become immutable once a label exists. The ready-label
            # sequence lets us resume without rescanning the week on each update.
            with sessions() as session:
                rows = session.execute(
                    text(
                        """WITH batch AS (
                               SELECT event_id, sequence
                                 FROM benchmark_ready_labels
                                WHERE task_name = :task_name AND sequence > :cursor AND has_target
                                ORDER BY sequence LIMIT 1000
                           )
                           SELECT batch.sequence, event.event_time, label.y, model.model_id, model.created_at,
                                  state.prediction
                             FROM batch
                             JOIN benchmark_events AS event ON event.task_name = :task_name
                                  AND event.event_id = batch.event_id
                             JOIN benchmark_labels AS label ON label.task_name = event.task_name
                                  AND label.event_id = event.event_id
                             LEFT JOIN benchmark_model_events AS state ON state.task_name = event.task_name
                                  AND state.event_id = event.event_id AND state.prediction_status = 'predicted'
                             LEFT JOIN benchmark_models AS model ON model.task_name = state.task_name
                                  AND model.model_id = state.model_id AND model.active
                            ORDER BY batch.sequence"""
                    ).columns(event_time=UTCDateTime(), created_at=UTCDateTime(), prediction=JSON_TYPE, y=JSON_TYPE),
                    {"task_name": self.task.TASK_NAME, "cursor": self.cursor},
                ).all()
            if not rows:
                break
            for sequence, event_time, target, model_id, created_at, prediction in rows:
                week = utc_week_start(timestamp=event_time)
                if model_id is not None and target is not None and week >= oldest:
                    self._update(key=(week, model_id, created_at), target=target, prediction=prediction)
                self.cursor = sequence

        # The heartbeat reads this snapshot from another thread.
        scores: list[LiveScore] = []
        for (week, model_id, created_at), tracker in self.trackers.items():
            scores.append(
                {
                    "week": week.isoformat(),
                    "model_id": model_id,
                    "created_at": created_at.isoformat(),
                    "observations": tracker.observations,
                    "value": tracker.score(),
                }
            )
        self.snapshot = {"metric_name": self.task.WEEKLY_LEADERBOARD_METRIC, "scores": scores}

    def _update(self, *, key: tuple[date, str, datetime], target: Any, prediction: Any) -> None:
        tracker = self.trackers.get(key)
        if tracker is None:
            prototype = self.task.weekly_metric
            metric = ExactROCAUC(pos_val=prototype.pos_val) if isinstance(prototype, ROCAUC) else prototype.clone()
            tracker = self.trackers[key] = _Tracker(metric=metric)
        try:
            y_true, y_pred = metric_inputs_for(
                task=self.task, metric=tracker.metric, y_true=target, prediction=prediction
            )
            tracker.metric.update(y_true, y_pred)
        except (ValueError, TypeError):
            logging.warning("could not score a live prediction for %s / %s", self.task.TASK_NAME, key[1], exc_info=True)
        else:
            tracker.observations += 1

    def run(self, *, sessions: sessionmaker[Session], stop: Event) -> None:
        while not stop.is_set():
            try:
                self.refresh(sessions=sessions, now=datetime.now(UTC), stop=stop)
            except Exception:
                logging.exception("live scoring failed for %s", self.task.TASK_NAME)
            stop.wait(CONFIG.heartbeat_seconds)
