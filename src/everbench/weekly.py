"""Weekly ROCAUC for live predictions."""

from __future__ import annotations

import pickle
from collections import defaultdict
from datetime import UTC, date, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from everbench.models import metric_inputs_for
from everbench.records import ReadyObservation
from everbench.schema import ModelRegistration, WeeklyModelScore
from everbench.tasks import TaskDefinition


def _week_start(*, timestamp: datetime) -> date:
    day = timestamp.astimezone(UTC).date()
    return day - timedelta(days=day.weekday())


def record_scores(
    *,
    session: Session,
    task: TaskDefinition,
    registration: ModelRegistration,
    observations: list[ReadyObservation],
) -> None:
    """Persist the same scored predictions as the live learner, grouped by UTC week."""
    if not observations:
        return
    prototype = next((metric for metric in task.METRICS if type(metric).__name__ == "ROCAUC"), None)
    if prototype is None:
        return
    by_week = defaultdict(list)
    for observation in observations:
        by_week[_week_start(timestamp=observation.event_available_at)].append(observation)

    for week_start, batch in by_week.items():
        key = {
            "task_name": registration.task_name,
            "week_start": week_start,
            "model_id": registration.model_id,
            "model_created_at": registration.created_at,
        }
        score = session.get(WeeklyModelScore, key)
        if score is None:
            score = WeeklyModelScore(**key, observations=0, positives=0)
            session.add(score)
            metric = prototype.clone()
        else:
            metric = pickle.loads(score.state)
        for observation in batch:
            target, prediction = metric_inputs_for(
                task=task, metric=metric, y_true=observation.target, prediction=observation.prediction
            )
            metric.update(target, prediction)
            score.positives += bool(target)
        score.observations += len(batch)
        score.rocauc = float(metric.get()) if 0 < score.positives < score.observations else None
        score.state = pickle.dumps(metric, protocol=pickle.HIGHEST_PROTOCOL)


def leaderboard(*, session: Session, task_name: str, now: datetime) -> dict:
    """Read eight weeks of scores without scanning events, labels, or artifacts."""
    current = _week_start(timestamp=now)
    weeks = [current - timedelta(weeks=offset) for offset in range(8)]
    models = {
        (model_id, created_at): {}
        for model_id, created_at in session.execute(
            select(ModelRegistration.model_id, ModelRegistration.created_at).where(
                ModelRegistration.task_name == task_name, ModelRegistration.active
            )
        )
    }
    for model_id, created_at, week, rocauc, observations in session.execute(
        select(
            WeeklyModelScore.model_id,
            WeeklyModelScore.model_created_at,
            WeeklyModelScore.week_start,
            WeeklyModelScore.rocauc,
            WeeklyModelScore.observations,
        ).where(WeeklyModelScore.task_name == task_name, WeeklyModelScore.week_start.in_(weeks))
    ):
        models.setdefault((model_id, created_at), {})[week] = {"rocauc": rocauc, "observations": observations}

    ranking_week = next(
        (week for week in weeks[1:] if any(row.get(week, {}).get("rocauc") is not None for row in models.values())),
        current,
    )
    rows = []
    for (model_id, created_at), scores in models.items():
        ranking_score = scores.get(ranking_week, {}).get("rocauc")
        rows.append(
            {
                "model_id": model_id,
                "created_at": created_at,
                "scores": scores,
                "rank": -ranking_score if ranking_score is not None else float("inf"),
            }
        )
    rows.sort(key=lambda row: (row["rank"], row["model_id"], row["created_at"]))
    return {"weeks": weeks, "ranking_week": ranking_week, "rows": rows}
