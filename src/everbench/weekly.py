"""Weekly scores for tasks with a configured leaderboard metric."""

from __future__ import annotations

import pickle
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from math import isfinite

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
    scored_at: datetime,
) -> None:
    """Persist scores in the UTC week when the learner evaluates the batch."""
    if not observations or (prototype := task.weekly_metric) is None:
        return
    metric_name = type(prototype).__name__
    key = {
        "task_name": registration.task_name,
        "metric_name": metric_name,
        "week_start": _week_start(timestamp=scored_at),
        "model_id": registration.model_id,
        "model_created_at": registration.created_at,
    }
    score = session.get(WeeklyModelScore, key)
    if score is None:
        score = WeeklyModelScore(**key, observations=0)
        session.add(score)
        metric, positives = prototype.clone(), 0
    else:
        metric, positives = pickle.loads(score.state)
    for observation in observations:
        target, prediction = metric_inputs_for(
            task=task, metric=metric, y_true=observation.target, prediction=observation.prediction
        )
        metric.update(target, prediction)
        if metric_name == "ROCAUC":
            positives += target == metric.pos_val
    score.observations += len(observations)
    value = float(metric.get())
    has_coverage = metric_name != "ROCAUC" or 0 < positives < score.observations
    score.value = value if has_coverage and isfinite(value) else None
    score.state = pickle.dumps((metric, positives), protocol=pickle.HIGHEST_PROTOCOL)


def leaderboard(*, session: Session, task: TaskDefinition, now: datetime) -> dict:
    """Read eight weeks of scores without scanning events, labels, or artifacts."""
    metric = task.weekly_metric
    if metric is None:
        raise ValueError(f"{task.TASK_NAME} does not configure a weekly leaderboard metric")
    metric_name = type(metric).__name__
    current = _week_start(timestamp=now)
    weeks = [current - timedelta(weeks=offset) for offset in range(8)]
    models = {
        (model_id, created_at): {}
        for model_id, created_at in session.execute(
            select(ModelRegistration.model_id, ModelRegistration.created_at).where(
                ModelRegistration.task_name == task.TASK_NAME, ModelRegistration.active
            )
        )
    }
    for model_id, created_at, week, value, observations in session.execute(
        select(
            WeeklyModelScore.model_id,
            WeeklyModelScore.model_created_at,
            WeeklyModelScore.week_start,
            WeeklyModelScore.value,
            WeeklyModelScore.observations,
        ).where(
            WeeklyModelScore.task_name == task.TASK_NAME,
            WeeklyModelScore.metric_name == metric_name,
            WeeklyModelScore.week_start.in_(weeks),
        )
    ):
        models.setdefault((model_id, created_at), {})[week] = {"value": value, "observations": observations}

    ranking_week = next(
        (week for week in weeks[1:] if any(row.get(week, {}).get("value") is not None for row in models.values())),
        current,
    )
    direction = -1 if metric.bigger_is_better else 1
    rows = []
    for (model_id, created_at), scores in models.items():
        ranking_score = scores.get(ranking_week, {}).get("value")
        rows.append(
            {
                "model_id": model_id,
                "created_at": created_at,
                "scores": scores,
                "rank": direction * ranking_score if ranking_score is not None else float("inf"),
            }
        )
    rows.sort(key=lambda row: (row["rank"], row["model_id"], row["created_at"]))
    year_spans = list(Counter(week.isocalendar().year for week in weeks).items())
    return {
        "metric_name": metric_name,
        "bigger_is_better": bool(metric.bigger_is_better),
        "weeks": weeks,
        "year_spans": year_spans,
        "current_week": current,
        "ranking_week": ranking_week,
        "rows": rows,
    }
