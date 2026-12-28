"""Display completed replay scores and weeks that still receive labels."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, date, datetime, time, timedelta
from typing import TypedDict

from sqlalchemy import select
from sqlalchemy.orm import Session

from everbench.model_store import weekly_registrations
from everbench.records import utc_week_start
from everbench.schema import BenchmarkEvent, LabelSchedule, WeeklyModelScore
from everbench.tasks import TaskDefinition


class _ScoreCell(TypedDict):
    value: float | None
    observations: int
    targets: int
    complete: bool


class _ModelRow(TypedDict):
    active: bool
    recorded: bool
    scores: dict[date, _ScoreCell]


def leaderboard(*, session: Session, task: TaskDefinition, now: datetime) -> dict:
    """Read eight weeks of scores without scanning events, labels, or artifacts."""
    metric = task.weekly_metric
    metric_name = task.WEEKLY_LEADERBOARD_METRIC
    current = utc_week_start(timestamp=now)
    weeks = [current - timedelta(weeks=offset) for offset in range(8)]
    label_delay = timedelta(seconds=task.label_policy.close_after_seconds if task.label_policy else 0)
    pending_weeks = {
        week for week in weeks if now < datetime.combine(week + timedelta(weeks=1), time.min, tzinfo=UTC) + label_delay
    }
    pending_weeks.update(
        week
        for week in session.scalars(
            select(BenchmarkEvent.archive_week)
            .join(
                LabelSchedule,
                (LabelSchedule.task_name == BenchmarkEvent.task_name)
                & (LabelSchedule.event_id == BenchmarkEvent.event_id),
            )
            .where(BenchmarkEvent.task_name == task.TASK_NAME, BenchmarkEvent.archive_week.in_(weeks))
            .distinct()
        )
        if week is not None
    )
    models: dict[tuple[str, datetime], _ModelRow] = {
        (registration.model_id, registration.created_at): {"active": True, "recorded": not replayable, "scores": {}}
        for registration, replayable in weekly_registrations(session=session, task_name=task.TASK_NAME)
    }
    for score in session.scalars(
        select(WeeklyModelScore).where(
            WeeklyModelScore.task_name == task.TASK_NAME,
            WeeklyModelScore.week_start.in_(weeks),
        )
    ):
        recorded = score.warmup_sha256 is None
        model = models.setdefault(
            (score.model_id, score.model_created_at), {"active": False, "recorded": recorded, "scores": {}}
        )
        complete = score.scored == score.targets
        valid = score.error is None and score.scored > 0 and (recorded or complete)
        model["scores"][score.week_start] = {
            "value": score.metrics.get(metric_name) if valid else None,
            "observations": score.scored,
            "targets": score.targets,
            "complete": complete,
        }

    ranking_week = next(
        (
            week
            for week in weeks
            if week not in pending_weeks
            and any(
                (cell := row["scores"].get(week)) and cell["complete"] and cell["value"] is not None
                for row in models.values()
            )
        ),
        current,
    )
    direction = -1 if metric.bigger_is_better else 1
    rows = []
    for (model_id, created_at), model in models.items():
        ranking_cell = model["scores"].get(ranking_week)
        ranking_score = ranking_cell["value"] if ranking_cell and ranking_cell["complete"] else None
        rows.append(
            {
                "model_id": model_id,
                "created_at": created_at,
                **model,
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
        "pending_weeks": pending_weeks,
        "ranking_week": ranking_week,
        "rows": rows,
    }
