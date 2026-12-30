"""Display completed replay scores and weeks that still receive labels."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, date, datetime, time, timedelta
from typing import NotRequired, TypedDict

from sqlalchemy import select
from sqlalchemy.orm import Session

from everbench.live_scores import LiveLeaderboard
from everbench.model_store import weekly_registrations
from everbench.records import utc_week_start
from everbench.schema import ArchiveManifest, BenchmarkEvent, LabelSchedule, WeeklyModelScore
from everbench.tasks import TaskDefinition


class _ScoreCell(TypedDict):
    value: float | None
    observations: int
    targets: int
    complete: bool
    provisional: NotRequired[bool]


class _ModelRow(TypedDict):
    active: bool
    recorded: bool
    scores: dict[date, _ScoreCell]
    missing: dict[date, str]


def _waiting_status(
    *, week: date, archive_formats: dict[date, int], pending: set[date], registered: datetime, recorded: bool
) -> str:
    if registered >= datetime.combine(week + timedelta(weeks=1), time.min, tzinfo=UTC):
        return "Model registered after this week"
    if week in pending:
        return "Labels pending"
    version = archive_formats.get(week)
    if version is None:
        return "Awaiting archive"
    if version < 2:
        return "Legacy archive"
    if not recorded:
        previous = archive_formats.get(week - timedelta(weeks=1))
        if previous is None:
            return "Awaiting warm-up archive"
        if previous < 2:
            return "Legacy warm-up archive"
    return "Awaiting scoring"


def leaderboard(
    *, session: Session, task: TaskDefinition, now: datetime, live_scores: LiveLeaderboard | None = None
) -> dict:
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
    archive_formats = {
        week: version
        for week, version in session.execute(
            select(ArchiveManifest.event_date, ArchiveManifest.format_version).where(
                ArchiveManifest.task_name == task.TASK_NAME,
                ArchiveManifest.event_date.between(weeks[-1] - timedelta(weeks=1), current),
            )
        ).tuples()
    }
    models: dict[tuple[str, datetime], _ModelRow] = {
        (registration.model_id, registration.created_at): {
            "active": True,
            "recorded": not replayable,
            "scores": {},
            "missing": {},
        }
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
            (score.model_id, score.model_created_at),
            {"active": False, "recorded": recorded, "scores": {}, "missing": {}},
        )
        complete = score.scored == score.targets
        valid = score.error is None and score.scored > 0 and (recorded or complete)
        value = score.metrics.get(metric_name) if valid else None
        if score.error is not None:
            model["missing"][score.week_start] = "Scoring failed"
        elif value is None:
            model["missing"][score.week_start] = "Metric unavailable" if score.scored else "No scored edits"
        model["scores"][score.week_start] = {
            "value": value,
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
    live_weeks: set[date] = set()
    if live_scores and live_scores["metric_name"] == metric_name:
        open_weeks = {week.isoformat(): week for week in pending_weeks}
        live_models = {
            (model_id, created.isoformat()): row for (model_id, created), row in models.items() if row["active"]
        }
        for live in live_scores["scores"]:
            week = open_weeks.get(live["week"])
            row = live_models.get((live["model_id"], live["created_at"]))
            if week is None or row is None or week in row["scores"] or not live["observations"]:
                continue
            row["scores"][week] = {
                "value": live["value"],
                "observations": live["observations"],
                "targets": live["observations"],
                "complete": False,
                "provisional": True,
            }
            if live["value"] is None:
                row["missing"][week] = f"Metric unavailable ({live['observations']:,} scored observations)"
            else:
                live_weeks.add(week)

    direction = -1 if metric.bigger_is_better else 1
    rows = []
    for (model_id, created_at), model in models.items():
        for week in weeks:
            if week not in model["scores"]:
                model["missing"][week] = _waiting_status(
                    week=week,
                    archive_formats=archive_formats,
                    pending=pending_weeks,
                    registered=created_at,
                    recorded=model["recorded"],
                )
        ranking_cell = model["scores"].get(ranking_week)
        ranking_score = (
            ranking_cell["value"]
            if ranking_cell and (ranking_cell["complete"] or ranking_cell.get("provisional"))
            else None
        )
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
        "live_weeks": live_weeks,
        "rows": rows,
    }
