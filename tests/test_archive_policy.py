from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

from everbench.archive import archive_cutoff, archive_week_closed
from everbench.tasks import load_task


def test_archive_waits_for_the_complete_week() -> None:
    week_start = date(2026, 8, 31)

    assert not archive_week_closed(
        week_start=week_start,
        cutoff=datetime(2026, 9, 6, 23, 59, 59, tzinfo=UTC),
    )
    assert archive_week_closed(
        week_start=week_start,
        cutoff=datetime(2026, 9, 7, tzinfo=UTC),
    )


def test_september_seventh_week_waits_for_the_label_horizon() -> None:
    week_start = date(2026, 9, 7)
    task = load_task(path=Path("tasks/enwiki_revert_risk/task.py"))

    assert not archive_week_closed(
        week_start=week_start,
        cutoff=archive_cutoff(task=task, now=datetime(2026, 9, 16, 0, 0, 59, tzinfo=UTC)),
    )
    assert archive_week_closed(
        week_start=week_start,
        cutoff=archive_cutoff(task=task, now=datetime(2026, 9, 16, 0, 1, tzinfo=UTC)),
    )


def test_archive_has_no_additional_hold_when_there_is_no_label_policy() -> None:
    task = replace(load_task(path=Path("tasks/dummy/task.py")), label_policy=None)

    now = datetime(2026, 9, 15, tzinfo=UTC)
    assert archive_cutoff(task=task, now=now) == now
