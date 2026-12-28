"""Rename the English Wikipedia Revert Risk task without replacing its data.

Revision ID: 0025_rename_enwiki_task
Revises: 0024_weekly_rocauc
"""

import sqlalchemy as sa

from alembic import op

revision = "0025_rename_enwiki_task"
down_revision = "0024_weekly_rocauc"
branch_labels = None
depends_on = None

TABLES = (
    "benchmark_tasks",
    "benchmark_events",
    "benchmark_labels",
    "benchmark_ready_labels",
    "benchmark_label_schedule",
    "benchmark_models",
    "benchmark_model_events",
    "benchmark_metric_state",
    "benchmark_weekly_scores",
    "model_snapshots",
    "archive_manifest",
    "stream_cursors",
)
LOCK_PREFIXES = ("ingest", "learner", "model-registration")


def _rename_task(*, old: str, new: str) -> None:
    connection = op.get_bind()
    connection.exec_driver_sql("PRAGMA defer_foreign_keys = ON")
    for table in TABLES:
        connection.execute(
            sa.text(f"UPDATE {table} SET task_name = :new WHERE task_name = :old"),
            {"old": old, "new": new},
        )
    for prefix in LOCK_PREFIXES:
        connection.execute(
            sa.text("UPDATE database_locks SET name = :new WHERE name = :old"),
            {"old": f"{prefix}:{old}", "new": f"{prefix}:{new}"},
        )
    # A new worker publishes its own liveness record after startup.
    connection.execute(sa.text("DELETE FROM worker_heartbeats WHERE task_name = :old"), {"old": old})

    if violation := connection.exec_driver_sql("PRAGMA foreign_key_check").first():
        raise RuntimeError(f"Task rename failed the SQLite foreign key check in {violation[0]}")


def upgrade() -> None:
    _rename_task(old="wiki-liftwing", new="enwiki-revert-risk")


def downgrade() -> None:
    _rename_task(old="enwiki-revert-risk", new="wiki-liftwing")
