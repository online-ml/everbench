"""Record replay inputs and replace scoring-time weekly summaries.

Revision ID: 0026_replay_order
Revises: 0025_rename_enwiki_task
"""

import sqlalchemy as sa

from alembic import op

revision = "0026_replay_order"
down_revision = "0025_rename_enwiki_task"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("benchmark_events", sa.Column("replay_order", sa.BigInteger()))
    op.add_column("benchmark_events", sa.Column("archive_week", sa.Date()))
    op.create_index("benchmark_events_archive_week_idx", "benchmark_events", ["task_name", "archive_week"])
    op.add_column("benchmark_ready_labels", sa.Column("replay_order", sa.BigInteger()))
    op.add_column("benchmark_ready_labels", sa.Column("ready_at", sa.DateTime()))
    op.add_column("archive_manifest", sa.Column("format_version", sa.Integer(), nullable=False, server_default="1"))
    op.create_table(
        "archive_week_seals",
        sa.Column("task_name", sa.String(), primary_key=True),
        sa.Column("week_start", sa.Date(), primary_key=True),
    )
    op.execute(
        "INSERT INTO archive_week_seals (task_name, week_start) SELECT task_name, event_date FROM archive_manifest"
    )
    op.drop_table("benchmark_weekly_scores")
    op.create_table(
        "benchmark_weekly_scores",
        sa.Column("task_name", sa.String(), primary_key=True),
        sa.Column("week_start", sa.Date(), primary_key=True),
        sa.Column("model_id", sa.String(), primary_key=True),
        sa.Column("model_created_at", sa.DateTime(), primary_key=True),
        sa.Column("artifact_id", sa.String(), nullable=False),
        sa.Column("archive_sha256", sa.String(64), nullable=False),
        sa.Column("warmup_sha256", sa.String(64), nullable=False),
        sa.Column("metrics", sa.JSON(), nullable=False),
        sa.Column("predictions", sa.BigInteger(), nullable=False),
        sa.Column("targets", sa.BigInteger(), nullable=False),
        sa.Column("scored", sa.BigInteger(), nullable=False),
        sa.Column("unavailable_predictions", sa.BigInteger(), nullable=False),
        sa.Column("error", sa.Text()),
    )
    op.execute(
        """
        UPDATE model_artifacts
           SET metadata = json_set(metadata, '$.replayable', json('false'))
         WHERE json_extract(metadata, '$.class_name') = 'LiftWingRevertRisk'
        """
    )


def downgrade() -> None:
    op.drop_table("benchmark_weekly_scores")
    op.create_table(
        "benchmark_weekly_scores",
        sa.Column("task_name", sa.String(), primary_key=True),
        sa.Column("metric_name", sa.String(), primary_key=True),
        sa.Column("week_start", sa.Date(), primary_key=True),
        sa.Column("model_id", sa.String(), primary_key=True),
        sa.Column("model_created_at", sa.DateTime(), primary_key=True),
        sa.Column("state", sa.LargeBinary(), nullable=False),
        sa.Column("observations", sa.BigInteger(), nullable=False),
        sa.Column("value", sa.Float()),
    )
    op.drop_table("archive_week_seals")
    op.drop_column("archive_manifest", "format_version")
    op.drop_column("benchmark_ready_labels", "ready_at")
    op.drop_column("benchmark_ready_labels", "replay_order")
    op.drop_index("benchmark_events_archive_week_idx", table_name="benchmark_events")
    op.drop_column("benchmark_events", "archive_week")
    op.drop_column("benchmark_events", "replay_order")
