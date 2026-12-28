"""Record the common availability order of observations and resolutions.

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
    op.add_column("benchmark_ready_labels", sa.Column("replay_order", sa.BigInteger()))
    op.add_column("benchmark_ready_labels", sa.Column("ready_at", sa.DateTime()))
    op.add_column("archive_manifest", sa.Column("format_version", sa.Integer(), nullable=False, server_default="1"))


def downgrade() -> None:
    op.drop_column("archive_manifest", "format_version")
    op.drop_column("benchmark_ready_labels", "ready_at")
    op.drop_column("benchmark_ready_labels", "replay_order")
    op.drop_column("benchmark_events", "replay_order")
