"""Allow weekly scores from observations with recorded predictions.

Revision ID: 0027_recorded_weekly_scores
Revises: 0026_replay_order
"""

import sqlalchemy as sa

from alembic import op

revision = "0027_recorded_weekly_scores"
down_revision = "0026_replay_order"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("benchmark_weekly_scores") as table:
        table.alter_column("warmup_sha256", existing_type=sa.String(64), nullable=True)


def downgrade() -> None:
    op.execute("DELETE FROM benchmark_weekly_scores WHERE warmup_sha256 IS NULL")
    with op.batch_alter_table("benchmark_weekly_scores") as table:
        table.alter_column("warmup_sha256", existing_type=sa.String(64), nullable=False)
