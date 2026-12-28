"""Track archives whose rows are still retained in SQLite.

Revision ID: 0028_archive_live_retention
Revises: 0027_recorded_weekly_scores
"""

import sqlalchemy as sa

from alembic import op

revision = "0028_archive_live_retention"
down_revision = "0027_recorded_weekly_scores"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "archive_manifest",
        sa.Column("live_rows_retained", sa.Boolean(), server_default="0", nullable=False),
    )


def downgrade() -> None:
    # The previous code counts all manifest rows as already removed from SQLite.
    # Refuse to remove the flag while that assumption would double count rows.
    if op.get_bind().execute(sa.text("SELECT 1 FROM archive_manifest WHERE live_rows_retained LIMIT 1")).first():
        raise RuntimeError("Purge retained archive rows before downgrading")
    op.drop_column("archive_manifest", "live_rows_retained")
