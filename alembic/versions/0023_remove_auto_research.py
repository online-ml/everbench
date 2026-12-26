"""Remove autonomous research from existing installations.

Revision ID: 0023_remove_auto_research
Revises: 0022_sequence_checkpoints
"""

from alembic import op

revision = "0023_remove_auto_research"
down_revision = "0022_sequence_checkpoints"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # These pickles depend on deleted Python classes. Keep their model records
    # and artifacts, but exclude them from live processing before workers start.
    op.execute("""
        UPDATE benchmark_models
        SET active = 0
        WHERE active AND EXISTS (
            SELECT 1
            FROM model_artifacts AS artifact
            WHERE artifact.artifact_id = benchmark_models.artifact_id
              AND (
                  json_extract(artifact.metadata, '$.source') IN ('auto-bootstrap', 'auto-promotion')
                  OR (
                      benchmark_models.owner = 'everbench-auto'
                      AND json_type(artifact.metadata, '$.generation') IS NOT NULL
                      AND json_type(artifact.metadata, '$.source_code') IS NOT NULL
                  )
              )
        )
    """)
    op.execute("DELETE FROM worker_heartbeats WHERE role = 'auto-researcher'")
    op.drop_table("auto_experiments")


def downgrade() -> None:
    raise RuntimeError("Restore a pre-upgrade backup to recover the research experiment ledger.")
