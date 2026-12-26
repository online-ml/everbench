"""Store weekly ROCAUC and import scores for retained Wiki LiftWing predictions.

Revision ID: 0024_weekly_rocauc
Revises: 0023_remove_auto_research
"""

import pickle
from datetime import date, datetime

import sqlalchemy as sa
from river import metrics

from alembic import op

revision = "0024_weekly_rocauc"
down_revision = "0023_remove_auto_research"
branch_labels = None
depends_on = None


def upgrade() -> None:
    scores = op.create_table(
        "benchmark_weekly_scores",
        sa.Column("task_name", sa.String(), primary_key=True),
        sa.Column("week_start", sa.Date(), primary_key=True),
        sa.Column("model_id", sa.String(), primary_key=True),
        sa.Column("model_created_at", sa.DateTime(), primary_key=True),
        sa.Column("state", sa.LargeBinary(), nullable=False),
        sa.Column("observations", sa.BigInteger(), nullable=False),
        sa.Column("positives", sa.BigInteger(), nullable=False),
        sa.Column("rocauc", sa.Float()),
    )
    connection = op.get_bind()
    rows = connection.execute(
        sa.text("""
            SELECT date(event.inserted_at, 'weekday 0', '-6 days') AS week_start,
                   model.model_id, model.created_at,
                   json_extract(label.y, '$') AS target,
                   json_extract(state.prediction, '$') AS prediction
            FROM benchmark_events AS event
            JOIN benchmark_model_events AS state USING (task_name, event_id)
            JOIN benchmark_labels AS label USING (task_name, event_id)
            JOIN benchmark_models AS model ON model.task_name = state.task_name AND model.model_id = state.model_id
            WHERE event.task_name = 'wiki-liftwing'
              AND event.inserted_at >= date('now', 'weekday 0', '-55 days')
              AND state.prediction_status = 'predicted' AND state.evaluated_at IS NOT NULL
              AND json_type(label.y) IN ('integer', 'true', 'false')
              AND json_type(state.prediction) IN ('real', 'integer', 'true', 'false')
        """),
        execution_options={"yield_per": 1000},
    )
    batches = {}
    for week_start, model_id, created_at, target, prediction in rows:
        key = (week_start, model_id, created_at)
        if key not in batches:
            batches[key] = (metrics.ROCAUC(), 0, 0)
        metric, observations, positives = batches[key]
        metric.update(bool(target), prediction)
        batches[key] = (metric, observations + 1, positives + bool(target))

    for (week_start, model_id, created_at), (metric, observations, positives) in batches.items():
        connection.execute(
            scores.insert().values(
                task_name="wiki-liftwing",
                week_start=date.fromisoformat(week_start),
                model_id=model_id,
                model_created_at=datetime.fromisoformat(created_at),
                state=pickle.dumps(metric, protocol=pickle.HIGHEST_PROTOCOL),
                observations=observations,
                positives=positives,
                rocauc=float(metric.get()) if 0 < positives < observations else None,
            )
        )


def downgrade() -> None:
    op.drop_table("benchmark_weekly_scores")
