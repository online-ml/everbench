from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from everbench import artifacts
from everbench.archive import replay_archive
from everbench.metrics import ExactROCAUC
from everbench.replay import read_examples, replay
from everbench.tasks import load_task
from tasks.enwiki_revert_risk.auto.prepare import _select_archives


class DelayedRate:
    """A model whose prediction exposes whether labels arrived too early."""

    def __init__(self) -> None:
        self.seen = 0

    def predict_one(self, *, event_id: str, event: dict[str, Any]) -> float:
        del event_id, event
        return float(self.seen)

    def learn_one(self, *, event_id: str, event: dict[str, Any], label: int) -> None:
        del event_id, event, label
        self.seen += 1


def test_labels_only_affect_the_model_when_they_become_available(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("EVERBENCH_MODEL_SIGNING_KEY", "test-signing-key")
    task = load_task(path=Path(__file__).parents[1] / "tasks" / "dummy" / "task.py")
    model = DelayedRate()
    payload = artifacts.dumps(model=model)
    signature = artifacts.sign(payload=payload)
    rows = [
        {
            "event_id": "one",
            "event_sequence": 1,
            "event_available_at": "2026-01-01T00:00:00+00:00",
            "payload_json": '{"value":1}',
            "label": 1,
            "label_available_at": "2026-01-01T00:00:03+00:00",
        },
        {
            "event_id": "two",
            "event_sequence": 2,
            "event_available_at": "2026-01-01T00:00:01+00:00",
            "payload_json": '{"value":2}',
            "label": 0,
            "label_available_at": "2026-01-01T00:00:04+00:00",
        },
    ]
    archive = tmp_path / "events.parquet"
    pq.write_table(pa.Table.from_pylist(rows), archive)

    result = replay_archive(
        task=task, uploaded_model=artifacts.loads(payload=payload, signature=signature), path=archive
    )

    # Both predictions happen before the first label. A row-at-a-time replay
    # would learn the first label before predicting the second event.
    assert result["predictions"] == 2
    assert result["labels"] == 2
    assert result["metrics"]["Accuracy"] == 0.5
    assert result["timing_seconds"]["predict"] >= 0.0
    assert result["timing_seconds"]["learn"] >= 0.0
    assert result["timing_seconds"]["total"] == (
        result["timing_seconds"]["predict"] + result["timing_seconds"]["learn"]
    )


def test_label_inbox_arrival_before_event_is_clamped_to_event_time(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("EVERBENCH_MODEL_SIGNING_KEY", "test-signing-key")
    task = load_task(path=Path(__file__).parents[1] / "tasks" / "dummy" / "task.py")
    rows = [
        {
            "event_id": "late-event",
            "event_sequence": 1,
            "event_available_at": "2026-01-01T00:00:02+00:00",
            "payload_json": '{"value":1}',
            "label": 1,
            "label_available_at": "2026-01-01T00:00:01+00:00",
        }
    ]
    path = tmp_path / "early-label.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)

    result = replay_archive(task=task, uploaded_model=DelayedRate(), path=path)

    assert result["predictions"] == 1
    assert result["labels"] == 1


def test_ordered_replay_merges_warmup_resolutions_without_scoring_warmup(*, tmp_path: Path) -> None:
    monday = datetime(2026, 12, 14, tzinfo=UTC)
    previous_week = tmp_path / "warmup.parquet"
    scored_week = tmp_path / "scored.parquet"
    warmup = {
        "event_id": "warmup",
        "event_sequence": 1,
        "event_available_at": (monday - timedelta(minutes=1)).isoformat(),
        "payload_json": "{}",
        "label": 0,
        "label_available_at": monday.isoformat(),
        "observation_order": 1,
        "resolution_order": 3,
    }
    pq.write_table(pa.Table.from_pylist([warmup]), previous_week)
    pq.write_table(
        pa.Table.from_pylist(
            [
                dict(
                    warmup,
                    event_id="before",
                    event_sequence=2,
                    event_available_at=monday.isoformat(),
                    observation_order=2,
                    resolution_order=5,
                    label=1,
                ),
                dict(
                    warmup,
                    event_id="after",
                    event_sequence=3,
                    event_available_at=monday.isoformat(),
                    observation_order=4,
                    resolution_order=6,
                    label=0,
                ),
            ]
        ),
        scored_week,
    )
    trace = []

    def predict(*, event_id: str, event: dict) -> str:
        trace.append(("predict", event_id))
        return event_id

    def score(*, target: int, prediction: str) -> None:
        trace.append(("score", prediction))

    def learn(*, event_id: str, event: dict, label: int) -> None:
        trace.append(("learn", event_id))

    result = replay(
        observations=(*read_examples(path=previous_week, score=False), *read_examples(path=scored_week)),
        predict=predict,
        score=score,
        learn=learn,
    )

    assert trace == [
        ("predict", "warmup"),
        ("predict", "before"),
        ("learn", "warmup"),
        ("predict", "after"),
        ("score", "before"),
        ("learn", "before"),
        ("score", "after"),
        ("learn", "after"),
    ]
    assert (result.warmup_predictions, result.predictions, result.labels) == (1, 2, 2)


def test_exact_roc_auc_uses_pair_order_and_half_credit_for_ties() -> None:
    metric = ExactROCAUC()
    for target, score in ((0, 0.02), (0, 0.04), (1, 0.04), (1, 0.08)):
        metric.update(target, score)
    assert metric.get() == 0.875


def test_source_weeks_are_merged_in_receipt_order(*, tmp_path: Path) -> None:
    class Model:
        def __init__(self) -> None:
            self.trace = []
            self.ready = False

        def predict_one(self, *, event_id: str, event: dict) -> float:
            self.trace.append(("predict", event_id))
            return 0.8 if self.ready else 0.2

        def learn_one(self, *, event_id: str, event: dict, label: int) -> None:
            self.trace.append(("learn", event_id))
            self.ready = True

    def row(*, identifier: str, origin: str, arrive: int, resolve: int, label: int) -> dict:
        return {
            "event_id": identifier,
            "event_sequence": arrive,
            "observation_order": arrive,
            "resolution_order": resolve,
            "payload_json": "{}",
            "event_origin_at": origin,
            "event_available_at": "2026-12-14T00:01:00+00:00",
            "label_available_at": "2026-12-14T00:02:00+00:00",
            "label": label,
        }

    warmup = tmp_path / "warmup.parquet"
    scored = tmp_path / "scored.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                row(identifier="late-warmup", origin="2026-12-13T23:59:59+00:00", arrive=2, resolve=3, label=1),
            ]
        ).replace_schema_metadata({b"everbench.week_start": b"2026-12-07"}),
        warmup,
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                row(identifier="early", origin="2026-12-14T00:00:00+00:00", arrive=1, resolve=6, label=0),
                row(identifier="sealed-week", origin="2026-12-06T23:59:00+00:00", arrive=4, resolve=7, label=1),
                row(identifier="later", origin="2026-12-14T00:00:10+00:00", arrive=5, resolve=8, label=1),
            ]
        ).replace_schema_metadata({b"everbench.week_start": b"2026-12-14"}),
        scored,
    )

    model = Model()
    result = replay_archive(
        task=load_task(path="tasks/enwiki_revert_risk/task.py"),
        uploaded_model=model,
        path=scored,
        warmup_path=warmup,
    )

    assert model.trace == [
        ("predict", "early"),
        ("predict", "late-warmup"),
        ("learn", "late-warmup"),
        ("predict", "later"),
        ("learn", "early"),
        ("learn", "later"),
    ]
    assert result["warmup_predictions"] == 1
    assert result["predictions"] == result["labels"] == 2
    assert result["metrics"]["ROCAUC"] == 1.0


def test_experiment_chooses_the_latest_consecutive_ordered_weeks() -> None:
    isolated = {"week_start": "2026-12-28", "format_version": 2}
    scored = {"week_start": "2026-12-14", "format_version": 2}
    warmup = {"week_start": "2026-12-07", "format_version": 2}
    legacy = {"week_start": "2026-11-30"}
    manifests = [isolated, scored, warmup, legacy]
    assert _select_archives(manifests=manifests, legacy=False) == (scored, warmup)
    assert _select_archives(manifests=manifests, legacy=True) == (legacy, None)
