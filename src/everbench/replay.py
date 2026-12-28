"""Shared archive decoding and delayed replay, retaining only pending targets."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import date, datetime
from heapq import heappop, heappush
from itertools import chain
from pathlib import Path
from time import perf_counter
from typing import Any

from everbench.models import PredictionUnavailable


@dataclass(frozen=True, slots=True, kw_only=True)
class ArchiveExample:
    event_id: str
    sequence: int
    payload: dict[str, Any]
    target: Any
    available_at: datetime
    resolved_at: datetime
    observation_order: int | None = None
    resolution_order: int | None = None
    origin_at: datetime | None = None
    archive_week: date | None = None
    score: bool = True


def read_examples(*, path: Path | bytes, score: bool = True) -> Iterator[ArchiveExample]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(pa.BufferReader(path) if isinstance(path, bytes) else path)
    metadata = parquet.schema_arrow.metadata or {}
    week_value = metadata.get(b"everbench.week_start")
    archive_week = date.fromisoformat(week_value.decode()) if week_value else None
    columns = ["event_id", "event_sequence", "payload_json", "label", "event_available_at", "label_available_at"]
    order_columns = {"observation_order", "resolution_order"}
    archive_order_columns = order_columns.intersection(parquet.schema_arrow.names)
    if archive_order_columns and archive_order_columns != order_columns:
        raise ValueError("archive must contain both observation and resolution order")
    columns.extend(sorted(archive_order_columns))
    if "event_origin_at" in parquet.schema_arrow.names:
        columns.append("event_origin_at")
    for batch in parquet.iter_batches(columns=columns):
        for row in batch.to_pylist():
            event_at = datetime.fromisoformat(row["event_available_at"])
            resolved_at = max(datetime.fromisoformat(row["label_available_at"]), event_at)
            payload = json.loads(row["payload_json"])
            if not isinstance(payload, dict):
                raise TypeError(f"archived event {row['event_id']!r} is not a mapping")
            observation_order = row.get("observation_order")
            resolution_order = row.get("resolution_order")
            origin_at = row.get("event_origin_at")
            if archive_order_columns and (
                not isinstance(observation_order, int)
                or not isinstance(resolution_order, int)
                or resolution_order <= observation_order
            ):
                raise ValueError(f"invalid replay order for archived event {row['event_id']!r}")
            yield ArchiveExample(
                event_id=row["event_id"],
                sequence=int(row["event_sequence"]),
                payload=payload,
                target=row["label"],
                available_at=event_at,
                resolved_at=resolved_at,
                observation_order=observation_order,
                resolution_order=resolution_order,
                origin_at=datetime.fromisoformat(origin_at) if origin_at else None,
                archive_week=archive_week,
                score=score,
            )


@dataclass(kw_only=True)
class ReplayResult:
    predictions: int = 0
    labels: int = 0
    targets: int = 0
    unavailable_predictions: int = 0
    warmup_predictions: int = 0
    predict_seconds: float = 0.0
    learn_seconds: float = 0.0


def _ordered_actions(*, observations: Iterable[ArchiveExample]) -> Iterator[tuple[int, ArchiveExample, bool]]:
    pending: list[tuple[int, int, ArchiveExample]] = []
    previous_order = 0
    for index, observation in enumerate(observations):
        order = observation.observation_order
        resolved_order = observation.resolution_order
        if order is None or resolved_order is None:
            raise ValueError("cannot combine time-based archives with ordered archives")
        if order <= previous_order or resolved_order <= order:
            raise ValueError("archives must be replayed in increasing availability order")
        previous_order = order
        while pending and pending[0][0] < order:
            _, pending_index, resolved = heappop(pending)
            yield pending_index, resolved, True
        if pending and pending[0][0] == order:
            raise ValueError("observation and resolution cannot share an availability order")
        yield index, observation, False
        heappush(pending, (resolved_order, index, observation))
    while pending:
        _, index, resolved = heappop(pending)
        yield index, resolved, True


def _legacy_actions(*, observations: Iterable[ArchiveExample]) -> Iterator[tuple[int, ArchiveExample, bool]]:
    from river import stream

    answers = stream.simulate_qa(
        dataset=(({"observation": observation}, True) for observation in observations),
        moment=lambda record: record["observation"].available_at,
        delay=lambda record, _: record["observation"].resolved_at - record["observation"].available_at,
        copy=False,
    )
    for index, record, resolved in answers:
        observation = record["observation"]
        if observation.observation_order is not None:
            raise ValueError("cannot combine time-based archives with ordered archives")
        yield index, observation, resolved is not None


def replay(
    *,
    observations: Iterable[ArchiveExample],
    predict: Callable[..., Any],
    score: Callable[..., None],
    learn: Callable[..., None] | None,
) -> ReplayResult:
    """Predict, score, and learn in recorded availability order."""
    result = ReplayResult()
    predictions: dict[int, Any] = {}
    remaining = iter(observations)
    first = next(remaining, None)
    if first is None:
        return result
    ordered = first.observation_order is not None
    examples = chain((first,), remaining)
    actions = _ordered_actions(observations=examples) if ordered else _legacy_actions(observations=examples)
    for index, observation, resolved in actions:
        if not resolved:
            started = perf_counter()
            try:
                prediction = predict(event_id=observation.event_id, event=copy.deepcopy(observation.payload))
            except PredictionUnavailable:
                if not ordered:
                    raise
                result.unavailable_predictions += observation.score
                result.predict_seconds += perf_counter() - started
                continue
            result.predict_seconds += perf_counter() - started
            result.predictions += observation.score
            result.warmup_predictions += not observation.score
            if observation.score and observation.target is not None:
                predictions[index] = prediction
        elif observation.target is not None:
            result.targets += observation.score
            if index in predictions:
                score(target=observation.target, prediction=predictions.pop(index))
                result.labels += 1
            if learn is not None:
                started = perf_counter()
                learn(event_id=observation.event_id, event=copy.deepcopy(observation.payload), label=observation.target)
                result.learn_seconds += perf_counter() - started
    return result
