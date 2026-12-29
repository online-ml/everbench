"""Source transports yield normalized observations and label updates."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from threading import Event
from typing import Protocol

import httpx

from everbench.records import LabelInput, Observation
from everbench.sse import subscribe

Input = Observation | LabelInput


@dataclass(frozen=True, kw_only=True)
class SourceMessage:
    records: tuple[Input, ...]
    cursor: str | None = None


class Source(Protocol):
    @property
    def name(self) -> str: ...

    def read(self, *, stop: Event, cursor: Callable[[], str | None]) -> Iterable[SourceMessage]: ...


@dataclass(frozen=True, kw_only=True)
class SSESource:
    name: str
    url: str
    decode: Callable[..., Iterable[Input]]

    def read(self, *, stop: Event, cursor: Callable[[], str | None]) -> Iterator[SourceMessage]:
        for message in subscribe(name=self.name, url=self.url, stop=stop, last_event_id=cursor):
            yield SourceMessage(records=tuple(self.decode(event=message.payload)), cursor=message.event_id)


@dataclass(frozen=True, kw_only=True)
class PollingSource:
    name: str
    interval_seconds: float
    poll: Callable[..., Iterable[Input]]

    def read(self, *, stop: Event, cursor: Callable[[], str | None]) -> Iterator[SourceMessage]:
        with httpx.Client(timeout=30, follow_redirects=True) as client:
            while not stop.is_set():
                started_at = time.monotonic()
                try:
                    yield SourceMessage(records=tuple(self.poll(client=client)))
                except (httpx.HTTPError, KeyError, TypeError, ValueError):
                    logging.exception("%s poll failed; retrying next interval", self.name)
                stop.wait(timeout=max(0.0, self.interval_seconds - (time.monotonic() - started_at)))


@dataclass(frozen=True, kw_only=True)
class SnapshotSource:
    name: str
    interval_seconds: float
    max_age_seconds: float
    poll: Callable[..., Iterable[Observation]]

    def read(self, *, stop: Event, cursor: Callable[[], str | None]) -> Iterator[SourceMessage]:
        watermarks: dict[str, float] = json.loads(cursor() or "{}")
        source = PollingSource(name=self.name, interval_seconds=self.interval_seconds, poll=self.poll)
        for message in source.read(stop=stop, cursor=cursor):
            cutoff = time.time() - self.max_age_seconds
            records = []
            for snapshot in sorted(message.records, key=lambda record: getattr(record, "timestamp", 0)):
                if not isinstance(snapshot, Observation) or snapshot.entity_key is None:
                    raise ValueError("snapshot sources require observations with an entity key")
                previous = watermarks.get(snapshot.entity_key)
                if snapshot.timestamp < cutoff or (previous is not None and snapshot.timestamp <= previous):
                    continue
                watermarks[snapshot.entity_key] = snapshot.timestamp
                records.append(snapshot)
            if records:
                yield SourceMessage(records=tuple(records), cursor=json.dumps(watermarks, sort_keys=True))
