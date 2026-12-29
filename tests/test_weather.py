from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from everbench import event_store
from everbench.db import make_engine
from everbench.records import Observation
from everbench.schema import Base, BenchmarkLabel
from everbench.sources import PollingSource, SnapshotSource, SourceMessage
from everbench.tasks import load_task_named
from everbench.weather import airport_reports, parse_buoy, parse_metar, with_lags
from everbench.weather_models import names
from everbench.weather_registration import register_weather_models

BUOY = """#YY MM DD hh mm WDIR WSPD WVHT PRES
#yr mo dy hr mn degT m/s m hPa
2026 12 22 17 20 180 6.5 2.8 1005
2026 12 22 17 00 180 6.2 MM 1007
2026 12 22 16 20 180 6.1 2.3 MM
"""


def test_buoy_filters_missing_targets_and_builds_causal_lags() -> None:
    reports = list(parse_buoy(station="46042", text=BUOY))
    early, late = with_lags(reports=reports, lags={60: ("wave_height_m", "wind_speed_ms")})

    assert early.value == 2.3
    assert "pressure_hpa" not in early.payload["measurements"]
    assert "wave_height_m_change_60m" not in early.payload["measurements"]
    assert late.value == 2.8
    assert late.payload["measurements"]["wave_height_m_change_60m"] == pytest.approx(0.5)
    assert late.payload["measurements"]["wind_speed_ms_change_60m"] == pytest.approx(0.4)


def test_metar_matches_the_next_slot_and_does_not_substitute_special_reports(*, tmp_path: Path) -> None:
    task = load_task_named(task_name="airport-visibility")
    origin = datetime(2026, 12, 22, 16, tzinfo=UTC)
    row = {
        "icaoId": "KSFO",
        "metarType": "METAR",
        "visib": "10+",
        "temp": 6,
        "dewp": 5,
        "obsTime": (origin - timedelta(minutes=4)).timestamp(),
        "reportTime": origin.isoformat(),
    }
    start = parse_metar(row=row)
    assert start is not None
    assert start.value is False
    next_at = origin + timedelta(hours=1)
    assert parse_metar(row={**row, "metarType": "SPECI", "visib": 1}) is None
    assert parse_metar(row={**row, "visib": None}) is None
    target = parse_metar(row={**row, "reportTime": next_at.isoformat(), "obsTime": next_at.timestamp(), "visib": 2})
    assert target is not None
    assert target.value is True
    assert target.timestamp - start.timestamp == 3600
    engine = make_engine(url=f"sqlite:///{tmp_path / 'events.db'}")
    Base.metadata.create_all(engine)
    with Session(engine) as session, session.begin():
        event_store.add_events(session=session, task_name=task.TASK_NAME, events=[start], policy=task.label_policy)
        assert session.scalar(select(BenchmarkLabel)) is None
        event_store.add_events(session=session, task_name=task.TASK_NAME, events=[target], policy=task.label_policy)
        label = session.scalar(select(BenchmarkLabel))
        assert label is not None
        assert (label.event_id, label.y) == (start.event_id, True)
    engine.dispose()


def test_live_metar_only_emits_the_latest_report_per_airport() -> None:
    origin = datetime(2026, 12, 22, 16, tzinfo=UTC)
    row = {
        "icaoId": "KSFO",
        "metarType": "METAR",
        "visib": "10+",
        "obsTime": (origin - timedelta(minutes=4)).timestamp(),
        "reportTime": origin.isoformat(),
    }
    next_at = origin + timedelta(hours=1)
    target = {**row, "reportTime": next_at.isoformat(), "obsTime": next_at.timestamp(), "visib": 2}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=[target, row]))
    with httpx.Client(transport=transport) as client:
        (latest,) = airport_reports(client=client)
    assert latest.timestamp == next_at.timestamp()
    assert latest.payload["measurements"]["visibility_mi_change_60m"] == -8


def test_snapshot_source_uses_durable_watermarks_and_ignores_stale_reports(*, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("everbench.sources.time.time", lambda: 100.0)
    old = Observation(entity_key="a", event_id="old", timestamp=30, payload={})
    duplicate = Observation(entity_key="a", event_id="known", timestamp=60, payload={})
    a = Observation(entity_key="a", event_id="a", timestamp=90, payload={})
    b = Observation(entity_key="b", event_id="b", timestamp=80, payload={})

    def polls(*args, **kwargs):
        yield SourceMessage(records=(a, old, a, duplicate, b))
        yield SourceMessage(records=(a, b))

    monkeypatch.setattr(PollingSource, "read", polls)
    source = SnapshotSource(name="test", max_age_seconds=60, interval_seconds=60, poll=lambda **_: ())
    (message,) = source.read(stop=Event(), cursor=lambda: '{"a": 60}')
    assert message.records == (b, a)
    assert json.loads(message.cursor or "") == {"a": 90, "b": 80}


@pytest.mark.parametrize("task_name", ["buoy-wave-height", "airport-visibility"])
def test_reference_model_enrollment_is_idempotent(
    *, task_name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from everbench.model_store import active_uploaded_model_count, weekly_registrations

    monkeypatch.setenv("EVERBENCH_MODEL_SIGNING_KEY", "test-signing-key")
    engine = make_engine(url=f"sqlite:///{tmp_path / 'events.db'}")
    Base.metadata.create_all(engine)
    for _ in range(2):
        with Session(engine) as session, session.begin():
            register_weather_models(session=session, task_name=task_name)
    with Session(engine) as session:
        assert active_uploaded_model_count(session=session, task_name=task_name) == 0
        registrations = weekly_registrations(session=session, task_name=task_name)
        assert {model.model_id for model, _ in registrations} == {
            f"river-{name}" for name in names(task_name=task_name)
        }
        assert all(replayable for _, replayable in registrations)
    engine.dispose()
