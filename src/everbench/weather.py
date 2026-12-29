from __future__ import annotations

import math
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import httpx

from everbench.records import Observation

BUOYS = ("46013", "46026", "46042")
AIRPORTS = (
    "KATL",
    "KBOS",
    "KDEN",
    "KDFW",
    "KEWR",
    "KIAH",
    "KJFK",
    "KLAX",
    "KMIA",
    "KMRY",
    "KMSP",
    "KOAK",
    "KORD",
    "KPDX",
    "KPHL",
    "KSEA",
    "KSFO",
    "KSJC",
    "KSLC",
    "KSMF",
)
NDBC = "https://www.ndbc.noaa.gov/data/realtime2"
METAR = "https://aviationweather.gov/api/data/metar"
MESONET = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
USER_AGENT = "Everbench (https://github.com/online-ml/everbench)"
WAVE_FIELDS = {
    "WVHT": "wave_height_m",
    "DPD": "dominant_period_s",
    "APD": "average_period_s",
    "WSPD": "wind_speed_ms",
    "GST": "wind_gust_ms",
    "PRES": "pressure_hpa",
    "ATMP": "air_temp_c",
    "WTMP": "water_temp_c",
    "DEWP": "dewpoint_c",
    "PTDY": "pressure_tendency_hpa",
}
METAR_FIELDS = {
    "visib": "visibility_mi",
    "temp": "air_temp_c",
    "dewp": "dewpoint_c",
    "wspd": "wind_speed_kt",
    "wgst": "wind_gust_kt",
    "altim": "pressure_hpa",
}


def number(*, value: object) -> float | None:
    try:
        result = float(str(value).strip().rstrip("+"))
    except ValueError:
        return None
    return result if math.isfinite(result) else None


def features(*, values: dict, fields: dict[str, str]) -> dict[str, float]:
    return {name: value for column, name in fields.items() if (value := number(value=values.get(column))) is not None}


def direction(*, values: dict, column: str, prefix: str, into: dict[str, float]) -> None:
    value = number(value=values.get(column))
    if value is not None and 0 <= value <= 360:
        into[f"{prefix}_sin"] = math.sin(math.radians(value))
        into[f"{prefix}_cos"] = math.cos(math.radians(value))


def parse_buoy(*, station: str, text: str) -> Iterator[Observation]:
    header, _, *rows = text.splitlines()
    columns = header.split()[5:]
    for row in rows:
        words = row.split()
        if len(words) != 5 + len(columns):
            continue
        try:
            observed = datetime(*map(int, words[:5]), tzinfo=UTC)
        except ValueError:
            continue
        values = dict(zip(columns, words[5:], strict=True))
        readings = features(values=values, fields=WAVE_FIELDS)
        if (height := readings.get("wave_height_m")) is None or height < 0:
            continue
        direction(values=values, column="WDIR", prefix="wind", into=readings)
        direction(values=values, column="MWD", prefix="waves", into=readings)
        yield Observation(
            event_id=f"{station}:{observed:%Y%m%d%H%M}",
            timestamp=observed.timestamp(),
            entity_key=station,
            value=height,
            payload={"station": station, "measurements": readings, "observed_at": observed.isoformat()},
        )


WAVE_LAGS = {60: ("wave_height_m", "wind_speed_ms"), 180: ("wave_height_m",), 360: ("wave_height_m",)}
AIRPORT_LAGS = {60: ("visibility_mi", "dewpoint_spread_c"), 120: ("visibility_mi",)}


def with_lags(*, reports: Iterable[Observation], lags: dict[int, tuple[str, ...]]) -> Iterator[Observation]:
    by_station: dict[str, dict[float, Observation]] = defaultdict(dict)
    for report in sorted(reports, key=lambda report: report.payload["observed_at"]):
        assert report.entity_key is not None
        by_station[report.entity_key].setdefault(report.timestamp, report)
    for station in by_station.values():
        times = sorted(station)
        for timestamp in times:
            report = station[timestamp]
            measurements = report.payload["measurements"]
            extra = {}
            for minutes, fields in lags.items():
                due = timestamp - minutes * 60
                index = bisect_right(times, due) - 1
                if index < 0 or due - times[index] > 45 * 60:
                    continue
                earlier = station[times[index]].payload["measurements"]
                for key in fields:
                    if key in measurements and key in earlier:
                        extra[f"{key}_change_{minutes}m"] = measurements[key] - earlier[key]
            yield replace(report, payload={**report.payload, "measurements": {**measurements, **extra}})


def lag_feature_names(*, lags: dict[int, tuple[str, ...]]) -> tuple[str, ...]:
    return tuple(f"{field}_change_{minutes}m" for minutes, fields in lags.items() for field in fields)


def buoy_reports(*, client: httpx.Client, station: str) -> Iterator[Observation]:
    response = client.get(f"{NDBC}/{station}.txt", headers={"User-Agent": USER_AGENT})
    response.raise_for_status()
    yield from with_lags(reports=parse_buoy(station=station, text=response.text), lags=WAVE_LAGS)


def parse_metar(*, row: dict) -> Observation | None:
    if row.get("metarType") != "METAR" or row.get("icaoId") not in AIRPORTS:
        return None
    station = row["icaoId"]
    readings = features(values=row, fields=METAR_FIELDS)
    if (visibility := readings.get("visibility_mi")) is None or visibility < 0:
        return None
    observed = datetime.fromtimestamp(row["obsTime"], UTC)
    scheduled = datetime.fromisoformat(row["reportTime"])
    if scheduled.tzinfo is None:
        raise ValueError("METAR reportTime must include its UTC offset")
    direction(values=row, column="wdir", prefix="wind", into=readings)
    if "air_temp_c" in readings and "dewpoint_c" in readings:
        readings["dewpoint_spread_c"] = readings["air_temp_c"] - readings["dewpoint_c"]
    return Observation(
        event_id=f"{station}:{scheduled:%Y%m%d%H}",
        timestamp=scheduled.timestamp(),
        entity_key=station,
        value=visibility < 3,
        payload={"station": station, "measurements": readings, "observed_at": observed.isoformat()},
    )


def airport_reports(*, client: httpx.Client) -> Iterator[Observation]:
    response = client.get(
        METAR,
        params={"format": "json", "hours": 3, "ids": ",".join(AIRPORTS)},
        headers={"User-Agent": USER_AGENT},
    )
    response.raise_for_status()
    if response.status_code == 204:
        return
    latest = {
        report.entity_key: report for report in with_lags(reports=valid_metars(rows=response.json()), lags=AIRPORT_LAGS)
    }
    yield from latest.values()


def valid_metars(*, rows: Iterable[dict]) -> Iterator[Observation]:
    for row in rows:
        try:
            if (observation := parse_metar(row=row)) is not None:
                yield observation
        except (KeyError, TypeError, ValueError, OverflowError):
            continue


def mesonet_metar(*, row: dict[str, str]) -> Observation | None:
    observed = datetime.fromisoformat(row["valid"]).replace(tzinfo=UTC)
    scheduled = (observed + timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0)
    station = row["station"]
    temperature = number(value=row.get("tmpf"))
    dewpoint = number(value=row.get("dwpf"))
    pressure = number(value=row.get("alti"))
    return parse_metar(
        row={
            "metarType": "METAR",
            "icaoId": station if station.startswith("K") and len(station) == 4 else f"K{station}",
            "obsTime": observed.timestamp(),
            "reportTime": scheduled.isoformat(),
            "visib": row.get("vsby"),
            "temp": (temperature - 32) / 1.8 if temperature is not None else None,
            "dewp": (dewpoint - 32) / 1.8 if dewpoint is not None else None,
            "wspd": row.get("sknt"),
            "wgst": row.get("gust"),
            "wdir": row.get("drct"),
            "altim": pressure * 33.8638866667 if pressure is not None else None,
        }
    )
