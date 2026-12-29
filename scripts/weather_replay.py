from __future__ import annotations

import argparse
import csv
import json
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any

import httpx

from everbench.models import PickledModel, metric_inputs_for, prediction_for
from everbench.records import Observation
from everbench.replay import ArchiveExample, replay
from everbench.tasks import TaskDefinition, load_task_named
from everbench.weather import AIRPORT_LAGS, AIRPORTS, BUOYS, MESONET, USER_AGENT, buoy_reports, mesonet_metar, with_lags
from everbench.weather_models import REGRESSION, WEATHER_TASKS, make_model, names, roster

ROOT = Path(__file__).resolve().parents[1]


def download(*, task_name: str, start: date, end: date, cache: Path) -> list[Observation]:
    cache.mkdir(parents=True, exist_ok=True)
    file = cache / f"{task_name}-{start}-{end}-lags.json"
    if file.exists():
        return [Observation(**record) for record in json.loads(file.read_text())]
    with httpx.Client(timeout=60, headers={"User-Agent": USER_AGENT}) as client:
        if task_name == REGRESSION:
            reports = [report for station in BUOYS for report in buoy_reports(client=client, station=station)]
        else:
            dates = {"1": start - timedelta(days=1), "2": end + timedelta(days=1)}
            response = client.get(
                MESONET,
                params={
                    **{
                        f"{key}{suffix}": getattr(day, key)
                        for suffix, day in dates.items()
                        for key in ("year", "month", "day")
                    },
                    "station": [airport[1:] for airport in AIRPORTS],
                    "data": ["vsby", "tmpf", "dwpf", "sknt", "gust", "drct", "alti"],
                    "tz": "Etc/UTC",
                    "format": "onlycomma",
                    "missing": "empty",
                    "trace": "empty",
                    "report_type": "3",
                },
            )
            response.raise_for_status()
            reports = list(
                with_lags(
                    reports=(
                        report
                        for row in csv.DictReader(response.text.splitlines())
                        if (report := mesonet_metar(row=row)) is not None
                    ),
                    lags=AIRPORT_LAGS,
                )
            )
    if not reports:
        raise ValueError(f"{task_name} returned no observations")
    file.write_text(json.dumps([asdict(report) for report in reports]))
    return reports


def examples(*, task: TaskDefinition, reports: list[Observation], start: date, end: date) -> list[ArchiveExample]:
    by_station: dict[str, dict[float, Observation]] = defaultdict(dict)
    for record in sorted(reports, key=lambda report: report.payload["observed_at"]):
        assert record.entity_key is not None
        by_station[record.entity_key].setdefault(record.timestamp, record)
    lower = datetime.combine(start, datetime.min.time(), UTC)
    upper = datetime.combine(end, datetime.min.time(), UTC)
    results = []
    policy = task.label_policy
    assert policy is not None
    for station in by_station.values():
        times = sorted(station)
        for origin in times:
            if not lower.timestamp() <= origin < upper.timestamp():
                continue
            record = station[origin]
            target_at = origin + policy.delay_seconds
            index = bisect_left(times, target_at)
            available = datetime.fromisoformat(record.payload["observed_at"])
            if index < len(times) and times[index] <= target_at + policy.tolerance_seconds:
                target = station[times[index]]
                resolved = max(datetime.fromisoformat(target.payload["observed_at"]), available)
                value = target.value
            else:
                resolved = datetime.fromtimestamp(origin + policy.close_after_seconds, UTC)
                value = None
            results.append(
                ArchiveExample(
                    event_id=record.event_id,
                    sequence=len(results) + 1,
                    payload=record.payload,
                    target=value,
                    available_at=available,
                    resolved_at=resolved,
                )
            )
    if not results or not any(record.target is not None for record in results):
        raise ValueError(f"{task.TASK_NAME} has no labelled reports for {start} through {end}")
    return sorted(results, key=lambda example: (example.available_at, example.event_id))


def run(*, task_name: str, candidate: str, mode: str | None, records: list[ArchiveExample], holdout: date) -> dict:
    task = load_task_named(task_name=task_name, directory=ROOT / "tasks")
    model = PickledModel(model_id=candidate, model=make_model(task_name=task_name, name=candidate, mode=mode))
    rounds = {group: task.weekly_metric.clone() for group in ("tuning", "holdout", "all")}

    def predict(*, event_id: str, event: dict) -> tuple[str, Any]:
        group = "holdout" if datetime.fromisoformat(event["observed_at"]).date() >= holdout else "tuning"
        return group, prediction_for(task=task, model=model, event_id=event_id, event=event)

    def score(*, target: Any, prediction: tuple[str, Any]) -> None:
        group, value = prediction
        for period in (group, "all"):
            metric = rounds[period]
            y, p = metric_inputs_for(task=task, metric=metric, y_true=target, prediction=value)
            metric.update(y, p)

    result = replay(
        observations=records, predict=predict, score=score, learn=model.learn_one if model.supports_learning else None
    )
    if result.labels != sum(row.target is not None for row in records):
        raise RuntimeError(f"{candidate} missed replay labels")
    return {
        "model": candidate,
        "mode": mode,
        "labels": result.labels,
        "latency_seconds": result.predict_seconds + result.learn_seconds,
        "snapshot_bytes": len(model.payload()),
        **{group: metric.get() for group, metric in rounds.items()},
    }


def try_one(*, job: tuple[str, str | None], task_name: str, records: list[ArchiveExample], holdout: date) -> dict:
    candidate, mode = job
    try:
        return run(task_name=task_name, candidate=candidate, mode=mode, records=records, holdout=holdout)
    except Exception as error:
        return {"model": candidate, "mode": mode, "error": f"{type(error).__name__}: {error}"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=WEATHER_TASKS)
    parser.add_argument("--end", type=date.fromisoformat, default=datetime.now(UTC).date())
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--compare-scaling", action="store_true")
    parser.add_argument("--model", action="append")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    task = load_task_named(task_name=args.task, directory=ROOT / "tasks")
    start = args.end - timedelta(days=7)
    reports = download(task_name=args.task, start=start, end=args.end, cache=args.cache)
    records = examples(task=task, reports=reports, start=start, end=args.end)
    specs = roster(task_name=args.task)
    jobs = [
        (name, mode)
        for name in (args.model or names(task_name=args.task))
        for mode in (
            ("raw", "standard")
            if args.compare_scaling and name in specs and specs[name].mode != "bins"
            else (specs[name].mode if name in specs else None,)
        )
    ]
    evaluate = partial(try_one, task_name=args.task, records=records, holdout=args.end - timedelta(days=3))
    failed = False
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for report in pool.map(evaluate_job, ((evaluate, job) for job in jobs)):
            failed |= "error" in report
            print(json.dumps(report, allow_nan=False), flush=True)
    if failed:
        raise SystemExit(1)


def evaluate_job(arguments: tuple[Callable, tuple[str, str | None]]) -> dict:  # noqa: PLR0917
    evaluate, job = arguments
    return evaluate(job=job)


if __name__ == "__main__":
    main()
