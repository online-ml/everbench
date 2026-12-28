"""Prepare one dataset and run the same replay for every candidate."""

from __future__ import annotations

import json
import re
import runpy
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import click
import httpx
import pyarrow.parquet as pq

from everbench import archive, artifacts
from everbench.tasks import load_task

HERE = Path(__file__).resolve().parent
TASK = "enwiki-revert-risk"
ARCHIVES = f"/api/tasks/{TASK}/archives"


def _select_archives(*, manifests: list[dict[str, Any]], legacy: bool) -> tuple[dict[str, Any], dict[str, Any] | None]:
    by_week = {date.fromisoformat(entry["week_start"]): entry for entry in manifests}
    for week in sorted(by_week, reverse=True):
        scored = by_week[week]
        if legacy:
            if scored.get("format_version", 1) == 1:
                return scored, None
            continue
        warmup = by_week.get(week - timedelta(weeks=1))
        if scored.get("format_version", 1) >= 2 and warmup and warmup.get("format_version", 1) >= 2:
            return scored, warmup
    if legacy:
        raise ValueError(f"{TASK} has no published legacy archive")
    raise ValueError(f"{TASK} needs two consecutive format 2 archive weeks for weekly replay")


def _check_download(*, path: Path, manifest: dict[str, Any]) -> None:
    byte_size = manifest["byte_size"]
    if byte_size is not None and path.stat().st_size != byte_size:
        raise ValueError(f"{path.name} has an unexpected byte count")
    with pq.ParquetFile(path) as parquet:
        if parquet.metadata.num_rows != manifest["row_count"]:
            raise ValueError(f"{path.name} has an unexpected row count")


def _download(*, client: httpx.Client, directory: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    week = date.fromisoformat(manifest["week_start"])
    content_hash = manifest["content_sha256"]
    if re.fullmatch(r"[a-f0-9]{64}", content_hash) is None:
        raise ValueError("archive catalog returned an invalid content ID")
    path = (directory / f"{week}-{content_hash}.parquet").resolve()
    try:
        _check_download(path=path, manifest=manifest)
    except (OSError, ValueError):
        with TemporaryDirectory(dir=directory) as temporary:
            partial = Path(temporary) / path.name
            with client.stream("GET", f"{ARCHIVES}/{content_hash}") as response:
                response.raise_for_status()
                with partial.open("wb") as target:
                    for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                        target.write(chunk)
            _check_download(path=partial, manifest=manifest)
            partial.replace(path)
    return {**manifest, "path": str(path)}


def download_dataset(*, base_url: str, directory: Path, legacy: bool) -> dict[str, Any]:
    """Cache the selected archives and return a reproducible dataset description."""
    with httpx.Client(base_url=base_url, timeout=60, trust_env=False) as client:
        response = client.get(ARCHIVES)
        response.raise_for_status()
        scored, warmup = _select_archives(manifests=response.json(), legacy=legacy)
        directory.mkdir(parents=True, exist_ok=True)
        return {
            "protocol": "legacy" if legacy else "weekly",
            "scored": _download(client=client, directory=directory, manifest=scored),
            "warmup": _download(client=client, directory=directory, manifest=warmup) if warmup else None,
        }


@click.group()
def main() -> None:
    """Download a dataset and evaluate a fresh English Wikipedia Revert Risk model."""


@main.command("download")
@click.option("--base-url", default="http://127.0.0.1:8000", envvar="EVERBENCH_URL", show_default=True)
@click.option("--directory", type=click.Path(path_type=Path, file_okay=False), required=True)
@click.option("--legacy", is_flag=True, help="Download one format 1 week for a legacy comparison.")
def download_command(*, base_url: str, directory: Path, legacy: bool) -> None:
    """Cache the archives and write dataset.json in the selected directory."""
    try:
        dataset = download_dataset(base_url=base_url, directory=directory, legacy=legacy)
        path = (directory / "dataset.json").resolve()
        path.write_text(json.dumps(dataset, indent=2) + "\n")
    except (httpx.HTTPError, OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(path)


@main.command("evaluate")
@click.option("--dataset", "dataset_path", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True)
@click.option(
    "--model", "model_path", type=click.Path(path_type=Path, exists=True, dir_okay=False), default=HERE / "model.py"
)
def evaluate_command(*, dataset_path: Path, model_path: Path) -> None:
    """Build a fresh model and evaluate it against the fixed dataset."""
    dataset = json.loads(dataset_path.read_text())
    scored, warmup = dataset["scored"], dataset["warmup"]
    model = runpy.run_path(str(model_path))["build_model"]()
    result = archive.replay_archive(
        task=load_task(path=HERE.parent / "task.py"),
        uploaded_model=model,
        path=Path(scored["path"]),
        warmup_path=Path(warmup["path"]) if warmup else None,
    )
    result.update(
        protocol=dataset["protocol"],
        scored_archive_id=scored["content_sha256"],
        warmup_archive_id=warmup["content_sha256"] if warmup else None,
        model_bytes=len(artifacts.dumps(model=model)),
    )
    click.echo(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
