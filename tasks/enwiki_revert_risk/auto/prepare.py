"""Download published English Wikipedia Revert Risk archives and replay them locally."""

from __future__ import annotations

import json
import re
import runpy
from datetime import date, datetime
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
ARCHIVE_ENDPOINT = f"/api/tasks/{TASK}/archives"
CACHE_DIRECTORY = Path.home() / ".cache" / "everbench" / TASK


def _check_download(*, path: Path, byte_size: int | None, row_count: int) -> None:
    if byte_size is not None and path.stat().st_size != byte_size:
        raise ValueError(f"{path.name} has an unexpected byte count")
    with pq.ParquetFile(path) as parquet:
        if parquet.metadata.num_rows != row_count:
            raise ValueError(f"{path.name} has an unexpected row count")


def download_data(*, base_url: str, directory: Path, week_start: date | None = None) -> dict[str, Any]:
    """Cache a published archive and return its identity and local path."""
    with httpx.Client(base_url=base_url, timeout=60, trust_env=False) as client:
        response = client.get(ARCHIVE_ENDPOINT)
        response.raise_for_status()
        manifests = response.json()
        if not manifests:
            raise ValueError(f"{TASK} has no published archives")

        manifest = (
            manifests[0]
            if week_start is None
            else next((entry for entry in manifests if entry["week_start"] == week_start.isoformat()), None)
        )
        if manifest is None:
            raise ValueError(f"{TASK} has no published archive for {week_start}")
        week_start = date.fromisoformat(manifest["week_start"])
        content_sha256 = manifest["content_sha256"]
        if re.fullmatch(r"[a-f0-9]{64}", content_sha256) is None:
            raise ValueError("archive catalog returned an invalid content ID")
        directory.mkdir(parents=True, exist_ok=True)
        path = (directory / f"{week_start}-{content_sha256}.parquet").resolve()
        byte_size = manifest["byte_size"]
        row_count = manifest["row_count"]
        if path.exists():
            try:
                _check_download(path=path, byte_size=byte_size, row_count=row_count)
            except (OSError, ValueError):
                path.unlink()
        if not path.exists():
            with TemporaryDirectory(dir=directory) as temporary:
                partial = Path(temporary) / path.name
                with client.stream("GET", f"{ARCHIVE_ENDPOINT}/{content_sha256}") as stream:
                    stream.raise_for_status()
                    with partial.open("wb") as target:
                        for chunk in stream.iter_bytes(chunk_size=1024 * 1024):
                            target.write(chunk)
                _check_download(path=partial, byte_size=byte_size, row_count=row_count)
                partial.replace(path)
    return {**manifest, "path": str(path)}


def evaluate(*, model: Any, archive_path: Path, warmup_path: Path | None = None) -> dict[str, Any]:
    """Run Everbench's delayed predict-then-learn replay on a fresh model."""
    task = load_task(path=HERE.parent / "task.py")
    return archive.replay_archive(task=task, uploaded_model=model, path=archive_path, warmup_path=warmup_path)


@click.group()
def main() -> None:
    """Download an archive and evaluate a model for English Wikipedia Revert Risk locally."""


@main.command("download")
@click.option("--base-url", default="http://127.0.0.1:8000", envvar="EVERBENCH_URL", show_default=True)
@click.option(
    "--directory", type=click.Path(path_type=Path, file_okay=False), default=CACHE_DIRECTORY, show_default=True
)
@click.option("--week-start", type=click.DateTime(formats=["%Y-%m-%d"]))
def download_command(*, base_url: str, directory: Path, week_start: datetime | None) -> None:
    """Cache a published archive and print its metadata as JSON."""
    try:
        download = download_data(
            base_url=base_url, directory=directory, week_start=week_start.date() if week_start else None
        )
    except (httpx.HTTPError, OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(json.dumps(download, indent=2))


@main.command("evaluate")
@click.option("--archive", "archive_path", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True)
@click.option("--warmup", "warmup_path", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option(
    "--model", "model_path", type=click.Path(path_type=Path, exists=True, dir_okay=False), default=HERE / "model.py"
)
def evaluate_command(*, archive_path: Path, warmup_path: Path | None, model_path: Path) -> None:
    """Print the progressive validation results for a fresh model."""
    model = runpy.run_path(str(model_path))["build_model"]()
    result = evaluate(model=model, archive_path=archive_path, warmup_path=warmup_path)
    result["model_bytes"] = len(artifacts.dumps(model=model))
    click.echo(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
