"""Download published Wiki LiftWing archives and replay them locally."""

from __future__ import annotations

import json
import os
import re
import runpy
import subprocess
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import click
import httpx
import pyarrow.parquet as pq

from everbench import archive, artifacts
from everbench.tasks import load_task

HERE = Path(__file__).resolve().parent
TASK = "wiki-liftwing"
ARCHIVE_ENDPOINT = f"/api/tasks/{TASK}/archives"
MODEL_ENDPOINT = f"/api/tasks/{TASK}/models"
MODEL_OWNER = "everbench-autoresearch"
CACHE_DIRECTORY = Path.home() / ".cache" / "everbench" / TASK


def _check_download(*, path: Path, byte_size: int | None, row_count: int) -> None:
    if byte_size is not None and path.stat().st_size != byte_size:
        raise ValueError(f"{path.name} has an unexpected byte count")
    with pq.ParquetFile(path) as parquet:
        if parquet.metadata.num_rows != row_count:
            raise ValueError(f"{path.name} has an unexpected row count")


def download_data(*, base_url: str, directory: Path, weeks: int = 1) -> list[dict[str, Any]]:
    """Download published weeks, newest first, and return their pinned paths."""
    if weeks < 1:
        raise ValueError("weeks must be positive")
    directory.mkdir(parents=True, exist_ok=True)
    downloads = []
    with httpx.Client(base_url=base_url, timeout=60, trust_env=False) as client:
        response = client.get(ARCHIVE_ENDPOINT)
        response.raise_for_status()
        manifests = response.json()
        if len(manifests) < weeks:
            raise ValueError(f"requested {weeks} published week(s), found {len(manifests)}")
        for manifest in manifests[:weeks]:
            week_start = date.fromisoformat(manifest["week_start"])
            content_sha256 = manifest["content_sha256"]
            if re.fullmatch(r"[a-f0-9]{64}", content_sha256) is None:
                raise ValueError("archive catalog returned an invalid content ID")
            path = directory / f"{week_start}-{content_sha256}.parquet"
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
            downloads.append({**manifest, "path": str(path.resolve())})
    return downloads


def evaluate(*, model: Any, archive_path: Path) -> dict[str, Any]:
    """Run Everbench's delayed predict-then-learn replay on a fresh model."""
    task = load_task(path=HERE.parent / "task.py")
    return archive.replay_archive(task=task, uploaded_model=model, path=archive_path)


@click.group()
def main() -> None:
    """Prepare data and evaluate a Wiki LiftWing model on the Beelink."""


@main.command("download")
@click.option("--base-url", default="http://127.0.0.1:8000", envvar="EVERBENCH_URL", show_default=True)
@click.option(
    "--directory", type=click.Path(path_type=Path, file_okay=False), default=CACHE_DIRECTORY, show_default=True
)
@click.option("--weeks", type=click.IntRange(min=1), default=1, show_default=True)
def download_command(*, base_url: str, directory: Path, weeks: int) -> None:
    """Cache archives and print their paths as JSON."""
    try:
        downloads = download_data(base_url=base_url, directory=directory, weeks=weeks)
    except (httpx.HTTPError, OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(json.dumps(downloads, indent=2))


@main.command("evaluate")
@click.option("--archive", "archive_path", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True)
@click.option(
    "--model", "model_path", type=click.Path(path_type=Path, exists=True, dir_okay=False), default=HERE / "model.py"
)
@click.option("--artifact", type=click.Path(path_type=Path, dir_okay=False))
def evaluate_command(*, archive_path: Path, model_path: Path, artifact: Path | None) -> None:
    """Print replay metrics and optionally export the trained model."""
    # Defining the model in __main__ makes its code travel with the pickle.
    model = runpy.run_path(str(model_path), run_name="__main__")["build_model"]()
    result = evaluate(model=model, archive_path=archive_path)
    result["model_bytes"] = len(payload := artifacts.dumps(model=model))
    if artifact is not None:
        artifact.write_bytes(payload)
    click.echo(json.dumps(result, indent=2, allow_nan=False))


def _model_id(*, commit: str) -> str:
    if re.fullmatch(r"[a-f0-9]{40}", commit) is None:
        raise click.BadParameter("use the full Git commit hash", param_hint="--commit")
    return f"wiki-ar-{commit[:16]}"


def _api_headers() -> dict[str, str]:
    if not (key := os.getenv("EVERBENCH_API_KEY")):
        raise click.ClickException("EVERBENCH_API_KEY is required for releases")
    return {"X-API-Key": key}


@main.command("publish")
@click.option("--base-url", default="http://127.0.0.1:8000", envvar="EVERBENCH_URL", show_default=True)
@click.option("--commit", required=True, help="Full Git commit hash for the winning model.")
@click.option("--artifact", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True)
def publish_command(*, base_url: str, commit: str, artifact: Path) -> None:
    """Upload a signed artifact and print the verified registration receipt."""
    model_id = _model_id(commit=commit)
    payload = artifact.read_bytes()
    try:
        repo = HERE.parents[2]
        model_file = (HERE / "model.py").relative_to(repo)
        model_source = subprocess.check_output(
            ["git", "show", f"{commit}:{model_file}"], cwd=repo, text=True, stderr=subprocess.PIPE
        )
        headers = {**_api_headers(), "X-Everbench-Artifact-Signature": artifacts.sign(payload=payload)}
        with httpx.Client(base_url=base_url, timeout=60, trust_env=False) as client:
            response = client.post(
                MODEL_ENDPOINT,
                headers=headers,
                files={"model": ("model.pkl", payload)},
                data={
                    "model_id": model_id,
                    "owner": MODEL_OWNER,
                    "class_definition": model_source,
                    "metadata": json.dumps({"commit": commit}),
                },
            )
            response.raise_for_status()
    except subprocess.CalledProcessError as error:
        raise click.ClickException(f"could not read model.py from {commit}") from error
    except httpx.HTTPStatusError as error:
        raise click.ClickException(f"upload failed ({error.response.status_code}): {error.response.text}") from error
    except (httpx.RequestError, RuntimeError) as error:
        raise click.ClickException(str(error)) from error
    receipt = response.json()
    if (
        receipt.get("model_id") != model_id
        or receipt.get("owner") != MODEL_OWNER
        or receipt.get("active") is not True
        or receipt.get("sha256") != artifacts.sha256(payload=payload)
    ):
        raise click.ClickException("upload did not return the expected active model")
    click.echo(json.dumps(receipt, indent=2))


@main.command("retire")
@click.option("--base-url", default="http://127.0.0.1:8000", envvar="EVERBENCH_URL", show_default=True)
@click.option("--commit", required=True, help="Full Git commit hash of the previous autoresearch model.")
def retire_command(*, base_url: str, commit: str) -> None:
    """Remove a previous autoresearch model after publishing its successor."""
    model_id = _model_id(commit=commit)
    try:
        with httpx.Client(base_url=base_url, timeout=60, trust_env=False) as client:
            response = client.delete(f"{MODEL_ENDPOINT}/{model_id}", headers=_api_headers())
            if response.status_code != 404 or response.json().get("error") != "no model with that ID":
                response.raise_for_status()
    except httpx.HTTPError as error:
        raise click.ClickException(str(error)) from error
    click.echo(json.dumps({"model_id": model_id, "retired": True}))


if __name__ == "__main__":
    main()
