"""Flask control plane and operational-health endpoints."""

from __future__ import annotations

import json
import math
import os
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from functools import lru_cache, wraps
from hmac import compare_digest
from importlib.metadata import distributions
from pathlib import Path
from typing import Any

from flask import (
    Flask,
    Response,
    abort,
    current_app,
    g,
    jsonify,
    make_response,
    render_template,
    request,
    send_file,
    stream_with_context,
)
from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker
from werkzeug.http import dump_options_header

from everbench import archive, archive_store, artifacts, event_store, model_store, reporting, weekly
from everbench.config import CONFIG, RuntimeConfig
from everbench.db import make_session_factory
from everbench.metrics import metric_definition
from everbench.models import PickledModel, validate_model
from everbench.records import LabelledExample
from everbench.tasks import TaskDefinition, canonical_task_name, load_task, load_task_named, task_paths


def format_duration(seconds: float) -> str:  # noqa: PLR0917 -- external positional protocol
    """Format a short, stable human duration for operational UI messages."""
    seconds = max(0, round(seconds))
    for unit, unit_seconds in (("d", 86_400), ("h", 3_600), ("m", 60)):
        if seconds >= unit_seconds:
            return f"{seconds // unit_seconds}{unit}"
    return f"{seconds}s"


def format_time_until(value: datetime) -> str:  # noqa: PLR0917 -- external positional protocol
    return f"in {format_duration((value - datetime.now(UTC)).total_seconds())}"


def format_time_since(value: datetime) -> str:  # noqa: PLR0917 -- external positional protocol
    return f"{format_duration((datetime.now(UTC) - value).total_seconds())} ago"


def archive_download_name(*, task_name: str, manifest: Any) -> str:
    return f"{task_name}-{manifest.event_date.isoformat()}-{manifest.content_sha256[:12]}.parquet"


@lru_cache
def sessions() -> sessionmaker[Session]:
    return make_session_factory()


def _session() -> Session:
    if "db_session" not in g:
        factory = current_app.extensions.get("everbench_sessions") or sessions()
        g.db_session = factory()
    return g.db_session


def _close_session(_: BaseException | None = None) -> None:  # noqa: PLR0917 -- external positional protocol
    session = g.pop("db_session", None)
    if session is not None:
        session.close()


def require_api_key(view: Callable) -> Callable:  # noqa: PLR0917 -- external positional protocol
    @wraps(view)
    def wrapped(*args, **kwargs):
        expected = os.getenv("EVERBENCH_API_KEY")
        if not expected:
            return jsonify(error="EVERBENCH_API_KEY is not configured"), 503
        if not compare_digest(request.headers.get("X-API-Key", ""), expected):
            return jsonify(error="invalid API key"), 401
        return view(*args, **kwargs)

    return wrapped


def registration_response(*, registration) -> dict[str, Any]:
    return {
        "task_name": registration.task_name,
        "model_id": registration.model_id,
        "owner": registration.owner,
        "artifact_id": registration.artifact_id,
        "active": registration.active,
        "start_sequence": registration.start_sequence,
        "created_at": registration.created_at.isoformat(),
    }


def archive_bytes(*, manifest) -> bytes:
    try:
        return archive.read_archive(location=manifest.path)
    except (FileNotFoundError, OSError, ValueError):
        abort(404)


def multipart_json(*, name: str, default: dict[str, Any] | None = None) -> dict[str, Any] | None:
    value = request.form.get(name)
    if value is None:
        return default
    try:
        parsed = json.loads(value)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def validation_examples(*, session: Session, task_name: str) -> list[LabelledExample]:
    """Prefer fresh SQLite labels; archives make a durable fallback."""
    examples = event_store.latest_labelled_examples(session=session, task_name=task_name, limit=5)
    if len(examples) < 5:
        examples = (
            archive.latest_labelled_examples(
                manifests=archive_store.task_archives(session=session, task_name=task_name), limit=5 - len(examples)
            )
            + examples
        )
    return examples


def task_or_404(*, task_name: str):
    try:
        return load_task_named(task_name=task_name)
    except LookupError:
        abort(404, description=f"task definition not found: {task_name}")


def task_source_url(*, task) -> str:
    """Link a checked-in task definition to its canonical GitHub source."""
    task_path = Path(task.__file__).resolve()
    tasks_root = next((parent for parent in task_path.parents if parent.name == "tasks"), None)
    if tasks_root is None:
        raise ValueError(f"task definition is not inside a tasks directory: {task_path}")
    relative_path = (Path("tasks") / task_path.relative_to(tasks_root)).as_posix()
    return f"https://github.com/online-ml/everbench/blob/main/{relative_path}"


MEDALS = (
    {"emoji": "🥇", "label": "gold medal"},
    {"emoji": "🥈", "label": "silver medal"},
    {"emoji": "🥉", "label": "bronze medal"},
)


def leaderboard_view(
    *, rows: list[dict[str, Any]], configured_metrics: tuple[Any, ...], primary_metric: str | None = None
) -> dict[str, Any]:
    """Add metric placements and apply the task's natural default ordering."""
    metrics = [
        {
            "name": type(metric).__name__,
            "bigger_is_better": bool(metric.bigger_is_better),
        }
        for metric in configured_metrics
    ]
    if primary_metric is not None:
        metrics.sort(key=lambda metric: metric["name"] != primary_metric)
    cutoff = datetime.now(UTC) - timedelta(days=3)

    def is_recent(*, row: dict[str, Any]) -> bool:
        created_at = row.get("created_at")
        if not isinstance(created_at, datetime):
            return False
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=UTC)
        return created_at > cutoff

    leaderboard = [{**row, "metric_medals": {}} for row in rows if not is_recent(row=row)]
    recent_leaderboard = [{**row, "metric_medals": {}} for row in rows if is_recent(row=row)]

    for metric in metrics:
        scores = []
        for index, row in enumerate(leaderboard):
            value = row["metrics"].get(metric["name"])
            if value is None:
                continue
            try:
                score = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(score):
                scores.append((index, score))

        scores.sort(key=lambda item: item[1], reverse=metric["bigger_is_better"])
        previous_score = None
        rank = 0
        for position, (index, score) in enumerate(scores):
            if previous_score is None or score != previous_score:
                rank = position
                previous_score = score
            if rank >= len(MEDALS):
                break
            leaderboard[index]["metric_medals"][metric["name"]] = MEDALS[rank]

    first_metric = metrics[0]

    def first_metric_sort_key(row: dict[str, Any]) -> tuple[bool, float]:  # noqa: PLR0917 -- external positional protocol
        value = row["metrics"].get(first_metric["name"])
        try:
            score = float(value)
        except (TypeError, ValueError):
            return True, 0
        if not math.isfinite(score):
            return True, 0
        return False, -score if first_metric["bigger_is_better"] else score

    leaderboard.sort(key=first_metric_sort_key)
    recent_leaderboard.sort(key=first_metric_sort_key)
    return {
        "leaderboard": leaderboard,
        "recent_leaderboard": recent_leaderboard,
        "leaderboard_metrics": metrics,
    }


def task_snapshot(*, session: Session, task: TaskDefinition) -> dict[str, Any]:
    task_name = task.TASK_NAME
    heartbeats = [
        heartbeat for heartbeat in reporting.worker_health(session=session) if heartbeat.task_name == task_name
    ]
    runtime = next((heartbeat for heartbeat in heartbeats if heartbeat.role == "task-runtime"), None)
    hot_store: dict[str, int] | None = None
    if runtime and runtime.detail:
        try:
            detail = json.loads(runtime.detail)
            candidate = detail.get("hot_store") if isinstance(detail, dict) else None
            hot_store = candidate if isinstance(candidate, dict) else None
        except ValueError:
            hot_store = None
    leaderboard = leaderboard_view(
        rows=reporting.task_leaderboard(session=session, task_name=task_name),
        configured_metrics=task.METRICS,
        primary_metric=task.LEADERBOARD_PRIMARY_METRIC,
    )
    return {
        "stats": reporting.task_stats(session=session, task_name=task_name),
        **leaderboard,
        "hot_store": hot_store,
    }


def create_app(*, config: RuntimeConfig | None = None, session_factory: sessionmaker[Session] | None = None) -> Flask:
    runtime_config = config or CONFIG
    app = Flask(__name__)
    app.extensions["everbench_sessions"] = session_factory or sessions()
    app.teardown_appcontext(_close_session)

    def format_number(value: int) -> str:  # noqa: PLR0917 -- external positional protocol
        return f"{int(value):,}"

    def format_file_size(value: int | str | None) -> str:  # noqa: PLR0917 -- external positional protocol
        try:
            size = float(value if isinstance(value, int) else archive.archive_size(location=value or ""))
        except OSError:
            return "unavailable"
        for unit in ("B", "KB", "MB", "GB", "TB"):
            if size < 1024 or unit == "TB":
                return f"{size:,.0f} {unit}"
            size /= 1024
        raise AssertionError("unreachable")

    app.add_template_filter(format_number, "number")
    app.add_template_filter(format_file_size, "file_size")
    app.add_template_filter(format_time_since, "time_since")
    app.add_template_filter(format_time_until, "time_until")
    app.add_template_global(archive_download_name)

    @app.url_value_preprocessor
    def resolve_task_alias(_endpoint: str | None, values: dict[str, Any] | None) -> None:  # noqa: PLR0917 -- Flask callback
        if values and (task_name := values.get("task_name")) is not None:
            values["task_name"] = canonical_task_name(task_name=task_name)

    @app.get("/")
    def dashboard() -> str:
        session = _session()
        tasks = reporting.task_names(session=session)
        now = datetime.now(UTC)
        definitions = (load_task(path=path) for path in task_paths(directory="tasks"))
        boards = {
            task.TASK_NAME: {
                "title": task.display_name,
                **weekly.leaderboard(session=session, task=task, now=now),
            }
            for task in definitions
            if task.TASK_NAME in tasks
        }
        remaining = [task_name for task_name in tasks if task_name not in boards]
        return render_template("tasks.html", tasks=remaining, weekly_boards=boards)

    @app.get("/api")
    def api_documentation() -> str:
        return render_template("api.html")

    @app.get("/tasks/<task_name>")
    def task_dashboard(*, task_name: str) -> str:
        task = task_or_404(task_name=task_name)
        snapshot = task_snapshot(session=_session(), task=task)
        return render_template(
            "task.html",
            task_name=task_name,
            task_title=task.display_name,
            task_type=task.PROBLEM_TYPE,
            task_source_url=task_source_url(task=task),
            task_description=task.DESCRIPTION_HTML,
            archives=archive_store.task_archives(session=_session(), task_name=task_name),
            **snapshot,
        )

    @app.get("/tasks/<task_name>/panel")
    def task_panel(*, task_name: str) -> Response:
        """HTML fragment polled by HTMX on the task dashboard."""
        task = task_or_404(task_name=task_name)
        response = make_response(
            render_template("_task_panel.html", task_name=task_name, **task_snapshot(session=_session(), task=task))
        )
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/tasks/<task_name>/models/<model_id>/detail")
    def model_detail(*, task_name: str, model_id: str) -> str:
        detail = reporting.model_detail(session=_session(), task_name=task_name, model_id=model_id)
        if detail is None:
            abort(404)
        return render_template("_model_detail.html", model=detail)

    @app.get("/api/tasks/<task_name>/archives")
    def list_archives(*, task_name: str) -> Response:
        task_or_404(task_name=task_name)
        return jsonify(
            [
                {
                    "week_start": manifest.event_date.isoformat(),
                    "content_sha256": manifest.content_sha256,
                    "row_count": manifest.row_count,
                    "byte_size": manifest.byte_size,
                    "format_version": manifest.format_version,
                }
                for manifest in archive_store.task_archives(session=_session(), task_name=task_name)
            ]
        )

    @app.get("/api/tasks/<task_name>/archives/<content_sha256>")
    def download_archive(*, task_name: str, content_sha256: str) -> Response:
        manifest = archive_store.task_archive(session=_session(), task_name=task_name, content_sha256=content_sha256)
        if manifest is None:
            abort(404)
        filename = archive_download_name(task_name=task_name, manifest=manifest)
        if not manifest.path.startswith("s3://"):
            return send_file(manifest.path, as_attachment=True, download_name=filename)
        response = Response(
            stream_with_context(archive.stream_archive(location=manifest.path)), mimetype="application/octet-stream"
        )
        if manifest.byte_size is not None:
            response.content_length = manifest.byte_size
        response.headers["Content-Disposition"] = dump_options_header("attachment", {"filename": filename})
        return response

    @app.get("/api/health")
    def health() -> Response:
        _session().execute(text("SELECT 1"))
        return jsonify(status="ok")

    @app.get("/api/status")
    @require_api_key
    def status() -> Response:
        now = datetime.now(UTC)
        return jsonify(
            [
                {
                    "worker_id": heartbeat.worker_id,
                    "task_name": heartbeat.task_name,
                    "role": heartbeat.role,
                    "status": heartbeat.status,
                    "last_seen_at": heartbeat.last_seen_at.isoformat(),
                    "stale": (now - heartbeat.last_seen_at).total_seconds() > runtime_config.heartbeat_seconds * 2,
                }
                for heartbeat in reporting.worker_health(session=_session())
            ]
        )

    @app.get("/api/environment")
    @require_api_key
    def environment() -> Response:
        packages = sorted(
            (
                {"name": distribution.metadata["Name"] or distribution.name, "version": distribution.version}
                for distribution in distributions()
            ),
            key=lambda package: package["name"].lower(),
        )
        return jsonify(python=sys.version, packages=packages)

    @app.post("/api/tasks/<task_name>/models")
    @require_api_key
    def upload_model(*, task_name: str) -> Response | tuple[Response, int]:
        """Validate and register one signed model artifact."""
        task = task_or_404(task_name=task_name)
        uploaded = request.files.get("model")
        model_id = request.form.get("model_id", "")
        owner = request.form.get("owner", "")
        class_definition = request.form.get("class_definition", "")
        metadata = multipart_json(name="metadata", default={})
        if uploaded is None:
            return jsonify(error="multipart form field 'model' is required"), 400
        if not model_id.strip() or not owner.strip():
            return jsonify(error="model_id and owner are required form fields"), 400
        if not class_definition.strip():
            return jsonify(error="class_definition is required so the dashboard can show the model implementation"), 400
        if len(class_definition.encode()) > runtime_config.max_class_definition_bytes:
            return jsonify(
                error=f"class_definition must be at most {runtime_config.max_class_definition_bytes} bytes"
            ), 413
        if metadata is None:
            return jsonify(error="metadata must be a JSON object"), 400
        payload = uploaded.read(runtime_config.max_model_bytes + 1)
        signature = request.headers.get("X-Everbench-Artifact-Signature", "")
        if not payload or len(payload) > runtime_config.max_model_bytes:
            return jsonify(error=f"model must be between 1 and {runtime_config.max_model_bytes} bytes"), 413
        try:
            is_trusted = artifacts.verify(payload=payload, signature=signature)
        except RuntimeError as error:
            return jsonify(error=str(error)), 503
        if not is_trusted:
            return jsonify(error="invalid model signature"), 400
        session = _session()
        examples = validation_examples(session=session, task_name=task_name)
        try:
            candidate = PickledModel(model_id="validation", model=artifacts.loads(payload=payload, signature=signature))
            replayable = metadata.get("replayable", True)
            if not isinstance(replayable, bool):
                raise ValueError("replayable must be a boolean")
            replayable = replayable and getattr(candidate.model, "replayable", True) is not False
            example_count = validate_model(task=task, candidate=candidate, examples=examples)
            class_name = type(candidate.model).__name__
        except Exception as error:
            return jsonify(error=f"model validation failed: {error}"), 422
        try:
            metadata = {
                **metadata,
                "class_definition": class_definition,
                "class_name": class_name,
                "replayable": replayable,
            }
            artifact_record = model_store.store_artifact(
                session=session, payload=payload, signature=signature, metadata=metadata
            )
            definition = metric_definition(problem_type=task.PROBLEM_TYPE, prototypes=task.METRICS)
            model_store.record_artifact_validation(
                artifact_record=artifact_record, task_name=task_name, definition=definition, examples=example_count
            )
            model_store.lock_model_registrations(session=session, task_name=task_name)
            existing = model_store.model_registration(session=session, task_name=task_name, model_id=model_id.strip())
            if (existing is None or not existing.active) and model_store.active_model_count(
                session=session, task_name=task_name
            ) >= runtime_config.max_active_models_per_task:
                raise ValueError(f"a task may have at most {runtime_config.max_active_models_per_task} active models")
            registration, created = model_store.register_model(
                session=session,
                task_name=task_name,
                model_id=model_id.strip(),
                owner=owner.strip(),
                artifact_id=artifact_record.artifact_id,
            )
            session.commit()
        except ValueError as error:
            session.rollback()
            return jsonify(error=str(error)), 409
        except Exception:
            session.rollback()
            raise
        response = registration_response(registration=registration)
        response["created"] = created
        response["validation_examples"] = example_count
        response["sha256"] = artifact_record.sha256
        return jsonify(response), 201 if created else 200

    @app.delete("/api/tasks/<task_name>/models/<model_id>")
    @require_api_key
    def remove_model(*, task_name: str, model_id: str) -> Response | tuple[Response, int]:
        session = _session()
        if not model_store.delete_model(session=session, task_name=task_name, model_id=model_id):
            return jsonify(error="no model with that ID"), 404
        session.commit()
        return jsonify(task_name=task_name, model_id=model_id, deleted=True)

    @app.post("/api/tasks/<task_name>/backtest")
    @require_api_key
    def backtest_model(*, task_name: str) -> Response | tuple[Response, int]:
        """Run an uploaded signed model without registering or persisting it."""
        task = task_or_404(task_name=task_name)
        uploaded = request.files.get("model")
        archive_sha256 = request.form.get("archive_sha256")
        warmup_sha256 = request.form.get("warmup_archive_sha256")
        if uploaded is None:
            return jsonify(error="multipart form field 'model' is required"), 400
        if not isinstance(archive_sha256, str) or not archive_sha256:
            return jsonify(error="archive_sha256 is required"), 400
        payload = uploaded.read(runtime_config.max_model_bytes + 1)
        signature = request.headers.get("X-Everbench-Artifact-Signature", "")
        if not payload or len(payload) > runtime_config.max_model_bytes:
            return jsonify(error=f"model must be between 1 and {runtime_config.max_model_bytes} bytes"), 413
        try:
            is_trusted = artifacts.verify(payload=payload, signature=signature)
        except RuntimeError as error:
            return jsonify(error=str(error)), 503
        if not is_trusted:
            return jsonify(error="invalid model signature"), 400
        session = _session()
        manifest = archive_store.task_archive(session=session, task_name=task_name, content_sha256=archive_sha256)
        if manifest is None:
            return jsonify(error="archive not found"), 404
        warmup_manifest = None
        if warmup_sha256 is not None:
            warmup_manifest = archive_store.task_archive(
                session=session, task_name=task_name, content_sha256=warmup_sha256
            )
            if warmup_manifest is None:
                return jsonify(error="warm-up archive not found"), 404
            if warmup_manifest.event_date != manifest.event_date - timedelta(weeks=1):
                return jsonify(error="warm-up archive must be the immediately preceding UTC week"), 400
            if min(manifest.format_version, warmup_manifest.format_version) < 2:
                return jsonify(error="warm-up requires archives with recorded availability order"), 400
        manifests = [manifest] if warmup_manifest is None else [manifest, warmup_manifest]
        try:
            archive_bytes_count = sum(
                entry.byte_size if entry.byte_size is not None else archive.archive_size(location=entry.path)
                for entry in manifests
            )
        except OSError:
            return jsonify(error="archive is unavailable"), 404
        if sum(entry.row_count for entry in manifests) > runtime_config.max_backtest_rows:
            return jsonify(error=f"archive exceeds the {runtime_config.max_backtest_rows:,}-row backtest limit"), 413
        if archive_bytes_count > runtime_config.max_backtest_bytes:
            return jsonify(error=f"archive exceeds the {runtime_config.max_backtest_bytes:,}-byte backtest limit"), 413
        data = archive_bytes(manifest=manifest)
        warmup_data = archive_bytes(manifest=warmup_manifest) if warmup_manifest is not None else None
        try:
            result = archive.replay_archive(
                task=task,
                uploaded_model=artifacts.loads(payload=payload, signature=signature),
                path=data,
                warmup_path=warmup_data,
            )
        except Exception as error:
            return jsonify(error=f"backtest failed: {error}"), 422
        if warmup_sha256 is not None:
            result["warmup_archive_sha256"] = warmup_sha256
        return jsonify(archive_sha256=manifest.content_sha256, **result)

    return app


app = create_app()
