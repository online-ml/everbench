from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from flask.testing import FlaskClient
from river import metrics

from everbench import api, archive_store, reporting, weekly
from everbench.metrics import MetricTracker, metric_definition
from everbench.tasks import load_task


@pytest.fixture
def client(*, monkeypatch: pytest.MonkeyPatch) -> Iterator[FlaskClient]:
    monkeypatch.setattr(api, "_session", lambda: SimpleNamespace())
    monkeypatch.setattr(reporting, "worker_health", lambda session: [])
    monkeypatch.setattr(reporting, "task_stats", lambda session, task_name: {"events": 0, "labels": 0})
    monkeypatch.setattr(reporting, "task_names", lambda session: ["dummy"])
    monkeypatch.setattr(archive_store, "task_archives", lambda session, task_name: [])
    monkeypatch.setattr(weekly, "leaderboard", lambda **kwargs: {"rows": [], "metric_name": "Accuracy"})
    with api.create_app().test_client() as test_client:
        yield test_client


def test_dashboard_lists_known_tasks(*, client: FlaskClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_weekly_query(**kwargs):
        pytest.fail("The task index must not query weekly scores")

    monkeypatch.setattr(reporting, "task_names", lambda session: ["dummy", "enwiki-revert-risk"])
    monkeypatch.setattr(weekly, "leaderboard", unexpected_weekly_query)
    response = client.get("/")

    assert response.status_code == 200
    assert 'href="/tasks/dummy"' in response.text
    assert 'href="/tasks/enwiki-revert-risk">English Wikipedia Revert Risk</a>' in response.text
    assert "Weekly leaderboard" not in response.text


@pytest.mark.parametrize(
    ("task_name", "metric_name", "bigger_is_better"),
    [("enwiki-revert-risk", "ROCAUC", True), ("dummy", "LogLoss", False)],
)
def test_task_page_renders_configured_weekly_metric(
    *, client: FlaskClient, monkeypatch: pytest.MonkeyPatch, task_name: str, metric_name: str, bigger_is_better: bool
) -> None:
    missing, prior, current = date(2026, 12, 21), date(2026, 12, 28), date(2027, 1, 4)
    task_directory = task_name.replace("-", "_")
    task = load_task(path=f"tasks/{task_directory}/task.py")
    if task_name == "dummy":
        task = replace(task, METRICS=(metrics.LogLoss(),), WEEKLY_LEADERBOARD_METRIC=metric_name)
    monkeypatch.setattr(api, "load_task_named", lambda *, task_name: task)

    def weekly_scores(*, session, task, now, live_scores):
        assert task.TASK_NAME == task_name
        return {
            "metric_name": metric_name,
            "bigger_is_better": bigger_is_better,
            "weeks": [current, prior, missing],
            "year_spans": [(2027, 1), (2026, 2)],
            "current_week": current,
            "pending_weeks": {current},
            "ranking_week": prior,
            "live_weeks": {current},
            "rows": [
                {
                    "model_id": "test-editor",
                    "active": True,
                    "created_at": datetime(2026, 12, 13, tzinfo=UTC),
                    "missing": {missing: "Legacy archive"},
                    "scores": {
                        prior: {"value": 0.8532, "observations": 128},
                        current: {"value": 0.812, "observations": 48, "provisional": True},
                    },
                },
                {
                    "model_id": "api-reference",
                    "active": True,
                    "recorded": True,
                    "created_at": datetime(2026, 12, 13, tzinfo=UTC),
                    "missing": {current: "Labels pending", missing: "Legacy archive"},
                    "scores": {prior: {"value": 0.815, "observations": 120, "targets": 128}},
                },
            ],
        }

    monkeypatch.setattr(weekly, "leaderboard", weekly_scores)
    response = client.get(f"/tasks/{task_name}")

    assert response.status_code == 200
    assert f"{metric_name} by ISO week (UTC). Italic weeks are still receiving labels." in response.text
    assert "Weekly leaderboard" in response.text
    assert "Live leaderboard" not in response.text
    direction = "descending" if bigger_is_better else "ascending"
    assert f'aria-sort="{direction}"' in response.text
    assert response.text.count('<th scope="colgroup" colspan="1">2027</th>') == 1
    assert response.text.count('<th scope="colgroup" colspan="2">2026</th>') == 1
    assert '<time datetime="2027-01-04" title="Week of 2027-01-04 UTC">W01</time>' in response.text
    assert '<time datetime="2026-12-28" title="Week of 2026-12-28 UTC">W53</time>' in response.text
    assert f'hx-get="/tasks/{task_name}/leaderboard"' in response.text
    assert "W01</time> <small>Live</small>" in response.text
    assert '<td class="week-in-progress" title="48 scored observations (provisional)">0.812</td>' in response.text
    fragment = client.get(f"/tasks/{task_name}/leaderboard")
    assert fragment.headers["Cache-Control"] == "no-store"
    assert '<td class="week-in-progress" title="48 scored observations (provisional)">0.812</td>' in fragment.text
    assert f'data-model-dialog-url="/tasks/{task_name}/models/test-editor/detail"' in response.text
    assert 'data-model-dialog-heading="api-reference"' in response.text
    assert "Recorded API predictions" not in response.text
    assert "120 of 128 labeled edits scored" in response.text
    assert "93.8% coverage" in response.text
    assert '<td title="128 scored observations">0.853</td>' in response.text
    assert 'aria-label="Legacy archive"' in response.text
    assert 'aria-label="Labels pending"' in response.text


def test_old_wiki_slug_resolves_to_new_task(*, client: FlaskClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def archives(*, session, task_name):
        assert task_name == "enwiki-revert-risk"
        return []

    monkeypatch.setattr(archive_store, "task_archives", archives)
    response = client.get("/api/tasks/wiki-liftwing/archives")

    assert response.status_code == 200
    assert response.json == []
    dashboard = client.get("/tasks/wiki-liftwing")
    assert dashboard.status_code == 200
    assert "English Wikipedia Revert Risk" in dashboard.text


def test_task_dashboard_loads_refresh_behavior_and_configured_metrics(*, client: FlaskClient) -> None:
    response = client.get("/tasks/dummy")

    assert response.status_code == 200
    assert 'hx-trigger="every 5s"' in response.text
    assert 'src="/static/task.js"' in response.text
    assert "No weekly Accuracy scores yet." in response.text
    assert "No archives are available for this task." in response.text


def test_task_archive_uses_iso_week_in_label_and_download(
    *, client: FlaskClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "events-abc123.parquet"
    path.write_bytes(b"a" * 2048)
    manifest = SimpleNamespace(
        path=str(path),
        event_date=date(2019, 12, 30),
        content_sha256="abc123def456789",
        row_count=42,
        byte_size=2048,
        format_version=2,
    )
    monkeypatch.setattr(archive_store, "task_archives", lambda **kwargs: [manifest])
    monkeypatch.setattr(archive_store, "task_archive", lambda **kwargs: manifest)

    response = client.get("/tasks/dummy")

    assert response.status_code == 200
    assert 'href="#archives">download past data</a>' in response.text
    assert 'href="/api/tasks/dummy/archives/abc123def456789"' in response.text
    assert '<time datetime="2019-12-30" title="Week of 2019-12-30 UTC">2020-W01</time>' in response.text
    assert "42 records · 2 KB" in response.text
    assert str(path) not in response.text

    download = client.get("/api/tasks/dummy/archives/abc123def456789")
    assert download.status_code == 200
    assert download.headers["Content-Disposition"] == "attachment; filename=dummy-2020-W01-abc123def456.parquet"
    assert download.data == path.read_bytes()

    catalog = client.get("/api/tasks/dummy/archives")
    assert catalog.status_code == 200
    assert catalog.json == [
        {
            "week_start": "2019-12-30",
            "content_sha256": "abc123def456789",
            "row_count": 42,
            "byte_size": 2048,
            "format_version": 2,
        }
    ]


def test_task_panel_is_not_cached(*, client: FlaskClient) -> None:
    response = client.get("/tasks/dummy/panel")

    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    assert 'id="task-panel"' in response.text
    assert "Live leaderboard" not in response.text


def test_wiki_metrics_match_saved_configuration() -> None:
    task = load_task(path="tasks/enwiki_revert_risk/task.py")
    saved = MetricTracker.fresh(
        problem_type=task.PROBLEM_TYPE,
        prototypes=(metrics.Accuracy(), metrics.F1(), metrics.ROCAUC(), metrics.LogLoss()),
    )
    MetricTracker.restore(
        definition=metric_definition(problem_type=task.PROBLEM_TYPE, prototypes=task.METRICS), payload=saved.payload()
    )


def test_unknown_task_panel_is_not_found(*, client: FlaskClient) -> None:
    response = client.get("/tasks/unknown/panel")

    assert response.status_code == 404


def test_status_requires_an_api_key(*, client: FlaskClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EVERBENCH_API_KEY", raising=False)

    response = client.get("/api/status")

    assert response.status_code == 503
    assert response.get_json() == {"error": "EVERBENCH_API_KEY is not configured"}
