from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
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
    monkeypatch.setattr(reporting, "task_leaderboard", lambda session, task_name: [])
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

    def weekly_scores(*, session, task, now):
        assert task.TASK_NAME == task_name
        return {
            "metric_name": metric_name,
            "bigger_is_better": bigger_is_better,
            "weeks": [current, prior, missing],
            "year_spans": [(2027, 1), (2026, 2)],
            "current_week": current,
            "pending_weeks": {current},
            "ranking_week": prior,
            "rows": [
                {
                    "model_id": "test-editor",
                    "created_at": datetime(2026, 12, 13, tzinfo=UTC),
                    "scores": {
                        prior: {"value": 0.8532, "observations": 128},
                        current: {"value": 0.812, "observations": 48},
                    },
                }
            ],
        }

    monkeypatch.setattr(weekly, "leaderboard", weekly_scores)
    response = client.get(f"/tasks/{task_name}")

    assert response.status_code == 200
    assert f"{metric_name} by ISO week (UTC). Italic weeks are still receiving labels." in response.text
    assert response.text.index("Weekly leaderboard") < response.text.index("Live leaderboard")
    direction = "descending" if bigger_is_better else "ascending"
    assert f'aria-sort="{direction}"' in response.text
    assert response.text.count('<th scope="colgroup" colspan="1">2027</th>') == 1
    assert response.text.count('<th scope="colgroup" colspan="2">2026</th>') == 1
    assert '<time datetime="2027-01-04" title="Week of 2027-01-04 UTC">W1</time>' in response.text
    assert '<time datetime="2026-12-28" title="Week of 2026-12-28 UTC">W53</time>' in response.text
    assert '<td class="week-in-progress" title="48 scored observations">0.812</td>' in response.text
    assert "test-editor" in response.text
    assert '<td title="128 scored observations">0.853</td>' in response.text
    assert 'aria-label="Score unavailable"' in response.text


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


def test_task_dashboard_identifies_archive_downloads_by_filename(
    *, client: FlaskClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = "s3://everbench/task=dummy/week=2026-08-31/events-abc123.parquet"
    monkeypatch.setattr(
        archive_store,
        "task_archives",
        lambda session, task_name: [
            SimpleNamespace(
                path=path,
                event_date=date(2026, 8, 31),
                content_sha256="abc123def456789",
                row_count=42,
                byte_size=2048,
                format_version=2,
            )
        ],
    )

    response = client.get("/tasks/dummy")

    assert response.status_code == 200
    assert 'href="#archives">download past data</a>' in response.text
    assert 'href="/api/tasks/dummy/archives/abc123def456789"' in response.text
    assert "week of 2026-08-31 ·" in response.text
    assert ">dummy-2026-08-31-abc123def456.parquet</a> · 42 records · 2 KB" in response.text
    assert path not in response.text

    catalog = client.get("/api/tasks/dummy/archives")
    assert catalog.status_code == 200
    assert catalog.json == [
        {
            "week_start": "2026-08-31",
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


def test_leaderboard_medals_and_default_metric_order(*, client: FlaskClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def row(*, model_id: str, accuracy: float | None, log_loss: float) -> dict:
        return {
            "model_id": model_id,
            "owner": "test",
            "active": True,
            "failure_count": 0,
            "last_error": None,
            "failed_at": None,
            "disabled_until": None,
            "error_count": 0,
            "skipped": 0,
            "created_at": None,
            "predictions": 10,
            "labels": 10,
            "metrics": {"Accuracy": accuracy, "LogLoss": log_loss},
            "model_bytes": 100,
        }

    monkeypatch.setattr(
        reporting,
        "task_leaderboard",
        lambda session, task_name: [
            row(model_id="alpha", accuracy=0.8, log_loss=0.1),
            row(model_id="beta", accuracy=0.9, log_loss=0.3),
            row(model_id="gamma", accuracy=0.7, log_loss=0.2),
            row(model_id="unscored", accuracy=None, log_loss=0.05),
        ],
    )

    response = client.get("/tasks/dummy/panel")

    assert response.status_code == 200
    assert response.text.index('data-model-dialog-heading="beta"') < response.text.index(
        'data-model-dialog-heading="alpha"'
    )
    assert response.text.index('data-model-dialog-heading="gamma"') < response.text.index(
        'data-model-dialog-heading="unscored"'
    )
    assert 'data-sort-default-direction="descending">Accuracy</button>' in response.text
    assert '<span class="metric-medal" role="img" aria-label="gold medal">🥇</span> 0.900' in response.text
    assert '<span class="metric-medal" role="img" aria-label="silver medal">🥈</span> 0.800' in response.text
    assert '<span class="metric-medal" role="img" aria-label="bronze medal">🥉</span> 0.700' in response.text
    assert '<span class="metric-medal" role="img" aria-label="gold medal">🥇</span> 0.050' in response.text
    assert (
        'data-tooltip="No finite score yet because this metric needs more suitable labels." '
        'aria-label="No finite score yet because this metric needs more suitable labels.">Ø' in response.text
    )


def test_lower_is_better_first_metric_sorts_ascending() -> None:
    view = api.leaderboard_view(
        rows=[
            {"model_id": "high", "metrics": {"LogLoss": 0.8}},
            {"model_id": "missing", "metrics": {}},
            {"model_id": "low", "metrics": {"LogLoss": 0.2}},
        ],
        configured_metrics=(metrics.LogLoss(),),
    )

    assert [row["model_id"] for row in view["leaderboard"]] == ["low", "high", "missing"]
    assert view["leaderboard_metrics"] == [{"name": "LogLoss", "bigger_is_better": False}]


def test_wiki_primary_metric_sorts_without_changing_saved_metric_configuration() -> None:
    task = load_task(path="tasks/enwiki_revert_risk/task.py")
    saved = MetricTracker.fresh(
        problem_type=task.PROBLEM_TYPE,
        prototypes=(metrics.Accuracy(), metrics.F1(), metrics.ROCAUC(), metrics.LogLoss()),
    )
    MetricTracker.restore(
        definition=metric_definition(problem_type=task.PROBLEM_TYPE, prototypes=task.METRICS), payload=saved.payload()
    )

    view = api.leaderboard_view(
        rows=[
            {"model_id": "accurate", "metrics": {"Accuracy": 0.9, "ROCAUC": 0.7}},
            {"model_id": "best_auc", "metrics": {"Accuracy": 0.8, "ROCAUC": 0.9}},
        ],
        configured_metrics=task.METRICS,
        primary_metric=task.LEADERBOARD_PRIMARY_METRIC,
    )

    assert view["leaderboard_metrics"][0]["name"] == "ROCAUC"
    assert [row["model_id"] for row in view["leaderboard"]] == ["best_auc", "accurate"]


def test_failure_icon_is_rendered_outside_the_scrollable_table(
    *, client: FlaskClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        reporting,
        "task_leaderboard",
        lambda session, task_name: [
            {
                "model_id": "failed-model",
                "owner": "test",
                "active": True,
                "failure_count": 1,
                "last_error": "RuntimeError: failed",
                "failed_at": datetime.now(UTC),
                "disabled_until": datetime.now(UTC) + timedelta(minutes=1),
                "error_count": 1,
                "skipped": 0,
                "created_at": datetime.now(UTC) - timedelta(days=4),
                "predictions": 10,
                "labels": 10,
                "metrics": {"Accuracy": 0.5},
                "model_bytes": 100,
            }
        ],
    )

    response = client.get("/tasks/dummy/panel")

    marker = response.text.index('class="model-failure-marker"')
    scroller = response.text.index('class="table-scroll"')
    model_cell = response.text.split('class="model-cell"', 1)[1].split("</td>", 1)[0]
    assert marker < scroller
    assert 'class="model-failure"' not in model_cell
    assert 'data-model-id="failed-model"' in response.text


def test_recent_models_are_separated_without_medals(*, client: FlaskClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def row(*, model_id: str, score: float, created_at: datetime) -> dict:
        return {
            "model_id": model_id,
            "owner": "test",
            "active": True,
            "failure_count": 0,
            "last_error": None,
            "failed_at": None,
            "disabled_until": None,
            "error_count": 0,
            "skipped": 0,
            "created_at": created_at,
            "predictions": 10,
            "labels": 10,
            "metrics": {"Accuracy": score, "LogLoss": 1 - score},
            "model_bytes": 100,
        }

    now = datetime.now(UTC)
    monkeypatch.setattr(
        reporting,
        "task_leaderboard",
        lambda session, task_name: [
            row(model_id="established", score=0.5, created_at=now - timedelta(days=4)),
            row(model_id="recent", score=0.99, created_at=now - timedelta(days=1)),
        ],
    )

    response = client.get("/tasks/dummy/panel")

    assert response.status_code == 200
    assert "Recently uploaded models (less than 3 days old)" in response.text
    recent_markup = response.text.split("Recently uploaded models", 1)[1]
    assert 'data-model-dialog-heading="recent"' in recent_markup
    assert "metric-medal" not in recent_markup
    assert response.text.count('class="leaderboard-model-column"') == 2
    assert response.text.count('class="leaderboard-predictions-column"') == 2


def test_unknown_task_panel_is_not_found(*, client: FlaskClient) -> None:
    response = client.get("/tasks/unknown/panel")

    assert response.status_code == 404


def test_status_requires_an_api_key(*, client: FlaskClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EVERBENCH_API_KEY", raising=False)

    response = client.get("/api/status")

    assert response.status_code == 503
    assert response.get_json() == {"error": "EVERBENCH_API_KEY is not configured"}
