from functools import partial

from river import metrics

from everbench.sources import SnapshotSource
from everbench.tasks import LabelPolicy, TaskDefinition
from everbench.weather import BUOYS, buoy_reports

TASK = TaskDefinition(
    TASK_NAME="buoy-wave-height",
    TITLE="NOAA Buoy Wave Height",
    PROBLEM_TYPE="regression",
    METRICS=(metrics.MAE(), metrics.RMSE()),
    WEEKLY_LEADERBOARD_METRIC="MAE",
    LEADERBOARD_PRIMARY_METRIC="MAE",
    DESCRIPTION_HTML=(
        "<p>Predict significant wave height in meters six hours after each valid NOAA buoy reading. "
        "The first valid reading at or after six hours, within a 30-minute window, supplies the target.</p>"
    ),
    sources=tuple(
        SnapshotSource(
            name=f"ndbc-{station}",
            interval_seconds=300,
            max_age_seconds=3600,
            poll=partial(buoy_reports, station=station),
        )
        for station in BUOYS
    ),
    label_policy=LabelPolicy(delay_seconds=6 * 3600, tolerance_seconds=1800, grace_seconds=1800),
)
