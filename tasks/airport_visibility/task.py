from river import metrics

from everbench.sources import SnapshotSource
from everbench.tasks import LabelPolicy, TaskDefinition
from everbench.weather import airport_reports

TASK = TaskDefinition(
    TASK_NAME="airport-visibility",
    TITLE="Airport Low Visibility",
    PROBLEM_TYPE="binary_classification",
    METRICS=(metrics.LogLoss(), metrics.ROCAUC(), metrics.F1()),
    WEEKLY_LEADERBOARD_METRIC="LogLoss",
    LEADERBOARD_PRIMARY_METRIC="LogLoss",
    DESCRIPTION_HTML=(
        "<p>Predict the probability of visibility below three statute miles in the next scheduled hourly "
        "METAR at the same US airport. A missing or unreadable target report leaves the forecast unscored.</p>"
    ),
    sources=(SnapshotSource(name="awc-metar", interval_seconds=180, max_age_seconds=4200, poll=airport_reports),),
    label_policy=LabelPolicy(delay_seconds=3600, grace_seconds=1800),
)
