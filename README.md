# Everbench

This is a platform to host live, never-ending benchmarks. The goal is to evaluate machine learning models on streaming data tasks, be it regression, classification, clustering, anomaly detection, etc.

Each task defines its sources, prediction target and metrics. Sources collect observations and resolve earlier targets; models predict first, then learn and update their metrics when the targets become available. Missing targets are recorded explicitly and excluded from learning and scoring. Everbench archives completed observations in weekly Parquet files. Backtests replay those observations and reveal targets at their original availability times.

Everbench includes English Wikipedia Revert Risk, [NOAA Buoy Wave Height](tasks/buoy_wave_height/task.py), and [Airport Low Visibility](tasks/airport_visibility/task.py). The weather tasks register River reference models when the service starts. Wave height uses MAE in meters. Airport visibility uses binary log loss.

Run a seven-day historical replay of either weather task with the following command. The first four days select the scaling mode. The last three days measure performance with that choice.

```sh
uv run python scripts/weather_replay.py airport-visibility --cache /tmp/everbench-weather --compare-scaling
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for development and upgrade instructions, or [deploy Everbench with Docker Compose](docs/deploy-beelink.md) on a home server.
