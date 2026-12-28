# Everbench

This is a platform to host live, never-ending benchmarks. The goal is to evaluate machine learning models on streaming data tasks, be it regression, classification, clustering, anomaly detection, etc.

Each task defines its sources, prediction target and metrics. Sources collect observations and resolve earlier targets; models predict first, then learn and update their metrics when the targets become available. Missing targets are recorded explicitly and excluded from learning and scoring. Everbench archives completed observations in weekly Parquet files. Backtests replay those observations and reveal targets at their original availability times.

The live English Wikipedia Revert Risk benchmark evaluates predictions against later moderation outcomes. See [CONTRIBUTING.md](CONTRIBUTING.md) for development and upgrade instructions, or [deploy Everbench with Docker Compose](docs/deploy-beelink.md) on a home server.
