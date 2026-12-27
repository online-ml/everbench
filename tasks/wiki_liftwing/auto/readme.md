# Wiki LiftWing autoresearch

A weekly agent run tests new features for predicting whether a Wikipedia edit will be reverted. The agent edits only [model.py](model.py). [prepare.py](prepare.py) downloads published archives, replays delayed labels, and publishes winning models. [program.md](program.md) defines the experiment and release rules.

## Try a replay

Run from the repository root with `uv` and an Everbench instance that serves weekly archives. The commands use the local API by default. Set `EVERBENCH_URL` to use another instance.

```bash
uv run --locked python tasks/wiki_liftwing/auto/prepare.py download --weeks 2
```

Set `ARCHIVE_PATH` to one of the returned Parquet paths. This command prints ROCAUC, LogLoss, prediction and label counts, and timings.

```bash
uv run --locked python tasks/wiki_liftwing/auto/prepare.py evaluate --archive "$ARCHIVE_PATH"
```

## Weekly run

1. A Beelink timer starts one agent session on Tuesday at 02:00 UTC. The launcher uses a dedicated worktree on `autoresearch/wiki-liftwing`, supplies release credentials, and prevents overlapping runs.
2. The agent tries feature changes on the older of the two newest published archives. It compares one finalist with the deployed model on the newest archive. A new archive is required for a new comparison.
3. If the finalist meets the promotion criteria, the agent commits it, uploads the trained model to the Everbench API, and pushes the branch. It then retires the previous model from this job. Run logs and release receipts stay outside the worktree so a later run can resume an interrupted release.

The leaderboard uses live scores and rolls over on Mondays at 00:00 UTC. Autoresearch uses published archives, which can lag behind the calendar week.

Deploy the archive API and publish the starter model before enabling the timer. The Beelink timer and agent launcher need to be configured on the host. See [Beelink deployment](../../../docs/deploy-beelink.md) and [program.md](program.md).
