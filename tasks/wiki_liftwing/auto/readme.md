# Wiki LiftWing autoresearch

A weekly agent run tests new features for predicting whether a Wikipedia edit will be reverted. The agent edits only [model.py](model.py). [prepare.py](prepare.py) downloads a weekly archive and evaluates candidates with progressive validation. [program.md](program.md) defines the experiment rules.

## Try a replay

Run from the repository root with `uv` and an Everbench instance that serves weekly archives. The commands use the local API by default. Set `EVERBENCH_URL` to use another instance.

```bash
uv run --locked python tasks/wiki_liftwing/auto/prepare.py download
```

Set `ARCHIVE_PATH` to the returned Parquet path. This command prints ROCAUC, LogLoss, prediction and label counts, and timings.

```bash
uv run --locked python tasks/wiki_liftwing/auto/prepare.py evaluate --archive "$ARCHIVE_PATH"
```

## Weekly run

A Beelink timer launches one agent session on Wednesday at 02:00 UTC in a dedicated `autoresearch/wiki-liftwing` worktree. The agent evaluates the baseline and as many candidates as fit in one hour. All replays use the same latest published week and apply labels as they become available. Candidate sources and results stay outside the worktree.

An archive week covers edits received Monday through Sunday UTC. Everbench waits for their labels before publishing. The seven-day retention in the deployment example means Wednesday typically uses the week before last.

Deploy the archive API and configure the timer and launcher on the Beelink before enabling the job. See [Beelink deployment](../../../docs/deploy-beelink.md).
