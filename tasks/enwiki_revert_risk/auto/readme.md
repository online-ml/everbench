# English Wikipedia Revert Risk autoresearch

Test new features for predicting whether a Wikipedia edit will be reverted. The agent edits only [model.py](model.py). [prepare.py](prepare.py) downloads an archive and evaluates candidates on your laptop. [program.md](program.md) defines the experiment rules.

## Try a replay

Use [uv](https://docs.astral.sh/uv/) and a clean checkout of `main`. Open an SSH tunnel to the production archive API.

```bash
ssh -N -L 127.0.0.1:8001:127.0.0.1:8000 beelink
```

From the worktree root in another terminal, download the latest published archive.

```bash
export EVERBENCH_URL=http://127.0.0.1:8001
uv run --locked --no-default-groups python tasks/enwiki_revert_risk/auto/prepare.py download
```

Set `ARCHIVE_PATH` to the `path` in the download output. Replay the starting model to print ROCAUC, LogLoss, prediction and label counts, and timings.

```bash
uv run --locked --no-default-groups python tasks/enwiki_revert_risk/auto/prepare.py evaluate --archive "$ARCHIVE_PATH"
```

Format 2 archives record the order in which observations and resolutions became available. Replays use that order and compute exact ROC AUC. Format 1 archives use their recorded timestamps and the original approximate ROCAUC.

To reproduce a replay with a prior week of warm-up, use `download --week-start YYYY-MM-DD` for the preceding Monday. Then pass its Parquet path to the evaluator.

```bash
uv run --locked --no-default-groups python tasks/enwiki_revert_risk/auto/prepare.py evaluate --archive "$ARCHIVE_PATH" --warmup "$WARMUP_PATH"
```

Use the same scored archive and warm-up archive for every model in a comparison. The learner receives both weeks' observations and resolutions. Metrics cover the scored archive.

## Run an agent

Start your coding agent from the same worktree and ask it to follow [program.md](program.md). It can try as many candidates as fit in one hour. Replays use the same archive, and results stay outside the worktree.

Each archive covers edits received Monday through Sunday UTC. Everbench waits for their labels before publication. The local archive stays available for replay after you close the tunnel.
