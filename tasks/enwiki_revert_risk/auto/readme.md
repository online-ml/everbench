# English Wikipedia Revert Risk autoresearch

[prepare.py](prepare.py) uses the weekly benchmark's replay engine. [program.md](program.md) defines the research workflow.

## Prepare a dataset

Use [uv](https://docs.astral.sh/uv/) and a clean checkout. Open an SSH tunnel to the production archive API.

```bash
ssh -N -L 127.0.0.1:8001:127.0.0.1:8000 beelink
```

From the worktree root in another terminal, download the latest eligible dataset.

```bash
export EVERBENCH_URL=http://127.0.0.1:8001
RUN=$(mktemp -d)
uv run --locked --no-default-groups python tasks/enwiki_revert_risk/auto/prepare.py download --directory "$RUN"
```

The dataset pins the scored week and the immediately preceding warm-up week. Each week covers edits made Monday through Sunday UTC. Replay follows the order in which Everbench received the edits and resolved their labels. The weekly score uses exact ROC AUC.

Use `download --legacy` for an explicit comparison on one older archive. That mode uses the original timestamps and approximate ROCAUC.

## Evaluate

```bash
uv run --locked --no-default-groups python tasks/enwiki_revert_risk/auto/prepare.py evaluate --dataset "$RUN/dataset.json"
```

Use `--model PATH` to evaluate a saved candidate. Each replay starts from a fresh model and prints scores, coverage, timings, and archive IDs. Reuse the same dataset file for every candidate. You can close the tunnel after the download.
