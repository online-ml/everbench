# English Wikipedia Revert Risk autoresearch

Improve the online model that predicts whether an English Wikipedia article edit receives the `mw-reverted` tag within 48 hours.

## Workspace

Use a clean checkout. Pull `main` with `git pull --ff-only` before a new research run on `main`. Report unexpected local changes before you proceed.

Keep the evaluator and task definition fixed during the run. Save candidate files, archives, and results outside the checkout. Use the existing environment dependencies.

Keep field extraction, feature engineering, and online learning separate in each candidate. Preserve `build_model()` as the entry point for a fresh model.

## Run

Follow [readme.md](readme.md) to create one `dataset.json` for the whole run. The weekly protocol uses the preceding week for warm-up and scores edits made in the selected UTC week. Replay reveals observations and resolutions in their recorded order. Keep any legacy comparison separate.

Save the starting model as your baseline. Replay it and every candidate with the same dataset.

```bash
uv run --locked --no-default-groups python tasks/enwiki_revert_risk/auto/prepare.py evaluate \
  --dataset "$RUN/dataset.json" --model "$CANDIDATE"
```

Try one hypothesis per candidate when practical. Prefer features the edit stream can supply at prediction time. Use only Everbench's targets during learning. Bound feature cardinality, state size, and CPU cost.

Record each candidate's source, parent, hypothesis, outcome, scores, counts, and timings in `results.tsv`. Compare models with the same scored coverage. Rank by ROC AUC, then use LogLoss and measured cost for close results. Save errors and continue to the next candidate.

Use the requested deadline, with a default of one hour. Stop unfinished replays at the deadline and report completed results. Keep trial changes out of Git history.
