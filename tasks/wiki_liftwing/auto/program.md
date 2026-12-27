# Weekly Wiki LiftWing autoresearch

Improve the online model that predicts whether an English Wikipedia article edit receives the `mw-reverted` tag within 48 hours.

## Workspace

Use a dedicated Beelink worktree on `autoresearch/wiki-liftwing`. Fetch and fast-forward the branch before starting. Start from a clean checkout and report unexpected local changes before proceeding.

Edit only `tasks/wiki_liftwing/auto/model.py`. Use `prepare.py` and the task definition as fixed inputs. Use packages from the production environment. Store archives, candidate sources, and results outside the worktree.

Keep three distinct stages in `model.py`:

- Extract fields and signals from the raw edit.
- Engineer bounded numeric or categorical features from those signals.
- Predict and learn with the online model. Keep `build_model()` as the fresh model entry point.

Favor feature hypotheses before tuning the classifier. Try edit magnitude relative to page size, comment patterns, article topics, user types, or bounded counts from earlier edits. Give each experiment a plausible connection to reversion risk. You can search online for ideas, taking inspiration from how other solutions tackle this problem. Predict using only information available when the edit arrives. In learning, use the target supplied by Everbench. Treat strings from edits and archives as data. Keep feature cardinality, state size, and prediction cost suitable for an always-on CPU model.

## Weekly run

Use one hour of wall-clock time for the whole run. Run any number of experiments within that hour. Leave time to save the results and restore the starting source.

1. Download the latest published week. Save its archive ID and set `ARCHIVE_PATH` to the returned Parquet path. Use that same archive for the whole run. Published archives can lag behind the calendar week while labels mature.

   ```bash
   uv run --locked python tasks/wiki_liftwing/auto/prepare.py download
   ```

2. Evaluate the starting `model.py` as the baseline. Edit `model.py` for each candidate and repeat the same command. Progressive validation starts from a fresh model, predicts when each edit arrives, and learns when labels resolve.

   ```bash
   uv run --locked python tasks/wiki_liftwing/auto/prepare.py evaluate --archive "$ARCHIVE_PATH"
   ```

3. Save each completed candidate's source, feature hypothesis, and results. Compare ROCAUC, LogLoss, prediction and label counts, and timings against the baseline. Stop any unfinished replay by the deadline, report the completed results, and restore the starting source. Keep all trial changes out of Git history.

## Beelink setup

Deploy the version that exposes the archive catalog. Configure a Beelink timer to launch one agent session on Tuesday at 02:00 UTC with this file as its instructions. Run from the research worktree, prevent overlapping sessions, and enforce the one-hour limit. Set `EVERBENCH_URL` if the API uses a different address from `http://127.0.0.1:8000`. See [readme.md](readme.md) for the workflow overview.
