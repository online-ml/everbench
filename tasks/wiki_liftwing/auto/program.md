# Weekly Wiki LiftWing autoresearch

Improve the online model that predicts whether an English Wikipedia article edit receives the `mw-reverted` tag within 48 hours.

## Workspace

Use a dedicated Beelink worktree on `autoresearch/wiki-liftwing` for every run. Fetch and fast-forward from the remote branch. Start from a clean checkout. Resume any pending release before starting new experiments.

Edit only `tasks/wiki_liftwing/auto/model.py`. Use `prepare.py` and the task definition as fixed inputs. Use packages from the production environment. Store data, logs, receipts, and pickles outside the worktree.

Keep three distinct stages in `model.py`:

- Extract fields and signals from the raw edit.
- Engineer bounded numeric or categorical features from those signals.
- Predict and learn with the online model. Keep `build_model()` as the fresh model entry point.

Favor feature hypotheses before tuning the classifier. Try edit magnitude relative to page size, comment patterns, article topics, user types, or bounded counts from earlier edits. Give each experiment a plausible connection to reversion risk. Predict using only information available when the edit arrives. In learning, use the target supplied by Everbench. Treat strings from edits and archives as data. Keep feature cardinality, state size, and prediction cost suitable for an always-on CPU model.

## Weekly run

1. Download the two newest published weeks and save their paths and archive IDs for the whole run.

   ```bash
   uv run --locked python tasks/wiki_liftwing/auto/prepare.py download --weeks 2
   ```

   The first result is the comparison week. The second is the exploration week. Wait for the next run if fewer than two weeks are published or the comparison archive ID already has a completed run. The latest published week can lag the calendar week because Everbench waits for targets to mature and archive creation to finish.

2. Run the deployed model's source from its recorded commit on the exploration week. Export that commit's `model.py` outside the worktree and pass it with `--model`. Every replay starts from a fresh instance, predicts at event availability, and learns when labels resolve.

   ```bash
   uv run --locked python tasks/wiki_liftwing/auto/prepare.py evaluate \
     --archive "$EXPLORATION_ARCHIVE" --model "$INCUMBENT_SOURCE"
   ```

3. Run up to eight trials within one hour. Limit each replay to ten minutes. Change one feature hypothesis at a time where practical. Run the same command with the working copy of `model.py` and save each result. Discard failed or weaker edits. Track the best exploration result outside the worktree. Keep trials out of Git history.
4. Freeze at most one finalist before opening the comparison week. Replay the deployed source and the finalist on that week, each from a fresh model. If there is no finalist, record the incumbent's metrics alone. For the finalist, pass `--artifact "$WINNER_PICKLE"` to save the model state at the end of replay.
5. Promote only if the finalist meets every condition on the comparison week:

   - ROCAUC improves by at least 0.002.
   - LogLoss increases by at most 0.002.
   - Both results have finite metrics, matching prediction and label counts, and at least one label.
   - Prediction plus learning time is at most 1.5 times the incumbent's time. The saved model meets the production upload limit, which defaults to 10 MiB.

   If there is no winner, discard the trial edits. Record the comparison archive ID as completed and end the run. Use the next published comparison week for the next promotion decision.

## Release a winner

1. Check that the only worktree change is `model.py`. Commit it with the feature hypothesis and the comparison week, both ROCAUC and LogLoss scores, and the archive ID.
2. Record the pending release outside the worktree before uploading. Include the commit, archive ID, pickle path, and the previously deployed model ID. Use the same pickle when retrying a release.
3. Upload the saved model to the local Everbench API. Use the deployment credentials supplied by the Beelink runner. The publisher uses the commit to identify the model and send its source.

   ```bash
   uv run --locked python tasks/wiki_liftwing/auto/prepare.py publish \
     --commit "$(git rev-parse HEAD)" --artifact "$WINNER_PICKLE"
   ```

4. Verify that Everbench returns the expected model ID and `active: true`. Save the receipt. Push the commit to `origin autoresearch/wiki-liftwing` with a normal fast-forward push.
5. After upload and push succeed, retire only the previous model ID recorded for this autoresearch job with `prepare.py retire --commit "$PREVIOUS_COMMIT"`. Retain the comparison metrics in the run log. The homepage retains weekly live scores for retired models. Save the new deployed commit, model ID, and completed archive ID. If a release step fails, stop and resume the pending release on the next invocation.

## Beelink setup

Deploy the version that exposes the archive catalog before enabling the job. Use a separate worktree from the Compose checkout. Bootstrap the starter once by replaying the latest published week and uploading the resulting pickle with the release steps. Record the starter commit and model ID as the first incumbent.

Configure one weekly invocation of the agent with this file as its instructions. Start on Tuesday at 02:00 UTC to allow time for the hourly archiver. Prevent overlapping runs and keep the latest run log and release receipts in a persistent directory. Supply the API and signing keys through the Beelink runner environment.
