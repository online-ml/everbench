# parent-context-tree-blend-v1

This release combines an online classifier with a fixed set of historical trees. The archive and source hashes in [manifest.json](manifest.json) identify the exact inputs used for the deployed model. The `model.py.txt` snapshot contains the exact source sent to the model registry. The local evaluator accepts that path with `--model`.

## Verify the fitted trees

Download the Nov 23, 2026 archive from the task page, or use its archive ID from the manifest. Use Python 3.13 and the pinned training packages. Install those packages separately from the benchmark environment.

```bash
RELEASE=tasks/enwiki_revert_risk/auto/releases/parent-context-tree-blend-v1
WORK=$(mktemp -d)
uv sync --locked --no-default-groups
uv pip install --python .venv/bin/python --target "$WORK/training-deps" -r "$RELEASE/training-requirements.txt"
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH="$WORK/training-deps" \
  .venv/bin/python "$RELEASE/fit_trees.py" /path/to/nov23.parquet "$WORK/model.py"
```

The script verifies the archive, label coverage, and fitted tree parameters against the release. It writes the verified model source when they match. The online classifier learns from labels as they become available. It starts with fresh state each time `build_model()` runs.

The listed historical scores use the preceding week as warm-up and legacy label timestamps. The Dec 14 verification includes ten late arrivals from the production snapshot. Those rows are outside the published legacy files, so the two archive IDs alone reproduce the archived cohort.
