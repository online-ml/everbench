"""Reproduce the historical trees bundled in this model release."""

from __future__ import annotations

import argparse
import hashlib
import json
import runpy
from datetime import datetime
from importlib import import_module
from pathlib import Path

import numpy as np

from everbench.replay import read_examples

HERE = Path(__file__).resolve().parent


def file_hash(*, path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fit_trees(*, archive_path: Path, output: Path) -> None:
    manifest = json.loads((HERE / "manifest.json").read_text())
    training = manifest["training"]
    source = HERE / "model.py.txt"
    if file_hash(path=source) != manifest["source_sha256"]:
        raise ValueError("The bundled source file does not match the deployed release")
    if file_hash(path=archive_path) != training["parquet_sha256"]:
        raise ValueError("Training requires the pinned Nov 23 Parquet file")
    release = runpy.run_path(str(source))
    features = release["historical_features"]
    cutoff = datetime.fromisoformat(training["label_cutoff"])
    first_day = datetime.fromisoformat(training["week_start"]).replace(tzinfo=cutoff.tzinfo).timestamp()
    inputs = np.empty((training["archive_rows"], len(features({}))), dtype="float32")
    targets = np.empty(training["archive_rows"], dtype="uint8")
    count = 0

    for item in read_examples(path=archive_path):
        timestamp = item.payload.get("timestamp")
        if item.target is None or not isinstance(timestamp, int) or timestamp < first_day or item.resolved_at >= cutoff:
            continue
        inputs[count] = features(item.payload)
        targets[count] = item.target
        count += 1
    inputs, targets = inputs[:count], targets[:count]
    if count != training["training_rows"] or int(targets.sum()) != training["positive_labels"]:
        raise ValueError("Training label coverage differs from the release")

    # Training dependencies are installed separately from the benchmark.
    ensemble = import_module("sklearn.ensemble")
    fitter = ensemble.HistGradientBoostingClassifier(
        max_iter=75,
        max_leaf_nodes=15,
        min_samples_leaf=160,
        learning_rate=0.11,
        l2_regularization=1.5,
        early_stopping=False,
        random_state=8,
    )
    fitter.fit(inputs, targets)
    # This version of scikit-learn stores the fitted thresholds and leaves in the nodes.
    trees = tuple(
        tuple(
            (
                -1 if node["is_leaf"] else int(node["feature_idx"]),
                float(node["num_threshold"]),
                int(node["left"]),
                int(node["right"]),
                float(node["value"]),
            )
            for node in predictor.nodes
        )
        for (predictor,) in fitter._predictors  # noqa: SLF001 - pinned training format
    )
    intercept = float(fitter._baseline_prediction.item())  # noqa: SLF001 - pinned training format
    if trees != release["_HISTORICAL_TREES"] or intercept != release["_HISTORICAL_INTERCEPT"]:
        raise ValueError("Regenerated tree parameters differ from the deployed release")
    output.write_bytes(source.read_bytes())
    print(f"Verified {len(trees)} fitted trees on {count:,} training edits. Wrote {output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fit_trees(archive_path=args.archive, output=args.output)
