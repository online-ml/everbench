"""Starter model for Wikipedia edit revert risk."""

from __future__ import annotations

from collections.abc import Mapping
from math import copysign, log1p
from typing import Any

from river import linear_model, optim, preprocessing


def extract_features(*, event: dict[str, Any]) -> dict[str, float]:
    """Read the fields available when an edit arrives."""
    length = event.get("length")
    length = length if isinstance(length, Mapping) else {}
    user = event.get("user")
    old_bytes = length.get("old")
    new_bytes = length.get("new")
    return {
        "old_bytes": float(old_bytes) if isinstance(old_bytes, int) and old_bytes >= 0 else 0.0,
        "new_bytes": float(new_bytes) if isinstance(new_bytes, int) and new_bytes >= 0 else 0.0,
        "comment_length": float(len(str(event.get("comment") or ""))),
        "title_length": float(len(str(event.get("title") or ""))),
        "is_minor": float(bool(event.get("minor"))),
        "is_bot": float(bool(event.get("bot"))),
        "is_unregistered": float(bool(event.get("user_is_anon")) or (isinstance(user, str) and user.startswith("~"))),
    }


def engineer_features(*, raw: dict[str, float]) -> dict[str, float]:
    """Convert raw fields into a fixed set of model inputs."""
    delta = raw["new_bytes"] - raw["old_bytes"]
    return {
        "log_page_bytes": log1p(raw["old_bytes"]),
        "signed_log_delta": copysign(log1p(abs(delta)), delta),
        "log_relative_delta": log1p(abs(delta) / max(raw["old_bytes"], 1.0)),
        "log_comment_length": log1p(raw["comment_length"]),
        "log_title_length": log1p(raw["title_length"]),
        "is_minor": raw["is_minor"],
        "is_bot": raw["is_bot"],
        "is_unregistered": raw["is_unregistered"],
        "unregistered_without_comment": raw["is_unregistered"] * (raw["comment_length"] == 0),
    }


class EnwikiRevertRiskModel:
    """Learn revert probabilities online with a River classifier."""

    def __init__(self) -> None:
        self.classifier = preprocessing.StandardScaler() | linear_model.LogisticRegression(optimizer=optim.SGD(0.03))

    def predict_proba_one(self, *, event_id: str, event: dict[str, Any]) -> dict[bool, float]:
        features = engineer_features(raw=extract_features(event=event))
        return self.classifier.predict_proba_one(features)

    def learn_one(self, *, event_id: str, event: dict[str, Any], label: int) -> None:
        features = engineer_features(raw=extract_features(event=event))
        self.classifier.learn_one(features, bool(label))


def build_model() -> EnwikiRevertRiskModel:
    """Return a fresh model for each replay."""
    return EnwikiRevertRiskModel()
