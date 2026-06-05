from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def classification_metrics(confusion: np.ndarray, labels: Sequence[str]) -> dict[str, Any]:
    metrics: dict[str, Any] = {"labels": list(labels), "per_class": {}}
    correct = int(np.trace(confusion))
    metrics["accuracy"] = correct / max(int(confusion.sum()), 1)

    for index, label in enumerate(labels):
        tp = int(confusion[index, index])
        fp = int(confusion[:, index].sum() - tp)
        fn = int(confusion[index, :].sum() - tp)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        metrics["per_class"][label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(confusion[index, :].sum()),
        }

    return metrics


def class_metric(metrics: dict[str, Any], label: str, metric: str) -> float:
    return float(metrics["per_class"][label][metric])
