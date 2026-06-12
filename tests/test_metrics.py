from __future__ import annotations

import numpy as np

from filler_classify.metrics import class_metric, classification_metrics
from filler_classify.train import EarlyStoppingState, _is_better_validation_score


def test_classification_metrics_include_filler_precision_recall_f1() -> None:
    labels = ["filler", "speech", "noise"]
    confusion = np.array(
        [
            [3, 1, 0],
            [1, 4, 0],
            [0, 0, 2],
        ],
        dtype=np.int64,
    )

    metrics = classification_metrics(confusion, labels)

    assert metrics["accuracy"] == 9 / 11
    assert class_metric(metrics, "filler", "precision") == 0.75
    assert class_metric(metrics, "filler", "recall") == 0.75
    assert class_metric(metrics, "filler", "f1") == 0.75
    assert metrics["per_class"]["filler"]["support"] == 4


def test_validation_selection_prefers_filler_f1_then_accuracy() -> None:
    best = {
        "accuracy": 0.9,
        "per_class": {"filler": {"f1": 0.6}},
    }
    better_filler = {
        "accuracy": 0.7,
        "per_class": {"filler": {"f1": 0.8}},
    }
    worse_filler = {
        "accuracy": 1.0,
        "per_class": {"filler": {"f1": 0.5}},
    }
    tied_filler_better_accuracy = {
        "accuracy": 0.95,
        "per_class": {"filler": {"f1": 0.6}},
    }

    assert _is_better_validation_score(better_filler, best)
    assert not _is_better_validation_score(worse_filler, best)
    assert _is_better_validation_score(tied_filler_better_accuracy, best)


def test_validation_selection_can_require_minimum_filler_f1_delta() -> None:
    best = {
        "accuracy": 0.9,
        "per_class": {"filler": {"f1": 0.6}},
    }
    tiny_filler_gain_lower_accuracy = {
        "accuracy": 0.89,
        "per_class": {"filler": {"f1": 0.605}},
    }
    meaningful_filler_gain_lower_accuracy = {
        "accuracy": 0.7,
        "per_class": {"filler": {"f1": 0.62}},
    }

    assert not _is_better_validation_score(
        tiny_filler_gain_lower_accuracy,
        best,
        min_delta=0.01,
    )
    assert _is_better_validation_score(
        meaningful_filler_gain_lower_accuracy,
        best,
        min_delta=0.01,
    )


def test_early_stopping_disabled_never_stops_full_epoch_schedule() -> None:
    state = EarlyStoppingState(patience=None)

    assert not state.update(epoch=1, is_improvement=True)
    assert not state.update(epoch=2, is_improvement=False)
    assert not state.update(epoch=3, is_improvement=False)
    assert state.stopped_epoch is None


def test_early_stopping_patience_stops_after_non_improving_epochs() -> None:
    state = EarlyStoppingState(patience=2)

    assert not state.update(epoch=1, is_improvement=True)
    assert not state.update(epoch=2, is_improvement=False)
    assert state.update(epoch=3, is_improvement=False)
    assert state.stopped_epoch == 3
