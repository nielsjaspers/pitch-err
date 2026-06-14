from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .config import DEFAULT_HOP_SECONDS, SAMPLE_RATE, WINDOW_SECONDS, Paths
from .dataset import build_manifest, map_label, read_manifest, write_manifest
from .events import DEFAULT_FILLER_COOLDOWN_SECONDS, DEFAULT_FILLER_THRESHOLD, Prediction
from .features import (
    load_feature_normalization,
    load_wav_mono,
    log_mel_spectrogram,
    normalize_feature,
)
from .metrics import class_metric, classification_metrics
from .model import (
    BASELINE_VARIANT,
    MODEL_VARIANTS,
    architecture_summary,
    import_torch,
    labels_for_variant,
    load_labels,
)
from .run_tracking import file_sha256, unique_run_dir, write_json
from .train import DEVICE_CHOICES, LR_SCHEDULER_CHOICES, OPTIMIZER_CHOICES, PROGRESS_MODES, train


PROFILE_CHOICES = ("smoke", "quick", "report")
BENCHMARK_PROFILES: dict[str, dict[str, Any]] = {
    "smoke": {
        "mode": "smoke",
        "epochs": 1,
        "train_limit": 96,
        "validation_limit": 48,
        "eval_episode_limit": 1,
        "eval_window_limit": 80,
        "seed": 13,
        "progress": "lines",
    },
    "quick": {
        "mode": "smoke",
        "epochs": 3,
        "train_limit": 2048,
        "validation_limit": 512,
        "eval_episode_limit": 2,
        "eval_window_limit": 2000,
        "optimizer": "adamw",
        "weight_decay": 0.0001,
        "lr_scheduler": "plateau",
        "lr_patience": 2,
        "lr_factor": 0.5,
        "early_stopping_patience": 3,
        "seed": 13,
        "progress": "lines",
    },
    "report": {
        "mode": "full",
        "epochs": 30,
        "seeds": [13, 37, 101],
        "optimizer": "adamw",
        "weight_decay": 0.0001,
        "lr_scheduler": "plateau",
        "lr_patience": 3,
        "lr_factor": 0.5,
        "early_stopping_patience": 5,
        "device": "auto",
        "progress": "lines",
    },
}
PROFILE_OPTION_FIELDS = {
    "mode": "mode",
    "epochs": "epochs",
    "train-limit": "train_limit",
    "validation-limit": "validation_limit",
    "eval-episode-limit": "eval_episode_limit",
    "eval-window-limit": "eval_window_limit",
    "optimizer": "optimizer",
    "weight-decay": "weight_decay",
    "lr-scheduler": "lr_scheduler",
    "lr-patience": "lr_patience",
    "lr-factor": "lr_factor",
    "min-lr": "min_lr",
    "early-stopping-patience": "early_stopping_patience",
    "min-delta": "min_delta",
    "seed": "seed",
    "seeds": "seeds",
    "device": "device",
    "progress": "progress",
    "batch-size": "batch_size",
    "learning-rate": "learning_rate",
}


@dataclass(frozen=True)
class Annotation:
    episode: str
    split: str
    start_seconds: float
    end_seconds: float
    source_label: str
    target_label: str | None
    full_label: str


@dataclass(frozen=True)
class EpisodeInput:
    episode: str
    split: str
    wav_path: Path


@dataclass(frozen=True)
class WindowResult:
    episode: str
    timestamp_seconds: float
    actual_target: str
    source_label: str
    filler_probability: float
    predicted_label: str


def _parse_float(value: str, *, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def read_annotations(dataset_root: Path, *, split: str) -> list[Annotation]:
    metadata_csv = Path(dataset_root) / "metadata" / "PodcastFillers.csv"
    annotations: list[Annotation] = []
    with metadata_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            episode_split = row["episode_split_subset"].strip()
            if episode_split != split:
                continue
            source_label = row["label_consolidated_vocab"].strip()
            annotations.append(
                Annotation(
                    episode=row["podcast_filename"].strip(),
                    split=episode_split,
                    start_seconds=_parse_float(row["event_start_inepisode"]),
                    end_seconds=_parse_float(row["event_end_inepisode"]),
                    source_label=source_label or "<empty>",
                    target_label=map_label(source_label),
                    full_label=row["label_full_vocab"].strip(),
                )
            )
    return annotations


def collect_episode_inputs(dataset_root: Path, *, split: str) -> list[EpisodeInput]:
    episode_root = Path(dataset_root) / "audio" / "episode_wav" / split
    if not episode_root.exists():
        return []
    return [
        EpisodeInput(episode=path.stem, split=split, wav_path=path)
        for path in sorted(episode_root.glob("*.wav"))
    ]


def _overlaps(start: float, end: float, annotation: Annotation) -> bool:
    return max(start, annotation.start_seconds) < min(end, annotation.end_seconds)


def window_truth(
    episode_annotations: list[Annotation],
    *,
    start_seconds: float,
    end_seconds: float,
) -> tuple[str, str]:
    overlapping = [
        annotation
        for annotation in episode_annotations
        if _overlaps(start_seconds, end_seconds, annotation)
    ]
    filler = [annotation for annotation in overlapping if annotation.target_label == "filler"]
    if filler:
        return "filler", filler[0].source_label
    mapped = [annotation for annotation in overlapping if annotation.target_label is not None]
    if mapped:
        return mapped[0].target_label or "background", mapped[0].source_label
    return "background", "background"


def filler_probability_from_logits(logits: Any, labels: list[str]) -> float:
    torch = import_torch()
    probabilities = torch.softmax(logits, dim=1).detach().cpu().numpy()[0]
    if "filler" not in labels:
        return 0.0
    return float(probabilities[labels.index("filler")])


def classify_episode_windows(
    *,
    model: Any,
    labels: list[str],
    normalization: Any,
    episode_input: EpisodeInput,
    annotations: list[Annotation],
    threshold: float,
    hop_seconds: float,
    max_windows: int | None,
) -> tuple[list[WindowResult], dict[str, float]]:
    torch = import_torch()
    audio, sample_rate = load_wav_mono(episode_input.wav_path)
    window_size = int(round(WINDOW_SECONDS * sample_rate))
    hop_size = int(round(hop_seconds * sample_rate))
    starts = range(0, max(len(audio) - window_size + 1, 1), hop_size)
    if max_windows is not None:
        starts = list(starts)[:max_windows]

    windows: list[WindowResult] = []
    started_at = time.perf_counter()
    with torch.no_grad():
        for start in starts:
            timestamp_seconds = start / sample_rate
            end_seconds = timestamp_seconds + WINDOW_SECONDS
            actual_target, source_label = window_truth(
                annotations,
                start_seconds=timestamp_seconds,
                end_seconds=end_seconds,
            )
            chunk = audio[start : start + window_size]
            feature = normalize_feature(
                log_mel_spectrogram(chunk, sample_rate=sample_rate),
                normalization,
            )
            x = torch.tensor(feature[None, None, :, :], dtype=torch.float32)
            filler_probability = filler_probability_from_logits(model(x), labels)
            windows.append(
                WindowResult(
                    episode=episode_input.episode,
                    timestamp_seconds=timestamp_seconds,
                    actual_target=actual_target,
                    source_label=source_label,
                    filler_probability=filler_probability,
                    predicted_label=(
                        "filler" if filler_probability >= threshold else "non_filler"
                    ),
                )
            )

    elapsed_seconds = time.perf_counter() - started_at
    evaluated_audio_seconds = len(windows) * hop_seconds
    return windows, {
        "episode_audio_seconds": len(audio) / sample_rate,
        "evaluated_audio_seconds": evaluated_audio_seconds,
        "windows": len(windows),
        "inference_seconds": elapsed_seconds,
        "windows_per_second": len(windows) / max(elapsed_seconds, 1e-12),
        "milliseconds_per_window": 1000.0 * elapsed_seconds / max(len(windows), 1),
    }


def threshold_sweep(
    windows: list[WindowResult],
    thresholds: list[float],
    *,
    evaluated_hours: float,
) -> list[dict[str, float]]:
    actual = np.array([window.actual_target == "filler" for window in windows], dtype=bool)
    probabilities = np.array([window.filler_probability for window in windows], dtype=np.float32)
    rows: list[dict[str, float]] = []
    for threshold in thresholds:
        predicted = probabilities >= threshold
        tp = int(np.logical_and(predicted, actual).sum())
        fp = int(np.logical_and(predicted, ~actual).sum())
        fn = int(np.logical_and(~predicted, actual).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        rows.append(
            {
                "threshold": threshold,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "false_positives_per_hour": fp / max(evaluated_hours, 1e-12),
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
            }
        )
    return rows


def event_threshold_sweep(
    windows: list[WindowResult],
    thresholds: list[float],
    ground_truth: dict[str, list[Annotation]],
    *,
    cooldown_seconds: float,
    tolerance_seconds: float,
    evaluated_episodes: set[str],
    evaluated_hours: float,
) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for threshold in thresholds:
        predicted_events = events_from_windows(
            windows,
            threshold=threshold,
            cooldown_seconds=cooldown_seconds,
        )
        metrics = event_metrics(
            predicted_events,
            ground_truth,
            tolerance_seconds=tolerance_seconds,
            evaluated_episodes=evaluated_episodes,
            evaluated_hours=evaluated_hours,
        )
        rows.append(
            {
                "threshold": threshold,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "false_positives_per_hour": metrics["false_positives_per_hour"],
                "true_positives": metrics["true_positives"],
                "false_positives": metrics["false_positives"],
                "false_negatives": metrics["false_negatives"],
            }
        )
    return rows


def window_confusion(
    windows: list[WindowResult],
    *,
    threshold: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    labels = ["non_filler", "filler"]
    confusion = np.zeros((2, 2), dtype=np.int64)
    for window in windows:
        actual = "filler" if window.actual_target == "filler" else "non_filler"
        predicted = "filler" if window.filler_probability >= threshold else "non_filler"
        confusion[labels.index(actual), labels.index(predicted)] += 1
    metrics = classification_metrics(confusion, labels)
    metrics["labels"] = labels
    return confusion, metrics


def events_from_windows(
    windows: list[WindowResult],
    *,
    threshold: float,
    cooldown_seconds: float,
) -> list[Prediction]:
    events: list[Prediction] = []
    last_by_episode: dict[str, float] = {}
    for window in windows:
        if window.filler_probability < threshold:
            continue
        last_timestamp = last_by_episode.get(window.episode)
        if (
            last_timestamp is not None
            and window.timestamp_seconds - last_timestamp < cooldown_seconds
        ):
            continue
        events.append(
            Prediction(
                timestamp_seconds=window.timestamp_seconds,
                label=window.episode,
                confidence=window.filler_probability,
            )
        )
        last_by_episode[window.episode] = window.timestamp_seconds
    return events


def event_metrics(
    predicted_events: list[Prediction],
    ground_truth: dict[str, list[Annotation]],
    *,
    tolerance_seconds: float,
    evaluated_episodes: set[str],
    evaluated_hours: float,
) -> dict[str, Any]:
    unmatched_truth: dict[str, list[Annotation]] = {
        episode: [
            annotation
            for annotation in annotations
            if annotation.target_label == "filler" and episode in evaluated_episodes
        ]
        for episode, annotations in ground_truth.items()
    }
    true_positives = 0
    false_positives = 0
    matched: list[dict[str, Any]] = []

    for prediction in sorted(
        predicted_events,
        key=lambda item: (item.label, item.timestamp_seconds),
    ):
        candidates = unmatched_truth.get(prediction.label, [])
        match_index = None
        for index, annotation in enumerate(candidates):
            if (
                annotation.start_seconds - tolerance_seconds
                <= prediction.timestamp_seconds
                <= annotation.end_seconds + tolerance_seconds
            ):
                match_index = index
                break
        if match_index is None:
            false_positives += 1
            continue
        annotation = candidates.pop(match_index)
        true_positives += 1
        matched.append(
            {
                "episode": prediction.label,
                "prediction_seconds": prediction.timestamp_seconds,
                "event_start_seconds": annotation.start_seconds,
                "event_end_seconds": annotation.end_seconds,
                "source_label": annotation.source_label,
                "confidence": prediction.confidence,
            }
        )

    false_negatives = sum(len(items) for items in unmatched_truth.values())
    precision = true_positives / max(true_positives + false_positives, 1)
    recall = true_positives / max(true_positives + false_negatives, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "false_positives_per_hour": false_positives / max(evaluated_hours, 1e-12),
        "matched_events": matched,
    }


def source_breakdown(windows: list[WindowResult], *, threshold: float) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for window in windows:
        actual = "filler" if window.actual_target == "filler" else "non_filler"
        predicted = "filler" if window.filler_probability >= threshold else "non_filler"
        counter = groups[(window.actual_target, window.source_label)]
        counter["windows"] += 1
        counter["actual_filler"] += int(actual == "filler")
        counter["predicted_filler"] += int(predicted == "filler")
        counter["true_positive"] += int(actual == "filler" and predicted == "filler")
        counter["false_positive"] += int(actual != "filler" and predicted == "filler")
        counter["false_negative"] += int(actual == "filler" and predicted != "filler")

    return [
        {"target_label": target, "source_label": source, **dict(counter)}
        for (target, source), counter in sorted(groups.items())
    ]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_confusion_csv(path: Path, confusion: np.ndarray, labels: list[str]) -> None:
    rows = []
    for label, row in zip(labels, confusion.tolist()):
        rows.append(
            {
                "actual/predicted": label,
                **{predicted: int(value) for predicted, value in zip(labels, row)},
            }
        )
    write_csv(path, rows)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def require_matplotlib() -> Any:
    try:
        if "MPLCONFIGDIR" not in os.environ:
            mpl_config_dir = Path("tmp") / "matplotlib"
            mpl_config_dir.mkdir(parents=True, exist_ok=True)
            os.environ["MPLCONFIGDIR"] = str(mpl_config_dir)
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required for benchmark plots. Install the train/reporting "
            "dependencies with `uv sync --extra train`, or rerun with `--skip-plots` "
            "to generate only JSON and CSV outputs."
        ) from exc
    return plt


def _metric_from_summary(result: dict[str, Any], metric: str) -> float:
    return float(result["summary"][metric])


def _source_false_positive_totals(result: dict[str, Any]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for row in result.get("source_breakdown", []):
        count = int(row.get("false_positive", 0))
        if count <= 0:
            continue
        label = str(row.get("source_label", "unknown"))
        totals[label] = totals.get(label, 0) + count
    return totals


def _plot_metric_by_variant(
    plt: Any,
    plots_dir: Path,
    variant_results: list[dict[str, Any]],
) -> None:
    metric_names = ["window_filler_f1", "event_filler_f1"]
    x = np.arange(len(variant_results))
    width = 0.25
    plt.figure(figsize=(9, 4))
    for offset, metric in enumerate(metric_names):
        values = [_metric_from_summary(result, metric) for result in variant_results]
        plt.bar(x + (offset - 0.5) * width, values, width, label=metric)
    plt.xticks(x, [result.get("run_label", result["variant"]) for result in variant_results])
    plt.ylim(0, 1)
    plt.ylabel("F1")
    plt.title("Variant F1 comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "variant_f1_comparison.png", dpi=160)
    plt.savefig(plots_dir / "variant_f1_comparison.svg")
    plt.close()


def _plot_validation_live_gap(
    plt: Any,
    plots_dir: Path,
    variant_results: list[dict[str, Any]],
) -> None:
    labels = [result.get("run_label", result["variant"]) for result in variant_results]
    metrics = [
        ("validation_filler_f1", "centered validation"),
        ("window_filler_f1", "live windows"),
        ("event_filler_f1", "live events"),
    ]
    x = np.arange(len(variant_results))
    width = 0.22
    plt.figure(figsize=(9, 4.5))
    for offset, (metric, label) in enumerate(metrics):
        values = [_metric_from_summary(result, metric) for result in variant_results]
        plt.bar(x + (offset - 1) * width, values, width, label=label)
    plt.xticks(x, labels)
    plt.ylim(0, 1)
    plt.ylabel("F1")
    plt.title("Centered validation vs live-like evaluation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "validation_live_gap.png", dpi=160)
    plt.savefig(plots_dir / "validation_live_gap.svg")
    plt.close()


def _plot_event_error_counts(
    plt: Any,
    plots_dir: Path,
    variant_results: list[dict[str, Any]],
) -> None:
    labels = [result.get("run_label", result["variant"]) for result in variant_results]
    true_positives = [
        int(result["event_metrics"]["true_positives"]) for result in variant_results
    ]
    false_positives = [
        int(result["event_metrics"]["false_positives"]) for result in variant_results
    ]
    false_negatives = [
        int(result["event_metrics"]["false_negatives"]) for result in variant_results
    ]
    x = np.arange(len(variant_results))
    plt.figure(figsize=(9, 4.5))
    plt.bar(x, true_positives, label="true positives")
    plt.bar(x, false_positives, bottom=true_positives, label="false positives")
    bottoms = np.array(true_positives) + np.array(false_positives)
    plt.bar(x, false_negatives, bottom=bottoms, label="false negatives")
    plt.xticks(x, labels)
    plt.ylabel("Events")
    plt.title("Event detection counts at selected threshold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "event_error_counts.png", dpi=160)
    plt.savefig(plots_dir / "event_error_counts.svg")
    plt.close()


def _plot_event_threshold_curves(
    plt: Any,
    plots_dir: Path,
    variant_results: list[dict[str, Any]],
) -> None:
    plt.figure(figsize=(8, 4.5))
    for result in variant_results:
        label = result.get("run_label", result["variant"])
        sweep = result.get("event_threshold_sweep", [])
        if not sweep:
            continue
        plt.plot(
            [row["threshold"] for row in sweep],
            [row["f1"] for row in sweep],
            marker="o",
            label=label,
        )
    plt.xlabel("Filler threshold")
    plt.ylabel("Event F1")
    plt.ylim(0, 1)
    plt.title("Event F1 by threshold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "event_threshold_f1.png", dpi=160)
    plt.savefig(plots_dir / "event_threshold_f1.svg")
    plt.close()

    plt.figure(figsize=(7, 5))
    for result in variant_results:
        label = result.get("run_label", result["variant"])
        sweep = result.get("event_threshold_sweep", [])
        if not sweep:
            continue
        plt.plot(
            [row["recall"] for row in sweep],
            [row["precision"] for row in sweep],
            marker="o",
            label=label,
        )
    plt.xlabel("Event recall")
    plt.ylabel("Event precision")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.title("Event precision-recall tradeoff")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "event_precision_recall_tradeoff.png", dpi=160)
    plt.savefig(plots_dir / "event_precision_recall_tradeoff.svg")
    plt.close()


def _plot_source_false_positives(
    plt: Any,
    plots_dir: Path,
    variant_results: list[dict[str, Any]],
) -> None:
    labels = [result.get("run_label", result["variant"]) for result in variant_results]
    totals_by_result = [_source_false_positive_totals(result) for result in variant_results]
    ranked_sources = Counter()
    for totals in totals_by_result:
        ranked_sources.update(totals)
    sources = [source for source, _count in ranked_sources.most_common(4)]
    if not sources:
        return
    x = np.arange(len(variant_results))
    bottoms = np.zeros(len(variant_results), dtype=np.int64)
    plt.figure(figsize=(9, 4.5))
    for source in sources:
        values = np.array([totals.get(source, 0) for totals in totals_by_result])
        plt.bar(x, values, bottom=bottoms, label=source)
        bottoms += values
    other_values = np.array(
        [
            sum(count for source, count in totals.items() if source not in sources)
            for totals in totals_by_result
        ]
    )
    if np.any(other_values):
        plt.bar(x, other_values, bottom=bottoms, label="other")
    plt.xticks(x, labels)
    plt.ylabel("False-positive windows")
    plt.title("Window false positives by source label")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "source_false_positives.png", dpi=160)
    plt.savefig(plots_dir / "source_false_positives.svg")
    plt.close()


def _plot_tradeoff_scatters(
    plt: Any,
    plots_dir: Path,
    variant_results: list[dict[str, Any]],
    architecture_rows: list[dict[str, Any]],
) -> None:
    parameter_counts = {
        row["variant"]: int(row["trainable_parameters"]) for row in architecture_rows
    }
    labels = [result.get("run_label", result["variant"]) for result in variant_results]

    plt.figure(figsize=(7, 4.5))
    for label, result in zip(labels, variant_results):
        plt.scatter(
            _metric_from_summary(result, "windows_per_second"),
            _metric_from_summary(result, "event_filler_f1"),
            s=80,
        )
        plt.annotate(label, xy=(
            _metric_from_summary(result, "windows_per_second"),
            _metric_from_summary(result, "event_filler_f1"),
        ), xytext=(5, 5), textcoords="offset points")
    plt.xlabel("Windows per second")
    plt.ylabel("Event F1")
    plt.ylim(0, 1)
    plt.title("Inference speed vs event quality")
    plt.tight_layout()
    plt.savefig(plots_dir / "speed_vs_event_f1.png", dpi=160)
    plt.savefig(plots_dir / "speed_vs_event_f1.svg")
    plt.close()

    plt.figure(figsize=(7, 4.5))
    for label, result in zip(labels, variant_results):
        params = parameter_counts.get(result["variant"])
        if params is None:
            continue
        plt.scatter(params, _metric_from_summary(result, "event_filler_f1"), s=80)
        plt.annotate(
            label,
            xy=(params, _metric_from_summary(result, "event_filler_f1")),
            xytext=(5, 5),
            textcoords="offset points",
        )
    plt.xlabel("Trainable parameters")
    plt.ylabel("Event F1")
    plt.ylim(0, 1)
    plt.title("Model size vs event quality")
    plt.tight_layout()
    plt.savefig(plots_dir / "model_size_vs_event_f1.png", dpi=160)
    plt.savefig(plots_dir / "model_size_vs_event_f1.svg")
    plt.close()


def plot_outputs(
    run_dir: Path,
    variant_results: list[dict[str, Any]],
    distribution_rows: list[dict[str, Any]],
    architecture_rows: list[dict[str, Any]],
) -> None:
    plt = require_matplotlib()
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    for result in variant_results:
        label = result.get("run_label", result["variant"])
        history = result["history"]
        if history:
            epochs = [row["epoch"] for row in history]
            plt.figure(figsize=(8, 4))
            plt.plot(epochs, [row["train_loss"] for row in history], label="train loss")
            plt.plot(
                epochs,
                [row["validation"]["accuracy"] for row in history],
                label="validation accuracy",
            )
            plt.plot(
                epochs,
                [class_metric(row["validation"], "filler", "f1") for row in history],
                label="validation filler F1",
            )
            plt.xlabel("Epoch")
            plt.ylabel("Score / loss")
            plt.title(f"Training curves: {label}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(plots_dir / f"{label}_training_curves.png", dpi=160)
            plt.savefig(plots_dir / f"{label}_training_curves.svg")
            plt.close()

        confusion = np.array(result["window_confusion"], dtype=np.int64)
        labels = ["non_filler", "filler"]
        plt.figure(figsize=(5, 4))
        plt.imshow(confusion, cmap="Blues")
        plt.xticks(range(len(labels)), labels)
        plt.yticks(range(len(labels)), labels)
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title(f"Live-window confusion: {label}")
        for y in range(confusion.shape[0]):
            for x in range(confusion.shape[1]):
                plt.text(x, y, str(int(confusion[y, x])), ha="center", va="center")
        plt.colorbar(fraction=0.046, pad=0.04)
        plt.tight_layout()
        plt.savefig(plots_dir / f"{label}_live_confusion.png", dpi=160)
        plt.savefig(plots_dir / f"{label}_live_confusion.svg")
        plt.close()

        sweep = result["threshold_sweep"]
        plt.figure(figsize=(7, 4))
        thresholds = [row["threshold"] for row in sweep]
        for metric in ["precision", "recall", "f1"]:
            plt.plot(thresholds, [row[metric] for row in sweep], marker="o", label=metric)
        plt.xlabel("Filler threshold")
        plt.ylabel("Score")
        plt.ylim(0, 1)
        plt.title(f"Threshold sweep: {label}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(plots_dir / f"{label}_threshold_sweep.png", dpi=160)
        plt.savefig(plots_dir / f"{label}_threshold_sweep.svg")
        plt.close()

    _plot_metric_by_variant(plt, plots_dir, variant_results)
    _plot_validation_live_gap(plt, plots_dir, variant_results)
    _plot_event_error_counts(plt, plots_dir, variant_results)
    _plot_event_threshold_curves(plt, plots_dir, variant_results)
    _plot_source_false_positives(plt, plots_dir, variant_results)
    _plot_tradeoff_scatters(plt, plots_dir, variant_results, architecture_rows)

    plt.figure(figsize=(7, 4))
    plt.bar(
        [result.get("run_label", result["variant"]) for result in variant_results],
        [result["summary"]["event_false_positives_per_hour"] for result in variant_results],
    )
    plt.ylabel("False positives per hour")
    plt.title("Event false-positive rate")
    plt.tight_layout()
    plt.savefig(plots_dir / "false_positives_per_hour.png", dpi=160)
    plt.savefig(plots_dir / "false_positives_per_hour.svg")
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.bar(
        [result.get("run_label", result["variant"]) for result in variant_results],
        [result["summary"]["windows_per_second"] for result in variant_results],
    )
    plt.ylabel("Windows per second")
    plt.title("Inference throughput")
    plt.tight_layout()
    plt.savefig(plots_dir / "inference_throughput.png", dpi=160)
    plt.savefig(plots_dir / "inference_throughput.svg")
    plt.close()

    if distribution_rows:
        labels = [row["label"] for row in distribution_rows]
        values = [row["count"] for row in distribution_rows]
        plt.figure(figsize=(8, 4))
        plt.bar(labels, values)
        plt.xticks(rotation=35, ha="right")
        plt.ylabel("Annotated events")
        plt.title("Evaluation split source-label distribution")
        plt.tight_layout()
        plt.savefig(plots_dir / "source_label_distribution.png", dpi=160)
        plt.savefig(plots_dir / "source_label_distribution.svg")
        plt.close()


def default_thresholds() -> list[float]:
    return [round(value, 2) for value in np.linspace(0.1, 0.9, 9).tolist()]


def evaluate_variant_live(
    *,
    model_path: Path,
    dataset_root: Path,
    split: str,
    threshold: float,
    thresholds: list[float],
    hop_seconds: float,
    cooldown_seconds: float,
    event_tolerance_seconds: float,
    episode_limit: int | None,
    max_windows: int | None,
) -> dict[str, Any]:
    torch = import_torch()
    labels = load_labels(model_path)
    normalization = load_feature_normalization(model_path)
    model = torch.jit.load(str(model_path))
    model.eval()

    annotations = read_annotations(dataset_root, split=split)
    annotations_by_episode: dict[str, list[Annotation]] = defaultdict(list)
    for annotation in annotations:
        annotations_by_episode[annotation.episode].append(annotation)

    episodes = collect_episode_inputs(dataset_root, split=split)
    if episode_limit is not None:
        episodes = episodes[:episode_limit]
    if not episodes:
        raise ValueError(f"No full episode WAV files found for split {split!r}.")

    all_windows: list[WindowResult] = []
    runtime_rows: list[dict[str, Any]] = []
    remaining_window_limit = max_windows
    evaluated_episode_names: set[str] = set()
    for episode in episodes:
        episode_max_windows = remaining_window_limit
        windows, runtime = classify_episode_windows(
            model=model,
            labels=labels,
            normalization=normalization,
            episode_input=episode,
            annotations=annotations_by_episode.get(episode.episode, []),
            threshold=threshold,
            hop_seconds=hop_seconds,
            max_windows=episode_max_windows,
        )
        all_windows.extend(windows)
        if windows:
            evaluated_episode_names.add(episode.episode)
        runtime_rows.append({"episode": episode.episode, **runtime})
        if remaining_window_limit is not None:
            remaining_window_limit -= len(windows)
            if remaining_window_limit <= 0:
                break

    evaluated_seconds = sum(row["evaluated_audio_seconds"] for row in runtime_rows)
    evaluated_hours = evaluated_seconds / 3600.0
    confusion, window_metrics = window_confusion(all_windows, threshold=threshold)
    sweep = threshold_sweep(all_windows, thresholds, evaluated_hours=evaluated_hours)
    event_sweep = event_threshold_sweep(
        all_windows,
        thresholds,
        annotations_by_episode,
        cooldown_seconds=cooldown_seconds,
        tolerance_seconds=event_tolerance_seconds,
        evaluated_episodes=evaluated_episode_names,
        evaluated_hours=evaluated_hours,
    )
    predicted_events = events_from_windows(
        all_windows,
        threshold=threshold,
        cooldown_seconds=cooldown_seconds,
    )
    event_report = event_metrics(
        predicted_events,
        annotations_by_episode,
        tolerance_seconds=event_tolerance_seconds,
        evaluated_episodes=evaluated_episode_names,
        evaluated_hours=evaluated_hours,
    )

    return {
        "labels": labels,
        "window_count": len(all_windows),
        "evaluated_audio_seconds": evaluated_seconds,
        "runtime": runtime_rows,
        "window_confusion": confusion.tolist(),
        "window_metrics": window_metrics,
        "threshold_sweep": sweep,
        "event_threshold_sweep": event_sweep,
        "event_metrics": {
            key: value for key, value in event_report.items() if key != "matched_events"
        },
        "matched_events": event_report["matched_events"],
        "source_breakdown": source_breakdown(all_windows, threshold=threshold),
    }


def ensure_manifest(manifest_path: Path, dataset_root: Path) -> None:
    if manifest_path.exists():
        return
    rows, _report = build_manifest(dataset_root)
    write_manifest(rows, manifest_path)


def aggregate_summary_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_variant[row["variant"]].append(row)

    aggregate_rows: list[dict[str, Any]] = []
    for variant, variant_rows in sorted(by_variant.items()):
        aggregate: dict[str, Any] = {
            "variant": variant,
            "seeds": len(variant_rows),
            "seed_values": ",".join(str(row["seed"]) for row in variant_rows),
        }
        numeric_keys = sorted(
            key
            for key, value in variant_rows[0].items()
            if key != "seed" and type(value) in {int, float}
        )
        for key in numeric_keys:
            values = np.array([float(row[key]) for row in variant_rows], dtype=np.float64)
            aggregate[f"{key}_mean"] = float(values.mean())
            aggregate[f"{key}_std"] = float(values.std())
        aggregate_rows.append(aggregate)
    return aggregate_rows


def _variant_seed_dir(run_dir: Path, variant: str, seed: int, *, multi_seed: bool) -> Path:
    variant_dir = run_dir / "variants" / variant
    if multi_seed:
        return variant_dir / f"seed-{seed}"
    return variant_dir


def _source_variant_seed_dir(source_run: Path, variant: str, seed: int) -> Path:
    seeded_dir = source_run / "variants" / variant / f"seed-{seed}"
    if seeded_dir.exists():
        return seeded_dir
    return source_run / "variants" / variant


def _run_label(variant: str, seed: int, *, multi_seed: bool) -> str:
    if multi_seed:
        return f"{variant}_seed{seed}"
    return variant


def _provided_option_names(argv: list[str] | None) -> set[str]:
    tokens = sys.argv[1:] if argv is None else argv
    names: set[str] = set()
    for token in tokens:
        if not token.startswith("--"):
            continue
        option = token[2:].split("=", maxsplit=1)[0]
        names.add(option)
    return names


def apply_profile(args: argparse.Namespace, provided_options: set[str]) -> argparse.Namespace:
    if args.profile is None:
        return args
    profile = BENCHMARK_PROFILES[args.profile]
    provided_fields = {
        PROFILE_OPTION_FIELDS[option]
        for option in provided_options
        if option in PROFILE_OPTION_FIELDS
    }
    for field, value in profile.items():
        if field not in provided_fields:
            setattr(args, field, value)
    return args


def _write_live_outputs(variant_dir: Path, live: dict[str, Any]) -> None:
    variant_dir.mkdir(parents=True, exist_ok=True)
    write_json(variant_dir / "live_metrics.json", live)
    write_csv(variant_dir / "threshold_sweep.csv", live["threshold_sweep"])
    write_csv(variant_dir / "event_threshold_sweep.csv", live["event_threshold_sweep"])
    write_csv(variant_dir / "source_breakdown.csv", live["source_breakdown"])
    write_csv(variant_dir / "runtime.csv", live["runtime"])
    write_csv(variant_dir / "matched_events.csv", live["matched_events"])
    write_confusion_csv(
        variant_dir / "live_confusion.csv",
        np.array(live["window_confusion"], dtype=np.int64),
        ["non_filler", "filler"],
    )


def _summary_from_live(
    *,
    base_summary: dict[str, Any],
    variant: str,
    seed: int,
    run_label: str,
    model_path: Path,
    live: dict[str, Any],
) -> dict[str, Any]:
    summary = {
        key: value
        for key, value in base_summary.items()
        if key
        not in {
            "window_filler_precision",
            "window_filler_recall",
            "window_filler_f1",
            "event_filler_precision",
            "event_filler_recall",
            "event_filler_f1",
            "event_false_positives_per_hour",
            "windows_per_second",
            "evaluated_audio_seconds",
            "window_count",
            "model_path",
            "run_label",
            "seed",
            "variant",
        }
    }
    summary.update(
        {
            "variant": variant,
            "seed": seed,
            "run_label": run_label,
            "model_path": str(model_path),
            "window_filler_precision": class_metric(
                live["window_metrics"], "filler", "precision"
            ),
            "window_filler_recall": class_metric(live["window_metrics"], "filler", "recall"),
            "window_filler_f1": class_metric(live["window_metrics"], "filler", "f1"),
            "event_filler_precision": live["event_metrics"]["precision"],
            "event_filler_recall": live["event_metrics"]["recall"],
            "event_filler_f1": live["event_metrics"]["f1"],
            "event_false_positives_per_hour": live["event_metrics"][
                "false_positives_per_hour"
            ],
            "windows_per_second": sum(row["windows"] for row in live["runtime"])
            / max(sum(row["inference_seconds"] for row in live["runtime"]), 1e-12),
            "evaluated_audio_seconds": live["evaluated_audio_seconds"],
            "window_count": live["window_count"],
        }
    )
    return summary


def _variant_result(
    *,
    variant: str,
    run_label: str,
    history: list[dict[str, Any]],
    live: dict[str, Any],
    summary: dict[str, Any],
) -> dict[str, Any]:
    return {
        "variant": variant,
        "run_label": run_label,
        "history": history,
        "threshold_sweep": live["threshold_sweep"],
        "event_threshold_sweep": live["event_threshold_sweep"],
        "event_metrics": live["event_metrics"],
        "source_breakdown": live["source_breakdown"],
        "window_confusion": live["window_confusion"],
        "summary": summary,
    }


def _seeds_for_run(args: argparse.Namespace, source_config: dict[str, Any] | None) -> list[int]:
    if "seeds" in args.provided_options:
        return list(args.seeds or [])
    if "seed" in args.provided_options:
        return [args.seed]
    if source_config is not None:
        source_seeds = source_config.get("seeds")
        if source_seeds:
            return [int(seed) for seed in source_seeds]
        if source_config.get("seed") is not None:
            return [int(source_config["seed"])]
    return args.seeds or [args.seed]


def _arg_or_source(
    args: argparse.Namespace,
    source_config: dict[str, Any] | None,
    *,
    option: str,
    attr: str,
    source_key: str,
    convert: Any | None = None,
) -> Any:
    if option in args.provided_options or source_config is None or source_key not in source_config:
        return getattr(args, attr)
    value = source_config[source_key]
    if convert is not None and value is not None:
        return convert(value)
    return value


def run_benchmark(args: argparse.Namespace) -> Path:
    if not args.skip_plots:
        require_matplotlib()

    source_config = None
    if args.reuse_run is not None:
        source_config = read_json(args.reuse_run / "config.json")

    mode = _arg_or_source(
        args,
        source_config,
        option="mode",
        attr="mode",
        source_key="mode",
    )
    epochs = _arg_or_source(
        args,
        source_config,
        option="epochs",
        attr="epochs",
        source_key="epochs",
    )
    epochs = epochs if epochs is not None else (1 if mode == "smoke" else 20)
    train_limit_value = _arg_or_source(
        args,
        source_config,
        option="train-limit",
        attr="train_limit",
        source_key="train_limit",
    )
    train_limit = train_limit_value if train_limit_value is not None else (
        96 if mode == "smoke" else None
    )
    validation_limit_value = _arg_or_source(
        args,
        source_config,
        option="validation-limit",
        attr="validation_limit",
        source_key="validation_limit",
    )
    validation_limit = validation_limit_value if validation_limit_value is not None else (
        48 if mode == "smoke" else None
    )
    episode_limit_value = _arg_or_source(
        args,
        source_config,
        option="eval-episode-limit",
        attr="eval_episode_limit",
        source_key="episode_limit",
    )
    episode_limit = episode_limit_value if episode_limit_value is not None else (
        1 if mode == "smoke" else None
    )
    max_windows_value = _arg_or_source(
        args,
        source_config,
        option="eval-window-limit",
        attr="eval_window_limit",
        source_key="eval_window_limit",
    )
    max_windows = max_windows_value if max_windows_value is not None else (
        80 if mode == "smoke" else None
    )
    run_id = args.run_name or f"{datetime.now():%Y%m%d-%H%M%S}_{mode}_benchmark"
    run_dir = unique_run_dir(args.output_root, run_id)
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = _arg_or_source(
        args,
        source_config,
        option="manifest",
        attr="manifest",
        source_key="manifest",
        convert=Path,
    )
    dataset_root = _arg_or_source(
        args,
        source_config,
        option="dataset-root",
        attr="dataset_root",
        source_key="dataset_root",
        convert=Path,
    )
    eval_split = _arg_or_source(
        args,
        source_config,
        option="eval-split",
        attr="eval_split",
        source_key="split",
    )
    filler_threshold = _arg_or_source(
        args,
        source_config,
        option="filler-threshold",
        attr="filler_threshold",
        source_key="threshold",
    )
    hop_seconds = _arg_or_source(
        args,
        source_config,
        option="hop-seconds",
        attr="hop_seconds",
        source_key="hop_seconds",
    )
    cooldown_seconds = _arg_or_source(
        args,
        source_config,
        option="cooldown-seconds",
        attr="cooldown_seconds",
        source_key="cooldown_seconds",
    )
    event_tolerance_seconds = _arg_or_source(
        args,
        source_config,
        option="event-tolerance-seconds",
        attr="event_tolerance_seconds",
        source_key="event_tolerance_seconds",
    )
    ensure_manifest(manifest, dataset_root)

    thresholds = _arg_or_source(
        args,
        source_config,
        option="thresholds",
        attr="thresholds",
        source_key="thresholds",
    ) or default_thresholds()
    seeds = _seeds_for_run(args, source_config)
    multi_seed = len(seeds) > 1
    config = {
        "command": " ".join(sys.argv),
        "reuse_run": str(args.reuse_run) if args.reuse_run is not None else None,
        "profile": args.profile,
        "mode": mode,
        "manifest": str(manifest),
        "manifest_sha256": file_sha256(manifest),
        "dataset_root": str(dataset_root),
        "split": eval_split,
        "variants": args.variants,
        "epochs": epochs,
        "train_limit": train_limit,
        "validation_limit": validation_limit,
        "episode_limit": episode_limit,
        "eval_window_limit": max_windows,
        "threshold": filler_threshold,
        "thresholds": thresholds,
        "hop_seconds": hop_seconds,
        "cooldown_seconds": cooldown_seconds,
        "event_tolerance_seconds": event_tolerance_seconds,
        "seed": args.seed,
        "seeds": seeds,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "optimizer": args.optimizer,
        "weight_decay": args.weight_decay,
        "lr_scheduler": args.lr_scheduler,
        "lr_scheduler_patience": args.lr_patience,
        "lr_scheduler_factor": args.lr_factor,
        "min_lr": args.min_lr,
        "device": args.device,
        "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_min_delta": args.min_delta,
    }
    write_json(run_dir / "config.json", config)

    distribution = Counter(
        annotation.source_label
        for annotation in read_annotations(dataset_root, split=eval_split)
        if annotation.target_label is not None
    )
    distribution_rows = [
        {"label": label, "count": count} for label, count in sorted(distribution.items())
    ]
    write_csv(run_dir / "source_label_distribution.csv", distribution_rows)

    architecture_rows = [architecture_summary(variant) for variant in args.variants]
    write_csv(
        run_dir / "architecture_summary.csv",
        [
            {
                "variant": row["variant"],
                "labels": ",".join(row["labels"]),
                "input_shape": "x".join(str(part) for part in row["input_shape"]),
                "trainable_parameters": row["trainable_parameters"],
            }
            for row in architecture_rows
        ],
    )
    write_json(run_dir / "architecture_summary.json", architecture_rows)

    variant_results: list[dict[str, Any]] = []
    for variant in args.variants:
        for seed in seeds:
            variant_dir = _variant_seed_dir(run_dir, variant, seed, multi_seed=multi_seed)
            model_name = f"filler-{variant}"
            run_label = _run_label(variant, seed, multi_seed=multi_seed)
            if args.reuse_run is None:
                model_path = variant_dir / "artifacts" / "best.pt"
                result = train(
                    manifest,
                    model_path,
                    limit=train_limit,
                    validation_limit=validation_limit,
                    epochs=epochs,
                    batch_size=args.batch_size,
                    learning_rate=args.learning_rate,
                    optimizer_name=args.optimizer,
                    weight_decay=args.weight_decay,
                    lr_scheduler=args.lr_scheduler,
                    lr_scheduler_patience=args.lr_patience,
                    lr_scheduler_factor=args.lr_factor,
                    min_lr=args.min_lr,
                    seed=seed,
                    feature_cache_dir=None if args.no_feature_cache else args.feature_cache_dir,
                    run_dir=variant_dir,
                    run_id=run_label,
                    purpose=f"benchmark-{mode}",
                    dataset_name="PodcastFillers",
                    dataset_scope=f"{mode}-clips",
                    model_name=model_name,
                    model_variant=variant,
                    notes=f"Benchmark suite run at {run_dir}",
                    progress=args.progress,
                    device=args.device,
                    early_stopping_patience=args.early_stopping_patience,
                    early_stopping_min_delta=args.min_delta,
                )
                history = result.history
                base_summary = {
                    "train_rows": result.train_rows,
                    "validation_rows": result.validation_rows,
                    "epochs_completed": result.epochs_completed,
                    "best_epoch": result.best_epoch,
                    "stopped_early": result.stopped_early,
                    "validation_filler_f1": class_metric(result.best_metrics, "filler", "f1"),
                    "validation_accuracy": result.best_metrics["accuracy"],
                }
            else:
                source_variant_dir = _source_variant_seed_dir(args.reuse_run, variant, seed)
                model_path = source_variant_dir / "artifacts" / "best.pt"
                if not model_path.exists():
                    raise FileNotFoundError(f"Missing reusable model artifact: {model_path}")
                source_summary_path = source_variant_dir / "summary.json"
                if not source_summary_path.exists():
                    raise FileNotFoundError(f"Missing reusable summary: {source_summary_path}")
                base_summary = read_json(source_summary_path)
                history_path = source_variant_dir / "metrics" / "history.json"
                history = read_json(history_path) if history_path.exists() else []

            live = evaluate_variant_live(
                model_path=model_path,
                dataset_root=dataset_root,
                split=eval_split,
                threshold=filler_threshold,
                thresholds=thresholds,
                hop_seconds=hop_seconds,
                cooldown_seconds=cooldown_seconds,
                event_tolerance_seconds=event_tolerance_seconds,
                episode_limit=episode_limit,
                max_windows=max_windows,
            )
            _write_live_outputs(variant_dir, live)
            summary = _summary_from_live(
                base_summary=base_summary,
                variant=variant,
                seed=seed,
                run_label=run_label,
                model_path=model_path,
                live=live,
            )
            write_json(variant_dir / "summary.json", summary)
            variant_results.append(
                _variant_result(
                    variant=variant,
                    run_label=run_label,
                    history=history,
                    live=live,
                    summary=summary,
                )
            )

    summary_rows = [result["summary"] for result in variant_results]
    write_csv(run_dir / "summary_metrics.csv", summary_rows)
    write_json(run_dir / "summary_metrics.json", summary_rows)
    aggregate_rows = aggregate_summary_rows(summary_rows)
    write_csv(run_dir / "aggregate_metrics.csv", aggregate_rows)
    write_json(run_dir / "aggregate_metrics.json", aggregate_rows)
    write_json(run_dir / "variant_results.json", variant_results)
    if not args.skip_plots:
        plot_outputs(run_dir, variant_results, distribution_rows, architecture_rows)
    print(json.dumps({"run_dir": str(run_dir), "variants": args.variants}, indent=2))
    return run_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate filler model variants with live-like episode windows."
    )
    parser.add_argument("--dataset-root", type=Path, default=Paths().dataset_root)
    parser.add_argument("--manifest", type=Path, default=Paths().manifest)
    parser.add_argument("--output-root", type=Path, default=Path("reports/benchmarks"))
    parser.add_argument("--run-name")
    parser.add_argument(
        "--reuse-run",
        type=Path,
        help="Evaluate and report from an existing benchmark run without retraining.",
    )
    parser.add_argument("--profile", choices=PROFILE_CHOICES)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=MODEL_VARIANTS,
        default=list(MODEL_VARIANTS),
    )
    parser.add_argument("--eval-split", default="test")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--eval-episode-limit", type=int)
    parser.add_argument("--eval-window-limit", type=int)
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        help="Pass patience-based early stopping through to every variant training run.",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=0.0,
        help=(
            "Minimum validation filler F1 gap before accuracy is no longer treated "
            "as a tie-breaker."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--optimizer", choices=OPTIMIZER_CHOICES, default="adam")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lr-scheduler", choices=LR_SCHEDULER_CHOICES, default="none")
    parser.add_argument("--lr-patience", type=int, default=3)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="cpu")
    parser.add_argument("--progress", choices=PROGRESS_MODES, default="auto")
    parser.add_argument(
        "--feature-cache-dir",
        type=Path,
        default=Path("data/processed/feature_cache"),
    )
    parser.add_argument("--no-feature-cache", action="store_true")
    parser.add_argument("--hop-seconds", type=float, default=DEFAULT_HOP_SECONDS)
    parser.add_argument("--filler-threshold", type=float, default=DEFAULT_FILLER_THRESHOLD)
    parser.add_argument("--cooldown-seconds", type=float, default=DEFAULT_FILLER_COOLDOWN_SECONDS)
    parser.add_argument("--event-tolerance-seconds", type=float, default=1.0)
    parser.add_argument("--thresholds", type=float, nargs="+")
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args(argv)
    args.provided_options = _provided_option_names(argv)
    return apply_profile(args, args.provided_options)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
