from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .dataset import read_manifest
from .events import DEFAULT_FILLER_THRESHOLD, prediction_from_probabilities
from .features import features_for_file, load_feature_normalization, normalize_feature
from .metrics import class_metric, classification_metrics
from .model import import_torch, label_for_loaded_labels, load_labels


def _predict(
    model,
    feature: np.ndarray,
    labels: list[str],
    *,
    filler_threshold: float,
) -> int:
    torch = import_torch()
    with torch.no_grad():
        x = torch.tensor(feature[None, None, :, :], dtype=torch.float32)
        logits = model(x)
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()[0]
    prediction = prediction_from_probabilities(
        timestamp_seconds=0.0,
        labels=labels,
        probabilities=probabilities,
        filler_threshold=filler_threshold,
    )
    return labels.index(prediction.label)


def evaluate(
    manifest_path: Path,
    model_path: Path,
    output_dir: Path,
    *,
    split: str = "test",
    limit: int | None = None,
    filler_threshold: float = DEFAULT_FILLER_THRESHOLD,
) -> None:
    torch = import_torch()
    labels = load_labels(model_path)
    normalization = load_feature_normalization(model_path)
    model = torch.jit.load(str(model_path))
    model.eval()

    rows = [row for row in read_manifest(manifest_path) if row.split == split]
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"No rows found for split {split!r}.")

    confusion = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for row in rows:
        true_index = labels.index(label_for_loaded_labels(row.target_label, labels))
        pred_index = _predict(
            model,
            normalize_feature(features_for_file(Path(row.clip_path)), normalization),
            labels,
            filler_threshold=filler_threshold,
        )
        confusion[true_index, pred_index] += 1

    metrics = classification_metrics(confusion, labels)
    metrics["split"] = split
    metrics["rows"] = len(rows)
    metrics["filler_threshold"] = filler_threshold

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{split}_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    with (output_dir / f"{split}_confusion.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["actual/predicted", *labels])
        for label, row in zip(labels, confusion.tolist()):
            writer.writerow([label, *row])

    prediction_counts = Counter(
        {labels[index]: int(confusion[:, index].sum()) for index in range(len(labels))}
    )
    print(
        json.dumps(
            {
                "accuracy": metrics["accuracy"],
                "filler_precision": class_metric(metrics, "filler", "precision"),
                "filler_recall": class_metric(metrics, "filler", "recall"),
                "filler_f1": class_metric(metrics, "filler", "f1"),
                "filler_threshold": filler_threshold,
                "predictions": dict(prediction_counts),
            },
            indent=2,
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a trained filler classifier.")
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/metrics"))
    parser.add_argument("--filler-threshold", type=float, default=DEFAULT_FILLER_THRESHOLD)
    args = parser.parse_args(argv)
    evaluate(
        args.manifest,
        args.model,
        args.output_dir,
        split=args.split,
        limit=args.limit,
        filler_threshold=args.filler_threshold,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
