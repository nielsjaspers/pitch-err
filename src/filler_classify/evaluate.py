from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .config import LABEL_TO_INDEX, TARGET_LABELS
from .dataset import read_manifest
from .features import features_for_file
from .model import import_torch, load_labels


def _predict(model, feature: np.ndarray) -> int:
    torch = import_torch()
    with torch.no_grad():
        x = torch.tensor(feature[None, None, :, :], dtype=torch.float32)
        logits = model(x)
        return int(torch.argmax(logits, dim=1).item())


def evaluate(manifest_path: Path, model_path: Path, output_dir: Path, *, split: str = "test", limit: int | None = None) -> None:
    torch = import_torch()
    labels = load_labels(model_path)
    model = torch.jit.load(str(model_path))
    model.eval()

    rows = [row for row in read_manifest(manifest_path) if row.split == split]
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"No rows found for split {split!r}.")

    confusion = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for row in rows:
        true_index = LABEL_TO_INDEX[row.target_label]
        pred_index = _predict(model, features_for_file(Path(row.clip_path)))
        confusion[true_index, pred_index] += 1

    metrics: dict[str, object] = {"split": split, "rows": len(rows), "labels": labels, "per_class": {}}
    correct = int(np.trace(confusion))
    metrics["accuracy"] = correct / max(int(confusion.sum()), 1)

    for index, label in enumerate(labels):
        tp = int(confusion[index, index])
        fp = int(confusion[:, index].sum() - tp)
        fn = int(confusion[index, :].sum() - tp)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        metrics["per_class"][label] = {"precision": precision, "recall": recall, "f1": f1, "support": int(confusion[index, :].sum())}

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{split}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (output_dir / f"{split}_confusion.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["actual/predicted", *labels])
        for label, row in zip(labels, confusion.tolist()):
            writer.writerow([label, *row])

    prediction_counts = Counter({labels[index]: int(confusion[:, index].sum()) for index in range(len(labels))})
    print(json.dumps({"accuracy": metrics["accuracy"], "predictions": dict(prediction_counts)}, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a trained filler classifier.")
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/metrics"))
    args = parser.parse_args(argv)
    evaluate(args.manifest, args.model, args.output_dir, split=args.split, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
