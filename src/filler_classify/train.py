from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path
from typing import Any

import numpy as np

from .config import LABEL_TO_INDEX, TARGET_LABELS
from .dataset import ManifestRow, read_manifest
from .features import (
    FeatureCache,
    FeatureNormalization,
    compute_feature_normalization,
    features_for_file,
    normalize_feature,
    save_feature_normalization,
)
from .metrics import class_metric, classification_metrics
from .model import build_cnn, import_torch, save_label_sidecar


class ClipDataset:
    def __init__(
        self,
        rows: list[ManifestRow],
        *,
        feature_cache: FeatureCache | None = None,
        normalization: FeatureNormalization | None = None,
    ):
        self.rows = rows
        self.feature_cache = feature_cache
        self.normalization = normalization

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        features = normalize_feature(_features_for_row(row, self.feature_cache), self.normalization)
        label = LABEL_TO_INDEX[row.target_label]
        return features[None, :, :], label


def _batch(items):
    torch = import_torch()
    xs, ys = zip(*items)
    return torch.tensor(np.stack(xs), dtype=torch.float32), torch.tensor(ys, dtype=torch.long)


def _features_for_row(row: ManifestRow, feature_cache: FeatureCache | None) -> np.ndarray:
    path = Path(row.clip_path)
    if feature_cache is None:
        return features_for_file(path)
    return feature_cache.load_or_compute(path)


def _features_for_rows(rows: list[ManifestRow], feature_cache: FeatureCache | None):
    for row in rows:
        yield _features_for_row(row, feature_cache)


def _validation_metrics(
    model: Any,
    rows: list[ManifestRow],
    *,
    feature_cache: FeatureCache | None,
    normalization: FeatureNormalization,
) -> dict[str, Any]:
    torch = import_torch()
    confusion = np.zeros((len(TARGET_LABELS), len(TARGET_LABELS)), dtype=np.int64)
    model.eval()
    with torch.no_grad():
        for row in rows:
            true_index = LABEL_TO_INDEX[row.target_label]
            feature = normalize_feature(_features_for_row(row, feature_cache), normalization)
            x = torch.tensor(feature[None, None, :, :], dtype=torch.float32)
            logits = model(x)
            pred_index = int(torch.argmax(logits, dim=1).item())
            confusion[true_index, pred_index] += 1

    metrics = classification_metrics(confusion, TARGET_LABELS)
    metrics["rows"] = len(rows)
    return metrics


def _is_better_validation_score(
    candidate_metrics: dict[str, Any],
    best_metrics: dict[str, Any] | None,
) -> bool:
    if best_metrics is None:
        return True

    candidate_filler_f1 = class_metric(candidate_metrics, "filler", "f1")
    best_filler_f1 = class_metric(best_metrics, "filler", "f1")
    if candidate_filler_f1 != best_filler_f1:
        return candidate_filler_f1 > best_filler_f1
    return float(candidate_metrics["accuracy"]) > float(best_metrics["accuracy"])


def train(
    manifest_path: Path,
    output_path: Path,
    *,
    limit: int | None = None,
    epochs: int = 5,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    seed: int = 13,
    feature_cache_dir: Path | None = Path("data/processed/feature_cache"),
) -> None:
    torch = import_torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    manifest_rows = read_manifest(manifest_path)
    rows = [row for row in manifest_rows if row.split == "train"]
    validation_rows = [row for row in manifest_rows if row.split == "validation"]
    random.shuffle(rows)
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError("No training rows found in manifest.")
    if not validation_rows:
        raise ValueError("No validation rows found in manifest.")

    feature_cache = FeatureCache(feature_cache_dir) if feature_cache_dir is not None else None
    normalization = compute_feature_normalization(_features_for_rows(rows, feature_cache))
    dataset = ClipDataset(rows, feature_cache=feature_cache, normalization=normalization)
    model = build_cnn(num_classes=len(TARGET_LABELS))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = torch.nn.CrossEntropyLoss()
    best_state_dict: dict[str, Any] | None = None
    best_metrics: dict[str, Any] | None = None
    best_epoch = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total = 0
        indices = list(range(len(dataset)))
        random.shuffle(indices)
        for start in range(0, len(indices), batch_size):
            batch = _batch([dataset[index] for index in indices[start : start + batch_size]])
            x, y = batch
            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(y)
            total += len(y)

        validation_metrics = _validation_metrics(
            model,
            validation_rows,
            feature_cache=feature_cache,
            normalization=normalization,
        )
        filler_precision = class_metric(validation_metrics, "filler", "precision")
        filler_recall = class_metric(validation_metrics, "filler", "recall")
        filler_f1 = class_metric(validation_metrics, "filler", "f1")
        if _is_better_validation_score(validation_metrics, best_metrics):
            best_state_dict = copy.deepcopy(model.state_dict())
            best_metrics = validation_metrics
            best_epoch = epoch + 1
        print(
            f"epoch={epoch + 1} "
            f"loss={total_loss / max(total, 1):.4f} "
            f"val_accuracy={validation_metrics['accuracy']:.4f} "
            f"val_filler_precision={filler_precision:.4f} "
            f"val_filler_recall={filler_recall:.4f} "
            f"val_filler_f1={filler_f1:.4f}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if best_state_dict is None or best_metrics is None:
        raise RuntimeError("Training finished without a best validation checkpoint.")
    model.load_state_dict(best_state_dict)
    model.eval()
    example = torch.zeros(1, 1, 64, 98, dtype=torch.float32)
    traced = torch.jit.trace(model, example)
    traced.save(str(output_path))
    save_label_sidecar(output_path)
    save_feature_normalization(output_path, normalization)
    print(
        f"Selected epoch {best_epoch} with "
        f"val_filler_f1={class_metric(best_metrics, 'filler', 'f1'):.4f} "
        f"val_accuracy={best_metrics['accuracy']:.4f}"
    )
    print(f"Wrote TorchScript model to {output_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a small CNN on PodcastFillers clips.")
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    parser.add_argument("--output", type=Path, default=Path("models/filler_cnn.pt"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--feature-cache-dir",
        type=Path,
        default=Path("data/processed/feature_cache"),
    )
    parser.add_argument("--no-feature-cache", action="store_true")
    args = parser.parse_args(argv)

    train(
        args.manifest,
        args.output,
        limit=args.limit,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        feature_cache_dir=None if args.no_feature_cache else args.feature_cache_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
