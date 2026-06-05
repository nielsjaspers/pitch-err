from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np

from .config import LABEL_TO_INDEX, TARGET_LABELS
from .dataset import ManifestRow, read_manifest
from .features import features_for_file
from .model import build_cnn, import_torch, save_label_sidecar


class ClipDataset:
    def __init__(self, rows: list[ManifestRow]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        features = features_for_file(Path(row.clip_path))
        label = LABEL_TO_INDEX[row.target_label]
        return features[None, :, :], label


def _batch(items):
    torch = import_torch()
    xs, ys = zip(*items)
    return torch.tensor(np.stack(xs), dtype=torch.float32), torch.tensor(ys, dtype=torch.long)


def train(
    manifest_path: Path,
    output_path: Path,
    *,
    limit: int | None = None,
    epochs: int = 5,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    seed: int = 13,
) -> None:
    torch = import_torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    rows = [row for row in read_manifest(manifest_path) if row.split == "train"]
    random.shuffle(rows)
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError("No training rows found in manifest.")

    dataset = ClipDataset(rows)
    model = build_cnn(num_classes=len(TARGET_LABELS))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = torch.nn.CrossEntropyLoss()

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
        print(f"epoch={epoch + 1} loss={total_loss / max(total, 1):.4f}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    example = torch.zeros(1, 1, 64, 98, dtype=torch.float32)
    traced = torch.jit.trace(model, example)
    traced.save(str(output_path))
    save_label_sidecar(output_path)
    print(f"Wrote TorchScript model to {output_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a small CNN on PodcastFillers clips.")
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    parser.add_argument("--output", type=Path, default=Path("models/filler_cnn.pt"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    args = parser.parse_args(argv)

    train(
        args.manifest,
        args.output,
        limit=args.limit,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
