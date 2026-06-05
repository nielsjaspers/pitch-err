from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import TARGET_LABELS


def import_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Torch is required for training and model inference. Install it with "
            "`uv sync --extra train`."
        ) from exc
    return torch


def build_cnn(num_classes: int = len(TARGET_LABELS)):
    torch = import_torch()
    nn = torch.nn
    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(64, num_classes),
    )


def save_label_sidecar(model_path: Path, labels: tuple[str, ...] = TARGET_LABELS) -> None:
    sidecar = Path(str(model_path) + ".labels.json")
    sidecar.write_text(json.dumps({"labels": list(labels)}, indent=2), encoding="utf-8")


def load_labels(model_path: Path) -> list[str]:
    sidecar = Path(str(model_path) + ".labels.json")
    if sidecar.exists():
        return json.loads(sidecar.read_text(encoding="utf-8"))["labels"]
    return list(TARGET_LABELS)
