from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import TARGET_LABELS

BASELINE_VARIANT = "baseline3"
BINARY_VARIANT = "binary"
STRONG_CNN_VARIANT = "strong_cnn"
MODEL_VARIANTS = (BASELINE_VARIANT, BINARY_VARIANT, STRONG_CNN_VARIANT)
BINARY_LABELS = ("filler", "non_filler")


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


def build_strong_cnn(num_classes: int = len(TARGET_LABELS)):
    torch = import_torch()
    nn = torch.nn
    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.Conv2d(16, 16, kernel_size=3, padding=1),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Dropout2d(0.10),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.Conv2d(64, 96, kernel_size=3, padding=1),
        nn.BatchNorm2d(96),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((4, 4)),
        nn.Flatten(),
        nn.Linear(96 * 4 * 4, 128),
        nn.ReLU(),
        nn.Dropout(0.25),
        nn.Linear(128, num_classes),
    )


def build_model(variant: str = BASELINE_VARIANT, *, num_classes: int = len(TARGET_LABELS)):
    if variant in {BASELINE_VARIANT, BINARY_VARIANT}:
        return build_cnn(num_classes=num_classes)
    if variant == STRONG_CNN_VARIANT:
        return build_strong_cnn(num_classes=num_classes)
    raise ValueError(f"Unsupported model variant: {variant}")


def labels_for_variant(variant: str) -> tuple[str, ...]:
    if variant in {BASELINE_VARIANT, STRONG_CNN_VARIANT}:
        return TARGET_LABELS
    if variant == BINARY_VARIANT:
        return BINARY_LABELS
    raise ValueError(f"Unsupported model variant: {variant}")


def label_for_variant(target_label: str, variant: str) -> str:
    if variant == BINARY_VARIANT:
        return "filler" if target_label == "filler" else "non_filler"
    labels = labels_for_variant(variant)
    if target_label not in labels:
        raise ValueError(f"Target label {target_label!r} is not valid for variant {variant!r}.")
    return target_label


def label_for_loaded_labels(target_label: str, labels: list[str] | tuple[str, ...]) -> str:
    if target_label in labels:
        return target_label
    if "non_filler" in labels and target_label != "filler":
        return "non_filler"
    raise ValueError(
        f"Target label {target_label!r} is not represented by labels {list(labels)!r}."
    )


def count_parameters(model: Any) -> int:
    return int(
        sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    )


def architecture_summary(variant: str) -> dict[str, Any]:
    labels = labels_for_variant(variant)
    model = build_model(variant, num_classes=len(labels))
    return {
        "variant": variant,
        "labels": list(labels),
        "input_shape": [1, 1, 64, 98],
        "trainable_parameters": count_parameters(model),
        "architecture": str(model),
    }


def save_label_sidecar(model_path: Path, labels: tuple[str, ...] = TARGET_LABELS) -> None:
    sidecar = Path(str(model_path) + ".labels.json")
    sidecar.write_text(json.dumps({"labels": list(labels)}, indent=2), encoding="utf-8")


def load_labels(model_path: Path) -> list[str]:
    sidecar = Path(str(model_path) + ".labels.json")
    if sidecar.exists():
        return json.loads(sidecar.read_text(encoding="utf-8"))["labels"]
    return list(TARGET_LABELS)
