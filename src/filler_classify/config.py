from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SAMPLE_RATE = 16_000
WINDOW_SECONDS = 1.0
DEFAULT_HOP_SECONDS = 0.5

TRAIN_SPLITS = ("train", "validation", "test")
IGNORED_SPLIT = "extra"

TARGET_LABELS = ("filler", "speech", "noise")
LABEL_TO_INDEX = {label: index for index, label in enumerate(TARGET_LABELS)}
INDEX_TO_LABEL = {index: label for label, index in LABEL_TO_INDEX.items()}

CONSOLIDATED_TO_TARGET = {
    "Uh": "filler",
    "Um": "filler",
    "Words": "speech",
    "Repetitions": "speech",
    "Breath": "noise",
    "Laughter": "noise",
    "Music": "noise",
}


@dataclass(frozen=True)
class Paths:
    dataset_root: Path = Path("data/raw/PodcastFillers")
    manifest: Path = Path("data/processed/manifest.csv")
    models_dir: Path = Path("models")
    metrics_dir: Path = Path("reports/metrics")

    @property
    def metadata_csv(self) -> Path:
        return self.dataset_root / "metadata" / "PodcastFillers.csv"

    @property
    def clip_root(self) -> Path:
        return self.dataset_root / "audio" / "clip_wav"
