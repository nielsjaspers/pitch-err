from __future__ import annotations

import csv
import wave
from pathlib import Path

from filler_classify.dataset import build_manifest, map_label


def _write_wav(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16_000)
        handle.writeframes(b"\x00\x00" * 16_000)


def _write_metadata(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "clip_name",
        "pfID",
        "label_full_vocab",
        "label_consolidated_vocab",
        "podcast_filename",
        "event_start_inepisode",
        "event_end_inepisode",
        "event_start_inclip",
        "event_end_inclip",
        "clip_start_inepisode",
        "clip_end_inepisode",
        "duration",
        "confidence",
        "n_annotators",
        "episode_split_subset",
        "clip_split_subset",
        "pitch_cent",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            full = {field: "" for field in fieldnames}
            full.update(row)
            writer.writerow(full)


def test_label_mapping() -> None:
    assert map_label("Uh") == "filler"
    assert map_label("Um") == "filler"
    assert map_label("Words") == "speech"
    assert map_label("Repetitions") == "speech"
    assert map_label("Breath") == "noise"
    assert map_label("Laughter") == "noise"
    assert map_label("Music") == "noise"
    assert map_label("None") is None
    assert map_label("Agree") is None


def test_build_manifest_filters_to_consolidated_train_validation_test(tmp_path: Path) -> None:
    root = tmp_path / "PodcastFillers"
    rows = [
        {"clip_name": "00001.wav", "pfID": "1", "label_full_vocab": "Uh", "label_consolidated_vocab": "Uh", "clip_split_subset": "train", "duration": "0.2", "confidence": "1.0"},
        {"clip_name": "00002.wav", "pfID": "2", "label_full_vocab": "Words", "label_consolidated_vocab": "Words", "clip_split_subset": "validation", "duration": "0.3", "confidence": "0.9"},
        {"clip_name": "00003.wav", "pfID": "3", "label_full_vocab": "Music", "label_consolidated_vocab": "Music", "clip_split_subset": "test", "duration": "0.4", "confidence": "0.8"},
        {"clip_name": "00004.wav", "pfID": "4", "label_full_vocab": "Agree", "label_consolidated_vocab": "None", "clip_split_subset": "extra", "duration": "0.5", "confidence": "0.7"},
        {"clip_name": "00005.wav", "pfID": "5", "label_full_vocab": "Agree", "label_consolidated_vocab": "None", "clip_split_subset": "train", "duration": "0.5", "confidence": "0.7"},
    ]
    _write_metadata(root / "metadata" / "PodcastFillers.csv", rows)
    for row in rows[:3]:
        _write_wav(root / "audio" / "clip_wav" / row["clip_split_subset"] / row["clip_name"])

    manifest, report = build_manifest(root)

    assert [row.target_label for row in manifest] == ["filler", "speech", "noise"]
    assert {row.split for row in manifest} == {"train", "validation", "test"}
    assert report["rows"] == 3
    assert report["skipped"]["split:extra"] == 1
    assert report["skipped"]["label:None"] == 1
