from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from .config import CONSOLIDATED_TO_TARGET, Paths, TRAIN_SPLITS


@dataclass(frozen=True)
class ManifestRow:
    clip_path: str
    clip_name: str
    pf_id: str
    source_label: str
    full_label: str
    target_label: str
    split: str
    duration: float
    confidence: float


def map_label(label: str) -> str | None:
    normalized = label.strip()
    if normalized == "None" or not normalized:
        return None
    return CONSOLIDATED_TO_TARGET.get(normalized)


def _parse_float(value: str, *, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def build_manifest(
    dataset_root: Path = Paths().dataset_root,
    *,
    splits: Iterable[str] = TRAIN_SPLITS,
    require_exists: bool = True,
) -> tuple[list[ManifestRow], dict[str, dict[str, int] | int]]:
    dataset_root = Path(dataset_root)
    metadata_csv = dataset_root / "metadata" / "PodcastFillers.csv"
    clip_root = dataset_root / "audio" / "clip_wav"
    allowed_splits = set(splits)

    rows: list[ManifestRow] = []
    skipped = Counter()
    source_counts = Counter()
    target_counts = Counter()
    split_counts = Counter()
    missing_paths: list[str] = []

    with metadata_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            split = raw["clip_split_subset"].strip()
            consolidated = raw["label_consolidated_vocab"].strip()
            full_label = raw["label_full_vocab"].strip()

            if split not in allowed_splits:
                skipped[f"split:{split}"] += 1
                continue

            target_label = map_label(consolidated)
            if target_label is None:
                skipped[f"label:{consolidated or '<empty>'}"] += 1
                continue

            clip_path = clip_root / split / raw["clip_name"]
            if require_exists and not clip_path.exists():
                missing_paths.append(str(clip_path))
                continue

            row = ManifestRow(
                clip_path=str(clip_path),
                clip_name=raw["clip_name"],
                pf_id=raw["pfID"],
                source_label=consolidated,
                full_label=full_label,
                target_label=target_label,
                split=split,
                duration=_parse_float(raw.get("duration", "")),
                confidence=_parse_float(raw.get("confidence", "")),
            )
            rows.append(row)
            source_counts[(split, consolidated)] += 1
            target_counts[(split, target_label)] += 1
            split_counts[split] += 1

    if missing_paths:
        examples = "\n".join(missing_paths[:10])
        raise FileNotFoundError(f"{len(missing_paths)} manifest clips are missing, first examples:\n{examples}")

    report: dict[str, dict[str, int] | int] = {
        "rows": len(rows),
        "skipped": dict(sorted(skipped.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "source_counts": {f"{split}/{label}": count for (split, label), count in sorted(source_counts.items())},
        "target_counts": {f"{split}/{label}": count for (split, label), count in sorted(target_counts.items())},
    }
    return rows, report


def write_manifest(rows: Iterable[ManifestRow], output_path: Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0]).keys()) if rows else list(ManifestRow.__dataclass_fields__))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def read_manifest(path: Path) -> list[ManifestRow]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return [
            ManifestRow(
                clip_path=row["clip_path"],
                clip_name=row["clip_name"],
                pf_id=row["pf_id"],
                source_label=row["source_label"],
                full_label=row["full_label"],
                target_label=row["target_label"],
                split=row["split"],
                duration=float(row["duration"]),
                confidence=float(row["confidence"]),
            )
            for row in csv.DictReader(handle)
        ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a PodcastFillers training manifest.")
    parser.add_argument("--dataset-root", type=Path, default=Paths().dataset_root)
    parser.add_argument("--output", type=Path, default=Paths().manifest)
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args(argv)

    rows, report = build_manifest(args.dataset_root, require_exists=not args.allow_missing)
    write_manifest(rows, args.output)
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"Wrote {len(rows)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
