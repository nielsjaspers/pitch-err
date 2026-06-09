from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def format_run_id(
    *,
    timestamp: datetime,
    purpose: str,
    dataset_scope: str,
    dataset: str,
    model: str,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    seed: int,
    limit: int | None,
) -> str:
    scope = f"{dataset_scope}-l{limit}" if limit is not None else dataset_scope
    return (
        f"{timestamp:%Y%m%d-%H%M}_"
        f"{purpose}-{scope}_"
        f"{dataset}_"
        f"{model}_"
        f"ep{epochs}_"
        f"lr{_format_float(learning_rate)}_"
        f"bs{batch_size}_"
        f"s{seed}"
    )


def unique_run_dir(root: Path, run_id: str) -> Path:
    candidate = root / run_id
    if not candidate.exists():
        return candidate
    for index in range(2, 100):
        candidate = root / f"{run_id}-{index:02d}"
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not find a free run directory for {run_id!r}.")


def write_json(path: Path, payload: Any) -> None:
    _write_text_atomic(path, json.dumps(payload, indent=2, sort_keys=True))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    _write_text_atomic(
        path,
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
    )


def write_yaml(path: Path, payload: dict[str, Any]) -> None:
    _write_text_atomic(path, _yaml_block(payload))


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    temporary_path.write_text(text, encoding="utf-8")
    temporary_path.replace(path)


def _format_float(value: float) -> str:
    return f"{value:g}".replace(".", "p").replace("-", "m")


def _yaml_block(payload: Any, *, indent: int = 0) -> str:
    prefix = " " * indent
    if isinstance(payload, dict):
        lines: list[str] = []
        for key, value in payload.items():
            if isinstance(value, dict):
                lines.append(f"{prefix}{key}:")
                lines.append(_yaml_block(value, indent=indent + 2).rstrip())
            elif isinstance(value, list):
                lines.append(f"{prefix}{key}:")
                lines.append(_yaml_block(value, indent=indent + 2).rstrip())
            else:
                lines.append(f"{prefix}{key}: {_yaml_scalar(value)}")
        return "\n".join(lines) + "\n"
    if isinstance(payload, list):
        lines = []
        for item in payload:
            if isinstance(item, dict):
                lines.append(f"{prefix}-")
                lines.append(_yaml_block(item, indent=indent + 2).rstrip())
            elif isinstance(item, list):
                lines.append(f"{prefix}-")
                lines.append(_yaml_block(item, indent=indent + 2).rstrip())
            else:
                lines.append(f"{prefix}- {_yaml_scalar(item)}")
        return "\n".join(lines) + "\n"
    return f"{prefix}{_yaml_scalar(payload)}\n"


def _yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return str(value)
    return json.dumps(str(value))
