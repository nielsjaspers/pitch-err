from __future__ import annotations

from datetime import datetime

from filler_classify.run_tracking import format_run_id, unique_run_dir, write_jsonl, write_yaml


def test_format_run_id_includes_scope_and_training_knobs() -> None:
    run_id = format_run_id(
        timestamp=datetime(2026, 6, 9, 22, 0),
        purpose="full",
        dataset_scope="clips",
        dataset="pfclips-v1",
        model="cnn-v1",
        epochs=50,
        learning_rate=1e-4,
        batch_size=32,
        seed=42,
        limit=None,
    )

    assert run_id == "20260609-2200_full-clips_pfclips-v1_cnn-v1_ep50_lr0p0001_bs32_s42"


def test_format_run_id_includes_limit_for_smoke_runs() -> None:
    run_id = format_run_id(
        timestamp=datetime(2026, 6, 9, 22, 0),
        purpose="smoke",
        dataset_scope="clips",
        dataset="pfclips-v1",
        model="cnn-v1",
        epochs=1,
        learning_rate=1e-3,
        batch_size=32,
        seed=13,
        limit=256,
    )

    assert run_id == "20260609-2200_smoke-clips-l256_pfclips-v1_cnn-v1_ep1_lr0p001_bs32_s13"


def test_unique_run_dir_adds_suffix_when_needed(tmp_path) -> None:
    existing = tmp_path / "run"
    existing.mkdir()

    assert unique_run_dir(tmp_path, "run") == tmp_path / "run-02"


def test_write_yaml_handles_nested_config(tmp_path) -> None:
    path = tmp_path / "config.yaml"

    write_yaml(
        path,
        {
            "run_id": "example",
            "epochs": 50,
            "label_set": ["filler", "speech", "noise"],
            "nested": {"enabled": True, "notes": "quoted value"},
        },
    )

    assert path.read_text(encoding="utf-8") == (
        'run_id: "example"\n'
        "epochs: 50\n"
        "label_set:\n"
        '  - "filler"\n'
        '  - "speech"\n'
        '  - "noise"\n'
        "nested:\n"
        "  enabled: true\n"
        '  notes: "quoted value"\n'
    )


def test_write_jsonl_writes_one_object_per_line(tmp_path) -> None:
    path = tmp_path / "logs" / "train.jsonl"

    write_jsonl(path, [{"epoch": 1, "loss": 0.5}, {"epoch": 2, "loss": 0.25}])

    assert path.read_text(encoding="utf-8") == (
        '{"epoch": 1, "loss": 0.5}\n'
        '{"epoch": 2, "loss": 0.25}\n'
    )
