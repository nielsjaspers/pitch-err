from __future__ import annotations

import json
from pathlib import Path

from filler_classify.train import (
    DEFAULT_RUNS_DIR,
    RunState,
    TrainingConfig,
    resolve_run_paths,
    write_run_state,
)


def test_write_run_state_persists_running_epoch_progress(tmp_path) -> None:
    config = TrainingConfig(
        run_id="run",
        purpose="smoke",
        model="model",
        dataset="dataset",
        dataset_scope="clips",
        manifest_path="manifest.csv",
        manifest_sha256="abc123",
        output_path="reports/runs/run/artifacts/best.pt",
        epochs_requested=2,
        limit=8,
        seed=13,
        learning_rate=0.001,
        optimizer="adam",
        weight_decay=0.0,
        lr_scheduler="none",
        lr_scheduler_patience=3,
        lr_scheduler_factor=0.5,
        min_lr=0.0,
        batch_size=4,
        device="cpu",
        feature_type="log_mel",
        sample_rate=16000,
        window_seconds=1.0,
        label_set=["filler", "speech", "noise"],
        checkpoint_selection="validation_filler_f1_then_accuracy",
        feature_cache_dir=None,
        notes="",
    )
    latest_metrics = {
        "epoch": 1,
        "train_loss": 0.5,
        "validation": {"accuracy": 0.75},
        "is_best": True,
        "best_epoch": 1,
        "best_filler_f1": 0.8,
    }

    write_run_state(
        RunState(
            run_dir=tmp_path,
            config=config,
            train_rows=8,
            validation_rows=3,
            history=[latest_metrics],
            best_epoch=1,
            best_metrics={"accuracy": 0.75},
            status="running",
        ),
        latest_metrics=latest_metrics,
    )

    config_text = (tmp_path / "config.yaml").read_text(encoding="utf-8")
    assert 'status: "running"' in config_text
    assert "epochs_completed: 1" in config_text
    assert "best_epoch: 1" in config_text
    assert json.loads((tmp_path / "metrics" / "history.json").read_text(encoding="utf-8")) == [
        latest_metrics
    ]
    assert json.loads((tmp_path / "metrics" / "latest.json").read_text(encoding="utf-8")) == (
        latest_metrics
    )
    assert json.loads((tmp_path / "metrics" / "validation.json").read_text(encoding="utf-8")) == {
        "best_epoch": 1,
        "metrics": {"accuracy": 0.75},
    }
    assert (tmp_path / "logs" / "train.jsonl").read_text(encoding="utf-8")


def test_default_reports_runs_dir_writes_best_model_inside_run() -> None:
    output_path, run_dir, run_id = resolve_run_paths(
        output_path=None,
        run_dir=None,
        runs_dir=DEFAULT_RUNS_DIR,
        run_name="smoke-run",
        purpose="smoke",
        dataset_name="pfclips-v1",
        dataset_scope="clips",
        model_name="filler-cnn-v1",
        epochs=1,
        learning_rate=0.001,
        batch_size=32,
        seed=13,
        limit=8,
        validation_limit=8,
    )

    assert run_id == "smoke-run"
    assert run_dir == Path("reports/runs/smoke-run")
    assert output_path == Path("reports/runs/smoke-run/artifacts/best.pt")
