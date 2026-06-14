from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from filler_classify.benchmark import (
    Annotation,
    WindowResult,
    event_metrics,
    event_threshold_sweep,
    parse_args,
    require_matplotlib,
    run_benchmark,
    source_breakdown,
    threshold_sweep,
    window_confusion,
    window_truth,
)
from filler_classify.events import Prediction
from filler_classify.metrics import class_metric


def test_benchmark_profile_sets_defaults_but_keeps_explicit_overrides() -> None:
    args = parse_args(["--profile", "quick", "--epochs", "5"])

    assert args.profile == "quick"
    assert args.mode == "smoke"
    assert args.epochs == 5
    assert args.train_limit == 2048
    assert args.validation_limit == 512
    assert args.eval_episode_limit == 2
    assert args.eval_window_limit == 2000
    assert args.optimizer == "adamw"
    assert args.lr_scheduler == "plateau"
    assert args.early_stopping_patience == 3


def test_report_profile_sets_multi_seed_full_benchmark_defaults() -> None:
    args = parse_args(["--profile", "report", "--run-name", "final"])

    assert args.mode == "full"
    assert args.run_name == "final"
    assert args.epochs == 30
    assert args.train_limit is None
    assert args.validation_limit is None
    assert args.eval_episode_limit is None
    assert args.eval_window_limit is None
    assert args.seeds == [13, 37, 101]
    assert args.optimizer == "adamw"
    assert args.weight_decay == 0.0001
    assert args.lr_scheduler == "plateau"
    assert args.device == "auto"


def test_window_truth_prefers_filler_overlap_over_other_labels() -> None:
    annotations = [
        Annotation("ep", "test", 0.1, 0.4, "Words", "speech", "Words"),
        Annotation("ep", "test", 0.3, 0.5, "Um", "filler", "Um"),
    ]

    assert window_truth(annotations, start_seconds=0.0, end_seconds=1.0) == ("filler", "Um")
    assert window_truth(annotations[:1], start_seconds=0.0, end_seconds=1.0) == (
        "speech",
        "Words",
    )
    assert window_truth(annotations, start_seconds=1.0, end_seconds=2.0) == (
        "background",
        "background",
    )


def test_threshold_sweep_and_window_confusion_use_filler_as_event_target() -> None:
    windows = [
        WindowResult("ep", 0.0, "filler", "Uh", 0.9, "filler"),
        WindowResult("ep", 0.5, "speech", "Words", 0.8, "filler"),
        WindowResult("ep", 1.0, "background", "background", 0.2, "non_filler"),
        WindowResult("ep", 1.5, "filler", "Um", 0.4, "non_filler"),
    ]

    sweep = threshold_sweep(windows, [0.5], evaluated_hours=0.001)
    confusion, metrics = window_confusion(windows, threshold=0.5)

    assert sweep[0]["true_positives"] == 1
    assert sweep[0]["false_positives"] == 1
    assert sweep[0]["false_negatives"] == 1
    assert confusion.tolist() == [[1, 1], [1, 1]]
    assert class_metric(metrics, "filler", "precision") == 0.5
    assert class_metric(metrics, "filler", "recall") == 0.5


def test_event_metrics_matches_each_ground_truth_event_once() -> None:
    ground_truth = {
        "ep": [
            Annotation("ep", "test", 10.0, 10.4, "Uh", "filler", "Uh"),
            Annotation("ep", "test", 20.0, 20.4, "Um", "filler", "Um"),
        ]
    }
    predictions = [
        Prediction(10.2, "ep", 0.9),
        Prediction(10.3, "ep", 0.8),
        Prediction(30.0, "ep", 0.7),
    ]

    metrics = event_metrics(
        predictions,
        ground_truth,
        tolerance_seconds=0.5,
        evaluated_episodes={"ep"},
        evaluated_hours=1.0,
    )

    assert metrics["true_positives"] == 1
    assert metrics["false_positives"] == 2
    assert metrics["false_negatives"] == 1
    assert metrics["precision"] == pytest.approx(1 / 3)
    assert metrics["recall"] == pytest.approx(1 / 2)


def test_event_threshold_sweep_uses_cooldown_and_event_matching() -> None:
    windows = [
        WindowResult("ep", 9.5, "filler", "Uh", 0.7, "filler"),
        WindowResult("ep", 10.0, "filler", "Uh", 0.9, "filler"),
        WindowResult("ep", 30.0, "background", "background", 0.8, "filler"),
    ]
    ground_truth = {
        "ep": [Annotation("ep", "test", 10.0, 10.4, "Uh", "filler", "Uh")]
    }

    rows = event_threshold_sweep(
        windows,
        [0.75],
        ground_truth,
        cooldown_seconds=1.0,
        tolerance_seconds=0.5,
        evaluated_episodes={"ep"},
        evaluated_hours=1.0,
    )

    assert rows[0]["true_positives"] == 1
    assert rows[0]["false_positives"] == 1
    assert rows[0]["false_negatives"] == 0
    assert rows[0]["precision"] == pytest.approx(0.5)


def test_source_breakdown_keeps_background_and_source_groups() -> None:
    windows = [
        WindowResult("ep", 0.0, "filler", "Uh", 0.9, "filler"),
        WindowResult("ep", 0.5, "speech", "Words", 0.9, "filler"),
        WindowResult("ep", 1.0, "background", "background", 0.1, "non_filler"),
    ]

    rows = source_breakdown(windows, threshold=0.5)
    by_group = {(row["target_label"], row["source_label"]): row for row in rows}

    assert by_group[("filler", "Uh")]["true_positive"] == 1
    assert by_group[("speech", "Words")]["false_positive"] == 1
    assert by_group[("background", "background")]["windows"] == 1


def test_matplotlib_error_is_actionable_when_dependency_is_missing() -> None:
    try:
        require_matplotlib()
    except RuntimeError as exc:
        assert "uv sync --extra train" in str(exc)


def test_benchmark_passes_training_settings_to_each_seed(monkeypatch, tmp_path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("header\n", encoding="utf-8")
    captured_train_kwargs = []

    def fake_train(*_args, **kwargs):
        captured_train_kwargs.append(kwargs)
        return SimpleNamespace(
            train_rows=10,
            validation_rows=4,
            epochs_completed=2,
            best_epoch=1,
            stopped_early=True,
            best_metrics={
                "accuracy": 0.8,
                "per_class": {"filler": {"f1": 0.7}},
            },
            history=[],
        )

    def fake_live(**_kwargs):
        return {
            "threshold_sweep": [],
            "event_threshold_sweep": [],
            "source_breakdown": [],
            "runtime": [{"windows": 2, "inference_seconds": 1.0}],
            "matched_events": [],
            "window_confusion": [[1, 0], [0, 1]],
            "window_metrics": {
                "accuracy": 1.0,
                "per_class": {
                    "filler": {
                        "precision": 1.0,
                        "recall": 1.0,
                        "f1": 1.0,
                    }
                },
            },
            "event_metrics": {
                "precision": 1.0,
                "recall": 1.0,
                "f1": 1.0,
                "false_positives_per_hour": 0.0,
            },
            "evaluated_audio_seconds": 1.0,
            "window_count": 2,
        }

    monkeypatch.setattr("filler_classify.benchmark.ensure_manifest", lambda *_args: None)
    monkeypatch.setattr("filler_classify.benchmark.read_annotations", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        "filler_classify.benchmark.architecture_summary",
        lambda variant: {
            "variant": variant,
            "labels": ["filler", "speech", "noise"],
            "input_shape": [1, 1, 64, 98],
            "trainable_parameters": 1,
        },
    )
    monkeypatch.setattr("filler_classify.benchmark.train", fake_train)
    monkeypatch.setattr("filler_classify.benchmark.evaluate_variant_live", fake_live)

    args = parse_args(
        [
            "--dataset-root",
            str(tmp_path),
            "--manifest",
            str(manifest),
            "--output-root",
            str(tmp_path / "reports"),
            "--run-name",
            "run",
            "--variants",
            "baseline3",
            "--early-stopping-patience",
            "3",
            "--min-delta",
            "0.02",
            "--optimizer",
            "adamw",
            "--weight-decay",
            "0.0001",
            "--lr-scheduler",
            "plateau",
            "--lr-patience",
            "2",
            "--lr-factor",
            "0.25",
            "--min-lr",
            "0.00001",
            "--seeds",
            "13",
            "37",
            "--skip-plots",
        ]
    )

    run_dir = run_benchmark(args)

    assert run_dir == tmp_path / "reports" / "run"
    assert [kwargs["seed"] for kwargs in captured_train_kwargs] == [13, 37]
    assert {kwargs["run_id"] for kwargs in captured_train_kwargs} == {
        "baseline3_seed13",
        "baseline3_seed37",
    }
    for kwargs in captured_train_kwargs:
        assert kwargs["early_stopping_patience"] == 3
        assert kwargs["early_stopping_min_delta"] == 0.02
        assert kwargs["optimizer_name"] == "adamw"
        assert kwargs["weight_decay"] == 0.0001
        assert kwargs["lr_scheduler"] == "plateau"
        assert kwargs["lr_scheduler_patience"] == 2
        assert kwargs["lr_scheduler_factor"] == 0.25
        assert kwargs["min_lr"] == 0.00001

    aggregate = json.loads((run_dir / "aggregate_metrics.json").read_text(encoding="utf-8"))
    assert aggregate[0]["variant"] == "baseline3"
    assert aggregate[0]["seeds"] == 2
    assert aggregate[0]["validation_filler_f1_mean"] == 0.7


def test_benchmark_can_reuse_existing_models_without_training(monkeypatch, tmp_path) -> None:
    source_run = tmp_path / "source"
    source_variant = source_run / "variants" / "baseline3"
    (source_variant / "artifacts").mkdir(parents=True)
    (source_variant / "artifacts" / "best.pt").write_text("model", encoding="utf-8")
    (source_variant / "metrics").mkdir()
    (source_variant / "metrics" / "history.json").write_text("[]", encoding="utf-8")
    (source_run / "config.json").write_text(
        json.dumps({"seeds": [42], "seed": 42}),
        encoding="utf-8",
    )
    (source_variant / "summary.json").write_text(
        json.dumps(
            {
                "train_rows": 10,
                "validation_rows": 4,
                "epochs_completed": 2,
                "best_epoch": 1,
                "stopped_early": True,
                "validation_filler_f1": 0.7,
                "validation_accuracy": 0.8,
            }
        ),
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("header\n", encoding="utf-8")

    train_calls = []

    def fake_train(*_args, **_kwargs):
        train_calls.append(True)
        raise AssertionError("reuse run must not train")

    def fake_live(**kwargs):
        assert kwargs["model_path"] == source_variant / "artifacts" / "best.pt"
        return {
            "threshold_sweep": [],
            "event_threshold_sweep": [],
            "source_breakdown": [],
            "runtime": [{"windows": 2, "inference_seconds": 1.0}],
            "matched_events": [],
            "window_confusion": [[1, 0], [0, 1]],
            "window_metrics": {
                "accuracy": 1.0,
                "per_class": {
                    "filler": {
                        "precision": 1.0,
                        "recall": 1.0,
                        "f1": 1.0,
                    }
                },
            },
            "event_metrics": {
                "precision": 1.0,
                "recall": 1.0,
                "f1": 1.0,
                "false_positives_per_hour": 0.0,
                "true_positives": 1,
                "false_positives": 0,
                "false_negatives": 0,
            },
            "evaluated_audio_seconds": 1.0,
            "window_count": 2,
        }

    monkeypatch.setattr("filler_classify.benchmark.ensure_manifest", lambda *_args: None)
    monkeypatch.setattr("filler_classify.benchmark.read_annotations", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        "filler_classify.benchmark.architecture_summary",
        lambda variant: {
            "variant": variant,
            "labels": ["filler", "speech", "noise"],
            "input_shape": [1, 1, 64, 98],
            "trainable_parameters": 1,
        },
    )
    monkeypatch.setattr("filler_classify.benchmark.train", fake_train)
    monkeypatch.setattr("filler_classify.benchmark.evaluate_variant_live", fake_live)

    args = parse_args(
        [
            "--dataset-root",
            str(tmp_path),
            "--manifest",
            str(manifest),
            "--output-root",
            str(tmp_path / "reports"),
            "--run-name",
            "rebench",
            "--variants",
            "baseline3",
            "--reuse-run",
            str(source_run),
            "--skip-plots",
        ]
    )

    run_dir = run_benchmark(args)

    assert train_calls == []
    summary = json.loads((run_dir / "summary_metrics.json").read_text(encoding="utf-8"))
    assert summary[0]["seed"] == 42
    assert summary[0]["validation_filler_f1"] == 0.7
    assert summary[0]["event_filler_f1"] == 1.0
