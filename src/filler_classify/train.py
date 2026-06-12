from __future__ import annotations

import argparse
import copy
import random
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .config import SAMPLE_RATE, TARGET_LABELS, WINDOW_SECONDS
from .dataset import ManifestRow, read_manifest
from .features import (
    FeatureCache,
    FeatureNormalization,
    compute_feature_normalization,
    features_for_file,
    normalize_feature,
    save_feature_normalization,
)
from .metrics import class_metric, classification_metrics
from .model import (
    BASELINE_VARIANT,
    MODEL_VARIANTS,
    build_model,
    import_torch,
    label_for_variant,
    labels_for_variant,
    save_label_sidecar,
)
from .run_tracking import (
    file_sha256,
    format_run_id,
    unique_run_dir,
    write_json,
    write_jsonl,
    write_yaml,
)


MODEL_NAME = "filler-cnn-v1"
DATASET_NAME = "pfclips-v1"
FEATURE_TYPE = "log_mel"
PROGRESS_MODES = ("auto", "bar", "lines", "none")
DEVICE_CHOICES = ("cpu", "auto", "mps", "cuda")
OPTIMIZER_CHOICES = ("adam", "adamw")
LR_SCHEDULER_CHOICES = ("none", "plateau")
DEFAULT_RUNS_DIR = Path("reports/runs")


@dataclass(frozen=True)
class TrainingConfig:
    run_id: str | None
    purpose: str
    model: str
    dataset: str
    dataset_scope: str
    manifest_path: str
    manifest_sha256: str
    output_path: str
    epochs_requested: int
    limit: int | None
    seed: int
    learning_rate: float
    optimizer: str
    weight_decay: float
    lr_scheduler: str
    lr_scheduler_patience: int
    lr_scheduler_factor: float
    min_lr: float
    batch_size: int
    device: str
    feature_type: str
    sample_rate: int
    window_seconds: float
    label_set: list[str]
    checkpoint_selection: str
    feature_cache_dir: str | None
    notes: str
    model_variant: str = BASELINE_VARIANT
    early_stopping_patience: int | None = None
    early_stopping_min_delta: float = 0.0


@dataclass(frozen=True)
class TrainingResult:
    output_path: Path
    run_dir: Path | None
    config: TrainingConfig
    best_epoch: int
    best_metrics: dict[str, Any]
    history: list[dict[str, Any]]
    train_rows: int
    validation_rows: int
    epochs_completed: int
    stopped_early: bool


@dataclass(frozen=True)
class RunState:
    run_dir: Path
    config: TrainingConfig
    train_rows: int
    validation_rows: int
    history: list[dict[str, Any]]
    best_epoch: int
    best_metrics: dict[str, Any] | None
    status: str
    stopped_early: bool = False
    early_stopping_epoch: int | None = None


@dataclass
class EarlyStoppingState:
    patience: int | None
    min_delta: float = 0.0
    epochs_without_improvement: int = 0
    stopped_epoch: int | None = None

    @property
    def enabled(self) -> bool:
        return self.patience is not None

    def update(self, *, epoch: int, is_improvement: bool) -> bool:
        if not self.enabled:
            return False
        if is_improvement:
            self.epochs_without_improvement = 0
            return False

        self.epochs_without_improvement += 1
        if self.epochs_without_improvement >= int(self.patience):
            self.stopped_epoch = epoch
            return True
        return False

    def history_payload(self, *, stopped: bool) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "patience": self.patience,
            "min_delta": self.min_delta,
            "epochs_without_improvement": self.epochs_without_improvement,
            "stopped": stopped,
            "stopped_epoch": self.stopped_epoch,
        }


class ProgressReporter:
    def __init__(self, mode: str, *, stream: Any | None = None):
        if mode not in PROGRESS_MODES:
            raise ValueError(f"Unsupported progress mode: {mode}")
        stream = sys.stdout if stream is None else stream
        self.mode = "bar" if mode == "auto" and stream.isatty() else mode
        if self.mode == "auto":
            self.mode = "lines"
        self.stream = stream
        self.started_at = time.monotonic()
        self.last_render_at = 0.0
        self.last_width = 0

    def training(
        self,
        *,
        epoch: int,
        epochs: int,
        batch: int,
        batches: int,
        loss: float,
        best_epoch: int,
        best_filler_f1: float | None,
        force: bool = False,
    ) -> None:
        if self.mode != "bar":
            return
        now = time.monotonic()
        if not force and now - self.last_render_at < 0.2:
            return
        self.last_render_at = now
        progress = batch / max(batches, 1)
        completed_epochs = max(epoch - 1, 0)
        completed_batches = completed_epochs * batches + batch
        total_batches = max(epochs * batches, 1)
        overall = completed_batches / total_batches
        self._render(
            " ".join(
                [
                    f"epoch {epoch}/{epochs}",
                    self._bar(progress),
                    f"batch {batch}/{batches}",
                    f"loss={loss:.4f}",
                    f"best_f1={_format_metric(best_filler_f1)}@{best_epoch or '-'}",
                    f"elapsed={_format_duration(now - self.started_at)}",
                    f"eta={_format_duration(_eta_seconds(now - self.started_at, overall))}",
                ]
            )
        )

    def validating(
        self,
        *,
        epoch: int,
        epochs: int,
        train_loss: float,
        best_epoch: int,
        best_filler_f1: float | None,
    ) -> None:
        if self.mode != "bar":
            return
        self._render(
            " ".join(
                [
                    f"epoch {epoch}/{epochs}",
                    self._bar(1.0),
                    "validating",
                    f"loss={train_loss:.4f}",
                    f"best_f1={_format_metric(best_filler_f1)}@{best_epoch or '-'}",
                    f"elapsed={_format_duration(time.monotonic() - self.started_at)}",
                ]
            )
        )

    def epoch_done(
        self,
        *,
        epoch: int,
        epochs: int,
        train_loss: float,
        validation_metrics: dict[str, Any],
        best_epoch: int,
        best_filler_f1: float,
        is_best: bool,
    ) -> None:
        filler_precision = class_metric(validation_metrics, "filler", "precision")
        filler_recall = class_metric(validation_metrics, "filler", "recall")
        filler_f1 = class_metric(validation_metrics, "filler", "f1")
        message = (
            f"epoch={epoch} loss={train_loss:.4f} "
            f"val_accuracy={validation_metrics['accuracy']:.4f} "
            f"val_filler_precision={filler_precision:.4f} "
            f"val_filler_recall={filler_recall:.4f} "
            f"val_filler_f1={filler_f1:.4f} "
            f"best_f1={best_filler_f1:.4f}@{best_epoch}"
        )
        if is_best:
            message += " new_best"
        if self.mode == "lines":
            print(message, file=self.stream)
        elif self.mode == "bar":
            self._render(message)

    def finish(self) -> None:
        if self.mode == "bar" and self.last_width:
            self.stream.write("\n")
            self.stream.flush()
            self.last_width = 0

    def _render(self, text: str) -> None:
        padding = " " * max(self.last_width - len(text), 0)
        self.stream.write(f"\r{text}{padding}")
        self.stream.flush()
        self.last_width = len(text)

    @staticmethod
    def _bar(progress: float, *, width: int = 24) -> str:
        filled = int(round(width * min(max(progress, 0.0), 1.0)))
        return "[" + "#" * filled + "." * (width - filled) + f"] {progress * 100:5.1f}%"


def _format_metric(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def _format_duration(seconds: float) -> str:
    if seconds < 0 or seconds == float("inf"):
        return "--:--"
    minutes, remaining = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{remaining:02d}"
    return f"{minutes:02d}:{remaining:02d}"


def _eta_seconds(elapsed_seconds: float, progress: float) -> float:
    if progress <= 0:
        return float("inf")
    return elapsed_seconds * (1.0 - progress) / progress


class ClipDataset:
    def __init__(
        self,
        rows: list[ManifestRow],
        *,
        feature_cache: FeatureCache | None = None,
        normalization: FeatureNormalization | None = None,
        labels: tuple[str, ...] = TARGET_LABELS,
        model_variant: str = BASELINE_VARIANT,
    ):
        self.rows = rows
        self.feature_cache = feature_cache
        self.normalization = normalization
        self.labels = labels
        self.model_variant = model_variant

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        features = normalize_feature(_features_for_row(row, self.feature_cache), self.normalization)
        label = self.labels.index(label_for_variant(row.target_label, self.model_variant))
        return features[None, :, :], label


def _batch(items):
    torch = import_torch()
    xs, ys = zip(*items)
    return torch.tensor(np.stack(xs), dtype=torch.float32), torch.tensor(ys, dtype=torch.long)


def resolve_training_device(requested_device: str, torch: Any | None = None) -> str:
    if requested_device not in DEVICE_CHOICES:
        raise ValueError(f"Unsupported device: {requested_device}")

    torch = import_torch() if torch is None else torch

    def mps_available() -> bool:
        mps_backend = getattr(torch.backends, "mps", None)
        return bool(
            mps_backend is not None
            and hasattr(mps_backend, "is_available")
            and hasattr(mps_backend, "is_built")
            and mps_backend.is_available()
            and mps_backend.is_built()
        )

    def cuda_available() -> bool:
        return bool(hasattr(torch, "cuda") and torch.cuda.is_available())

    if requested_device == "auto":
        if mps_available():
            return "mps"
        if cuda_available():
            return "cuda"
        return "cpu"

    if requested_device == "mps" and not mps_available():
        raise RuntimeError(
            "Requested --device mps, but this PyTorch install cannot use Apple Metal. "
            "Use --device cpu, or install a PyTorch build with MPS support."
        )
    if requested_device == "cuda" and not cuda_available():
        raise RuntimeError(
            "Requested --device cuda, but CUDA is not available to this PyTorch install. "
            "Use --device cpu, or run on a CUDA-capable PyTorch setup."
        )
    return requested_device


def _features_for_row(row: ManifestRow, feature_cache: FeatureCache | None) -> np.ndarray:
    path = Path(row.clip_path)
    if feature_cache is None:
        return features_for_file(path)
    return feature_cache.load_or_compute(path)


def _features_for_rows(rows: list[ManifestRow], feature_cache: FeatureCache | None):
    for row in rows:
        yield _features_for_row(row, feature_cache)


def _validation_metrics(
    model: Any,
    rows: list[ManifestRow],
    *,
    device: str,
    feature_cache: FeatureCache | None,
    normalization: FeatureNormalization,
    labels: tuple[str, ...],
    model_variant: str,
) -> dict[str, Any]:
    torch = import_torch()
    confusion = np.zeros((len(labels), len(labels)), dtype=np.int64)
    model.eval()
    with torch.no_grad():
        for row in rows:
            true_index = labels.index(label_for_variant(row.target_label, model_variant))
            feature = normalize_feature(_features_for_row(row, feature_cache), normalization)
            x = torch.tensor(feature[None, None, :, :], dtype=torch.float32, device=device)
            logits = model(x)
            pred_index = int(torch.argmax(logits, dim=1).item())
            confusion[true_index, pred_index] += 1

    metrics = classification_metrics(confusion, labels)
    metrics["rows"] = len(rows)
    return metrics


def _is_better_validation_score(
    candidate_metrics: dict[str, Any],
    best_metrics: dict[str, Any] | None,
    *,
    min_delta: float = 0.0,
) -> bool:
    if best_metrics is None:
        return True

    candidate_filler_f1 = class_metric(candidate_metrics, "filler", "f1")
    best_filler_f1 = class_metric(best_metrics, "filler", "f1")
    if candidate_filler_f1 > best_filler_f1 + min_delta:
        return True
    if candidate_filler_f1 < best_filler_f1 - min_delta:
        return False
    return float(candidate_metrics["accuracy"]) > float(best_metrics["accuracy"])


def _build_optimizer(
    model: Any,
    *,
    optimizer_name: str,
    learning_rate: float,
    weight_decay: float,
) -> Any:
    torch = import_torch()
    if optimizer_name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
    if optimizer_name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def _build_lr_scheduler(
    optimizer: Any,
    *,
    scheduler_name: str,
    patience: int,
    factor: float,
    min_lr: float,
) -> Any | None:
    if scheduler_name == "none":
        return None
    if scheduler_name == "plateau":
        torch = import_torch()
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            patience=patience,
            factor=factor,
            min_lr=min_lr,
        )
    raise ValueError(f"Unsupported LR scheduler: {scheduler_name}")


def _optimizer_learning_rate(optimizer: Any) -> float:
    return float(optimizer.param_groups[0]["lr"])


def _trace_model_to_path(
    model: Any,
    output_path: Path,
    normalization: FeatureNormalization,
    labels: tuple[str, ...],
) -> None:
    torch = import_torch()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_model = copy.deepcopy(model).to("cpu")
    cpu_model.eval()
    example = torch.zeros(1, 1, 64, 98, dtype=torch.float32)
    traced = torch.jit.trace(cpu_model, example)
    traced.save(str(output_path))
    save_label_sidecar(output_path, labels)
    save_feature_normalization(output_path, normalization)


def _build_training_config(
    *,
    run_id: str | None,
    purpose: str,
    model_name: str,
    dataset_name: str,
    dataset_scope: str,
    manifest_path: Path,
    output_path: Path,
    epochs: int,
    limit: int | None,
    seed: int,
    learning_rate: float,
    optimizer: str,
    weight_decay: float,
    lr_scheduler: str,
    lr_scheduler_patience: int,
    lr_scheduler_factor: float,
    min_lr: float,
    batch_size: int,
    device: str,
    feature_cache_dir: Path | None,
    notes: str,
    labels: tuple[str, ...],
    model_variant: str,
    early_stopping_patience: int | None,
    early_stopping_min_delta: float,
) -> TrainingConfig:
    return TrainingConfig(
        run_id=run_id,
        purpose=purpose,
        model=model_name,
        dataset=dataset_name,
        dataset_scope=dataset_scope,
        manifest_path=str(manifest_path),
        manifest_sha256=file_sha256(manifest_path),
        output_path=str(output_path),
        epochs_requested=epochs,
        limit=limit,
        seed=seed,
        learning_rate=learning_rate,
        optimizer=optimizer,
        weight_decay=weight_decay,
        lr_scheduler=lr_scheduler,
        lr_scheduler_patience=lr_scheduler_patience,
        lr_scheduler_factor=lr_scheduler_factor,
        min_lr=min_lr,
        batch_size=batch_size,
        device=device,
        feature_type=FEATURE_TYPE,
        sample_rate=SAMPLE_RATE,
        window_seconds=WINDOW_SECONDS,
        label_set=list(labels),
        checkpoint_selection="validation_filler_f1_then_accuracy",
        feature_cache_dir=str(feature_cache_dir) if feature_cache_dir is not None else None,
        notes=notes,
        model_variant=model_variant,
        early_stopping_patience=early_stopping_patience,
        early_stopping_min_delta=early_stopping_min_delta,
    )


def train(
    manifest_path: Path,
    output_path: Path,
    *,
    limit: int | None = None,
    validation_limit: int | None = None,
    epochs: int = 5,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    optimizer_name: str = "adam",
    weight_decay: float = 0.0,
    lr_scheduler: str = "none",
    lr_scheduler_patience: int = 3,
    lr_scheduler_factor: float = 0.5,
    min_lr: float = 0.0,
    seed: int = 13,
    feature_cache_dir: Path | None = Path("data/processed/feature_cache"),
    run_dir: Path | None = None,
    run_id: str | None = None,
    purpose: str = "train",
    dataset_name: str = DATASET_NAME,
    dataset_scope: str = "full-clips",
    model_name: str = MODEL_NAME,
    model_variant: str = BASELINE_VARIANT,
    notes: str = "",
    progress: str = "auto",
    device: str = "cpu",
    early_stopping_patience: int | None = None,
    early_stopping_min_delta: float = 0.0,
) -> TrainingResult:
    torch = import_torch()
    if early_stopping_patience is not None and early_stopping_patience < 1:
        raise ValueError("--early-stopping-patience must be at least 1.")
    if early_stopping_min_delta < 0:
        raise ValueError("--min-delta must be non-negative.")
    if optimizer_name not in OPTIMIZER_CHOICES:
        raise ValueError(f"--optimizer must be one of {OPTIMIZER_CHOICES}.")
    if weight_decay < 0:
        raise ValueError("--weight-decay must be non-negative.")
    if lr_scheduler not in LR_SCHEDULER_CHOICES:
        raise ValueError(f"--lr-scheduler must be one of {LR_SCHEDULER_CHOICES}.")
    if lr_scheduler_patience < 0:
        raise ValueError("--lr-patience must be non-negative.")
    if not 0.0 < lr_scheduler_factor < 1.0:
        raise ValueError("--lr-factor must be greater than 0 and less than 1.")
    if min_lr < 0:
        raise ValueError("--min-lr must be non-negative.")
    resolved_device = resolve_training_device(device, torch)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    manifest_rows = read_manifest(manifest_path)
    labels = labels_for_variant(model_variant)
    rows = [row for row in manifest_rows if row.split == "train"]
    validation_rows = [row for row in manifest_rows if row.split == "validation"]
    random.shuffle(rows)
    if limit is not None:
        rows = rows[:limit]
    if validation_limit is not None:
        validation_rows = validation_rows[:validation_limit]
    if not rows:
        raise ValueError("No training rows found in manifest.")
    if not validation_rows:
        raise ValueError("No validation rows found in manifest.")

    feature_cache = FeatureCache(feature_cache_dir) if feature_cache_dir is not None else None
    normalization = compute_feature_normalization(_features_for_rows(rows, feature_cache))
    dataset = ClipDataset(
        rows,
        feature_cache=feature_cache,
        normalization=normalization,
        labels=labels,
        model_variant=model_variant,
    )
    model = build_model(model_variant, num_classes=len(labels)).to(resolved_device)
    optimizer = _build_optimizer(
        model,
        optimizer_name=optimizer_name,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = _build_lr_scheduler(
        optimizer,
        scheduler_name=lr_scheduler,
        patience=lr_scheduler_patience,
        factor=lr_scheduler_factor,
        min_lr=min_lr,
    )
    loss_fn = torch.nn.CrossEntropyLoss()
    best_state_dict: dict[str, Any] | None = None
    best_metrics: dict[str, Any] | None = None
    best_epoch = 0
    history: list[dict[str, Any]] = []
    early_stopping = EarlyStoppingState(
        patience=early_stopping_patience,
        min_delta=early_stopping_min_delta,
    )
    reporter = ProgressReporter(progress)
    config = _build_training_config(
        run_id=run_id,
        purpose=purpose,
        model_name=model_name,
        dataset_name=dataset_name,
        dataset_scope=dataset_scope,
        manifest_path=manifest_path,
        output_path=output_path,
        epochs=epochs,
        limit=limit,
        seed=seed,
        learning_rate=learning_rate,
        optimizer=optimizer_name,
        weight_decay=weight_decay,
        lr_scheduler=lr_scheduler,
        lr_scheduler_patience=lr_scheduler_patience,
        lr_scheduler_factor=lr_scheduler_factor,
        min_lr=min_lr,
        batch_size=batch_size,
        device=resolved_device,
        feature_cache_dir=feature_cache_dir,
        notes=notes,
        labels=labels,
        model_variant=model_variant,
        early_stopping_patience=early_stopping_patience,
        early_stopping_min_delta=early_stopping_min_delta,
    )
    if run_dir is not None:
        write_run_state(
            RunState(
                run_dir=run_dir,
                config=config,
                train_rows=len(rows),
                validation_rows=len(validation_rows),
                history=history,
                best_epoch=best_epoch,
                best_metrics=best_metrics,
                status="running",
                stopped_early=False,
                early_stopping_epoch=None,
            )
        )

    try:
        for epoch in range(epochs):
            model.train()
            total_loss = 0.0
            total = 0
            indices = list(range(len(dataset)))
            random.shuffle(indices)
            total_batches = (len(indices) + batch_size - 1) // batch_size
            for start in range(0, len(indices), batch_size):
                batch = _batch([dataset[index] for index in indices[start : start + batch_size]])
                x, y = batch
                x = x.to(resolved_device)
                y = y.to(resolved_device)
                optimizer.zero_grad()
                logits = model(x)
                loss = loss_fn(logits, y)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach()) * len(y)
                total += len(y)
                reporter.training(
                    epoch=epoch + 1,
                    epochs=epochs,
                    batch=start // batch_size + 1,
                    batches=total_batches,
                    loss=total_loss / max(total, 1),
                    best_epoch=best_epoch,
                    best_filler_f1=(
                        None if best_metrics is None else class_metric(best_metrics, "filler", "f1")
                    ),
                    force=start + batch_size >= len(indices),
                )

            train_loss = total_loss / max(total, 1)
            reporter.validating(
                epoch=epoch + 1,
                epochs=epochs,
                train_loss=train_loss,
                best_epoch=best_epoch,
                best_filler_f1=(
                    None if best_metrics is None else class_metric(best_metrics, "filler", "f1")
                ),
            )
            validation_metrics = _validation_metrics(
                model,
                validation_rows,
                device=resolved_device,
                feature_cache=feature_cache,
                normalization=normalization,
                labels=labels,
                model_variant=model_variant,
            )
            is_best = _is_better_validation_score(
                validation_metrics,
                best_metrics,
                min_delta=early_stopping_min_delta,
            )
            if is_best:
                best_state_dict = {
                    key: value.detach().cpu().clone() for key, value in model.state_dict().items()
                }
                best_metrics = validation_metrics
                best_epoch = epoch + 1
                _trace_model_to_path(model, output_path, normalization, labels)
            scheduler_metric = class_metric(validation_metrics, "filler", "f1")
            if scheduler is not None:
                scheduler.step(scheduler_metric)
            stopped_now = early_stopping.update(epoch=epoch + 1, is_improvement=is_best)
            epoch_metrics = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "learning_rate": _optimizer_learning_rate(optimizer),
                "validation": validation_metrics,
                "is_best": is_best,
                "best_epoch": best_epoch,
                "best_filler_f1": class_metric(best_metrics, "filler", "f1"),
            }
            if scheduler is not None:
                epoch_metrics["lr_scheduler"] = {
                    "name": lr_scheduler,
                    "metric": "validation_filler_f1",
                    "metric_value": scheduler_metric,
                }
            if early_stopping.enabled:
                epoch_metrics["early_stopping"] = early_stopping.history_payload(
                    stopped=stopped_now
                )
            history.append(epoch_metrics)
            if run_dir is not None:
                _trace_model_to_path(
                    model,
                    run_dir / "artifacts" / "latest.pt",
                    normalization,
                    labels,
                )
                _trace_model_to_path(
                    model,
                    run_dir / "artifacts" / "epochs" / f"epoch-{epoch + 1:04d}.pt",
                    normalization,
                    labels,
                )
                write_run_state(
                    RunState(
                        run_dir=run_dir,
                        config=config,
                        train_rows=len(rows),
                        validation_rows=len(validation_rows),
                        history=history,
                        best_epoch=best_epoch,
                        best_metrics=best_metrics,
                        status="running",
                        stopped_early=early_stopping.stopped_epoch is not None,
                        early_stopping_epoch=early_stopping.stopped_epoch,
                    ),
                    latest_metrics=epoch_metrics,
                )
            reporter.epoch_done(
                epoch=epoch + 1,
                epochs=epochs,
                train_loss=train_loss,
                validation_metrics=validation_metrics,
                best_epoch=best_epoch,
                best_filler_f1=class_metric(best_metrics, "filler", "f1"),
                is_best=is_best,
            )
            if stopped_now:
                break
    except KeyboardInterrupt:
        reporter.finish()
        if run_dir is not None:
            write_run_state(
                RunState(
                    run_dir=run_dir,
                    config=config,
                    train_rows=len(rows),
                    validation_rows=len(validation_rows),
                    history=history,
                    best_epoch=best_epoch,
                    best_metrics=best_metrics,
                    status="interrupted",
                    stopped_early=early_stopping.stopped_epoch is not None,
                    early_stopping_epoch=early_stopping.stopped_epoch,
                ),
                latest_metrics=history[-1] if history else None,
            )
        raise

    reporter.finish()
    if best_state_dict is None or best_metrics is None:
        raise RuntimeError("Training finished without a best validation checkpoint.")
    model.to("cpu")
    model.load_state_dict(best_state_dict)
    _trace_model_to_path(model, output_path, normalization, labels)
    result = TrainingResult(
        output_path=output_path,
        run_dir=run_dir,
        config=config,
        best_epoch=best_epoch,
        best_metrics=best_metrics,
        history=history,
        train_rows=len(rows),
        validation_rows=len(validation_rows),
        epochs_completed=len(history),
        stopped_early=early_stopping.stopped_epoch is not None,
    )
    if run_dir is not None:
        write_run_state(
            RunState(
                run_dir=run_dir,
                config=config,
                train_rows=result.train_rows,
                validation_rows=result.validation_rows,
                history=result.history,
                best_epoch=result.best_epoch,
                best_metrics=result.best_metrics,
                status="completed",
                stopped_early=result.stopped_early,
                early_stopping_epoch=early_stopping.stopped_epoch,
            ),
            latest_metrics=history[-1] if history else None,
        )
    print(
        f"Selected epoch {best_epoch} with "
        f"val_filler_f1={class_metric(best_metrics, 'filler', 'f1'):.4f} "
        f"val_accuracy={best_metrics['accuracy']:.4f}"
    )
    if early_stopping.stopped_epoch is not None:
        print(
            f"Early stopping triggered at epoch {early_stopping.stopped_epoch} "
            f"after {early_stopping.epochs_without_improvement} epochs without improvement"
        )
    print(f"Wrote TorchScript model to {output_path}")
    if run_dir is not None:
        print(f"Wrote run directory to {run_dir}")
    return result


def write_run_metadata(result: TrainingResult) -> None:
    if result.run_dir is None:
        return
    write_run_state(
        RunState(
            run_dir=result.run_dir,
            config=result.config,
            train_rows=result.train_rows,
            validation_rows=result.validation_rows,
            history=result.history,
            best_epoch=result.best_epoch,
            best_metrics=result.best_metrics,
            status="completed",
            stopped_early=result.stopped_early,
            early_stopping_epoch=(
                result.history[-1].get("early_stopping", {}).get("stopped_epoch")
                if result.history
                else None
            ),
        ),
        latest_metrics=result.history[-1] if result.history else None,
    )


def write_run_state(state: RunState, latest_metrics: dict[str, Any] | None = None) -> None:
    run_dir = state.run_dir
    metrics_dir = run_dir / "metrics"
    config_payload = asdict(state.config) | {
        "status": state.status,
        "epochs_completed": len(state.history),
        "best_epoch": state.best_epoch or None,
        "train_rows": state.train_rows,
        "validation_rows": state.validation_rows,
        "early_stopped": state.stopped_early,
        "early_stopping_epoch": state.early_stopping_epoch,
    }
    write_yaml(run_dir / "config.yaml", config_payload)
    write_json(
        metrics_dir / "validation.json",
        {
            "best_epoch": state.best_epoch or None,
            "metrics": state.best_metrics,
        },
    )
    if latest_metrics is not None:
        write_json(metrics_dir / "latest.json", latest_metrics)
    write_json(metrics_dir / "history.json", state.history)
    write_jsonl(run_dir / "logs" / "train.jsonl", state.history)


def resolve_run_paths(
    *,
    output_path: Path | None,
    run_dir: Path | None,
    runs_dir: Path | None,
    run_name: str | None,
    purpose: str,
    dataset_name: str,
    dataset_scope: str,
    model_name: str,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    seed: int,
    limit: int | None,
    validation_limit: int | None,
) -> tuple[Path, Path | None, str | None]:
    if run_dir is not None and runs_dir is not None:
        raise ValueError("Use either --run-dir or --runs-dir, not both.")

    resolved_run_dir: Path | None = None
    run_id: str | None = None
    if run_dir is not None:
        resolved_run_dir = run_dir
        run_id = run_name or run_dir.name
    elif runs_dir is not None:
        run_id = run_name or format_run_id(
            timestamp=datetime.now(),
            purpose=purpose,
            dataset_scope=dataset_scope,
            dataset=dataset_name,
            model=model_name,
            epochs=epochs,
            learning_rate=learning_rate,
            batch_size=batch_size,
            seed=seed,
            limit=limit,
        )
        resolved_run_dir = unique_run_dir(runs_dir, run_id)

    if output_path is None:
        output_path = (
            resolved_run_dir / "artifacts" / "best.pt"
            if resolved_run_dir is not None
            else DEFAULT_RUNS_DIR / "manual" / "artifacts" / "best.pt"
        )

    return output_path, resolved_run_dir, run_id


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a small CNN on PodcastFillers clips.")
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--runs-dir",
        type=Path,
        help="Directory for durable training runs. Defaults to reports/runs.",
    )
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--run-name")
    parser.add_argument("--purpose", default="train")
    parser.add_argument("--dataset-name", default=DATASET_NAME)
    parser.add_argument("--dataset-scope", default="full-clips")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument(
        "--variant",
        choices=MODEL_VARIANTS,
        default=BASELINE_VARIANT,
        help="Training variant: 3-class baseline, binary filler detector, or stronger CNN.",
    )
    parser.add_argument("--notes", default="")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        help="Stop after N validation epochs without a validation filler-F1-first improvement.",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=0.0,
        help=(
            "Minimum validation filler F1 gap before accuracy is no longer treated "
            "as a tie-breaker."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--optimizer", choices=OPTIMIZER_CHOICES, default="adam")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lr-scheduler", choices=LR_SCHEDULER_CHOICES, default="none")
    parser.add_argument("--lr-patience", type=int, default=3)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--device",
        choices=DEVICE_CHOICES,
        default="cpu",
        help="Torch training device. Use 'mps' for Apple Silicon GPU or 'auto' to prefer GPU.",
    )
    parser.add_argument("--progress", choices=PROGRESS_MODES, default="auto")
    parser.add_argument(
        "--feature-cache-dir",
        type=Path,
        default=Path("data/processed/feature_cache"),
    )
    parser.add_argument("--no-feature-cache", action="store_true")
    args = parser.parse_args(argv)
    if args.run_dir is not None and args.runs_dir is not None:
        parser.error("Use either --run-dir or --runs-dir, not both.")

    output_path, run_dir, run_id = resolve_run_paths(
        output_path=args.output,
        run_dir=args.run_dir,
        runs_dir=(
            args.runs_dir
            if args.runs_dir is not None
            else (None if args.run_dir is not None else DEFAULT_RUNS_DIR)
        ),
        run_name=args.run_name,
        purpose=args.purpose,
        dataset_name=args.dataset_name,
        dataset_scope=args.dataset_scope,
        model_name=args.model_name,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        seed=args.seed,
        limit=args.limit,
        validation_limit=args.validation_limit,
    )
    train(
        args.manifest,
        output_path,
        limit=args.limit,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        optimizer_name=args.optimizer,
        weight_decay=args.weight_decay,
        lr_scheduler=args.lr_scheduler,
        lr_scheduler_patience=args.lr_patience,
        lr_scheduler_factor=args.lr_factor,
        min_lr=args.min_lr,
        seed=args.seed,
        validation_limit=args.validation_limit,
        feature_cache_dir=None if args.no_feature_cache else args.feature_cache_dir,
        run_dir=run_dir,
        run_id=run_id,
        purpose=args.purpose,
        dataset_name=args.dataset_name,
        dataset_scope=args.dataset_scope,
        model_name=args.model_name,
        model_variant=args.variant,
        notes=args.notes,
        progress=args.progress,
        device=args.device,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.min_delta,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
