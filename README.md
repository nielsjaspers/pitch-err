# PodcastFillers Live Filler Detector

This repo is a Python/`uv` mono-repo for training, evaluating, file inference, and Raspberry Pi 5 live inference for acoustic filler detection.

The local dataset is expected at:

```text
data/raw/PodcastFillers/
```

That directory is intentionally ignored by git. The v1 training set uses only consolidated `train`, `validation`, and `test` clips from `metadata/PodcastFillers.csv`. The `extra` clips and rows with `label_consolidated_vocab == "None"` are excluded from the main manifest.

## Labels

The model predicts three runtime classes:

```text
Uh, Um                  -> filler
Words, Repetitions      -> speech
Breath, Laughter, Music -> noise
```

Long silence is not trained as a model class. It is detected at runtime with an energy/VAD threshold.

## Setup

For the full laptop, Pico, microphone, and haptic motor setup, use
[`docs/SETUP.md`](docs/SETUP.md).

```bash
uv sync --extra dev
```

Training needs the heavier optional dependencies:

```bash
uv sync --extra dev --extra train
```

## Manifest

Build the local manifest:

```bash
uv run filler-manifest \
  --dataset-root data/raw/PodcastFillers \
  --output data/processed/manifest.csv
```

The command reports source and target label counts and verifies that every clip path exists by default.

## Training

Smoke test a small subset:

```bash
uv run filler-train \
  --manifest data/processed/manifest.csv \
  --limit 256 \
  --epochs 1
```

Full training uses the same command without `--limit`. By default, standalone
training writes a durable run under `reports/runs/<run-id>/`. The exported model
is `artifacts/best.pt` inside that run, with label and normalization sidecars
next to it.

Training variants are explicit:

```bash
uv run filler-train --variant baseline3 --manifest data/processed/manifest.csv
uv run filler-train --variant binary --manifest data/processed/manifest.csv
uv run filler-train --variant strong_cnn --manifest data/processed/manifest.csv
```

`baseline3` is the existing 3-class CNN. `binary` trains `filler` vs `non_filler` while still using the original speech/noise rows. `strong_cnn` is a deeper from-scratch CNN for the same log-mel input shape, not a pretrained model.

By default, training runs for every requested epoch. To stop once validation no
longer improves, enable patience-based early stopping:

```bash
uv run filler-train \
  --manifest data/processed/manifest.csv \
  --epochs 50 \
  --early-stopping-patience 5
```

Improvement uses the same rule as best-checkpoint selection: validation filler F1
first, then validation accuracy as the tie-breaker. `--min-delta` controls how
large the filler F1 gap must be before accuracy is no longer treated as a
tie-breaker. The exported model is still the best validation checkpoint, not the
last completed epoch.

The default optimizer path is unchanged: `Adam`, no weight decay, and no scheduler.
For `strong_cnn` experiments, use explicit regularization and scheduler knobs:

```bash
uv run filler-train \
  --variant strong_cnn \
  --manifest data/processed/manifest.csv \
  --epochs 50 \
  --optimizer adamw \
  --weight-decay 0.0001 \
  --lr-scheduler plateau \
  --lr-patience 3 \
  --lr-factor 0.5 \
  --early-stopping-patience 8
```

Training runs on CPU by default. On Apple Silicon, pass `--device mps` to train on
the local GPU, or `--device auto` to prefer MPS, then CUDA, then CPU. The saved
TorchScript artifact is exported on CPU so it can still run on Raspberry Pi.

Tracked training run:

```bash
uv run filler-train \
  --manifest data/processed/manifest.csv \
  --purpose full \
  --dataset-scope clips \
  --epochs 50 \
  --learning-rate 0.0001 \
  --batch-size 32 \
  --seed 42 \
  --device mps \
  --progress auto \
  --notes "first full run after Pico UDP feedback path"
```

This creates a timestamped run directory and updates it during training. `config.yaml`,
`metrics/history.json`, `metrics/latest.json`, `metrics/validation.json`, and
`logs/train.jsonl` are written at the start and after every completed epoch.
`artifacts/latest.pt` tracks the latest completed epoch, `artifacts/best.pt` tracks
the best validation checkpoint so far, and `artifacts/epochs/epoch-XXXX.pt` keeps
per-epoch checkpoints. Label and normalization sidecars are written beside each
TorchScript checkpoint.

`--progress auto` uses an inline progress bar in an interactive terminal and falls back
to one summary line per epoch when output is redirected. Use `--progress bar`, `lines`,
or `none` to force a mode.

## Evaluation

```bash
uv run filler-evaluate \
  --manifest data/processed/manifest.csv \
  --model reports/runs/<run-id>/artifacts/best.pt \
  --split test \
  --output-dir reports/metrics
```

## Benchmark reports

The benchmark suite trains and compares `baseline3`, `binary`, and `strong_cnn`, then runs live-like 1 second sliding-window evaluation over full episode WAVs:

```bash
uv run --extra train filler-benchmark \
  --profile smoke \
  --run-name smoke-check
```

Run all models for a chosen epoch count with report-style defaults:

```bash
uv run --extra train filler-benchmark \
  --profile report \
  --run-name report-X-epochs \
  --epochs X
```

Outputs are written under `reports/benchmarks/<run-id>/` and are ignored by git.
See [`docs/TRAINING_AND_BENCHMARKING.md`](docs/TRAINING_AND_BENCHMARKING.md)
for profiles, model export paths, generated CSV/JSON/PNG/SVG files, and how to
read the results. See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for the
benchmark output reference.

## File inference

```bash
uv run filler-infer-file \
  --model reports/runs/<run-id>/artifacts/best.pt \
  --wav path/to/audio.wav
```

File inference uses the same 1 second window and hop logic as live inference, and also emits `silence_long` events from VAD.

## Live inference

```bash
uv run filler-infer-live \
  --model reports/runs/<run-id>/artifacts/best.pt \
  --listen-host 0.0.0.0 \
  --listen-port 5005 \
  --feedback-url udp://192.168.4.1:5006
```

The expected recording stream is 16 kHz mono signed 16-bit PCM over UDP. The recording
Pico also receives UDP feedback packets and drives the onboard LED plus DRV2605L haptic
motor when `filler` or `silence_long` events are detected. See
`firmware/recording_pico/README.md` for firmware-specific notes.

## Project layout

```text
src/filler_classify/   Python package
tests/                 Unit tests
data/raw/              Local dataset, gitignored
data/processed/        Generated manifests/features, gitignored
reports/runs/          Standalone training runs and model artifacts
reports/benchmarks/    Benchmark runs, model artifacts, metrics, and plots
firmware/              Pico firmware and firmware-specific setup notes
```
