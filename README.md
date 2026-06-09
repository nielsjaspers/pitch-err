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
  --output models/filler_cnn.pt \
  --limit 256 \
  --epochs 1
```

Full training uses the same command without `--limit`. The exported artifact is TorchScript plus a sidecar JSON file with the label order.

## Evaluation

```bash
uv run filler-evaluate \
  --manifest data/processed/manifest.csv \
  --model models/filler_cnn.pt \
  --split test \
  --output-dir reports/metrics
```

## File inference

```bash
uv run filler-infer-file \
  --model models/filler_cnn.pt \
  --wav path/to/audio.wav
```

File inference uses the same 1 second window and hop logic as live inference, and also emits `silence_long` events from VAD.

## Live inference

```bash
uv run filler-infer-live \
  --model models/longer_filler_cnn.pt \
  --listen-host 0.0.0.0 \
  --listen-port 5005 \
  --feedback-url udp://192.168.4.1:5006
```

The expected recording stream is 16 kHz mono signed 16-bit PCM over UDP. The recording
Pico can also receive simple UDP feedback packets and blink its onboard LED when a
filler is detected. See `firmware/recording_pico/README.md` for the `mpremote` setup.

## Project layout

```text
src/filler_classify/   Python package
tests/                 Unit tests
data/raw/              Local dataset, gitignored
data/processed/        Generated manifests/features, gitignored
models/                Generated model artifacts, gitignored
reports/               Generated metrics and figures
firmware/              Pico firmware notes/placeholders
```
