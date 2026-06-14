# Training and Benchmarking Workflow

Use `filler-benchmark` when you want the complete workflow:

- train `baseline3`, `binary`, and `strong_cnn`
- export the best TorchScript checkpoint for each trained model
- run centered-clip validation during training
- run live-like full-episode window evaluation after training
- write CSV and JSON metrics
- write PNG and SVG plots when plots are enabled

`filler-train` is still useful for one-off model training. For model comparison
and report output, prefer `filler-benchmark`.

## Directory Model

Generated training and benchmark artifacts live under `reports/`.

```text
reports/runs/<run-id>/          standalone filler-train runs
reports/benchmarks/<run-id>/    train plus benchmark runs
```

The old split between top-level `runs/`, top-level `models/`, and `reports/`
was confusing. Normal training now uses `reports/runs` by default, and
benchmarks continue to use `reports/benchmarks`. Both layouts include model
artifacts, metrics, logs, and configuration in the same run directory so partial
progress survives interruptions.

You can still pass `--output path/to/model.pt` or `--run-dir path/to/run` when
you need a custom location, but the documented workflow keeps generated output
under `reports/`.

## Prerequisites

Install the training and plotting dependencies:

```bash
uv sync --extra dev --extra train
```

Build the manifest if it does not exist yet:

```bash
uv run filler-manifest \
  --dataset-root data/raw/PodcastFillers \
  --output data/processed/manifest.csv
```

Live-like benchmark evaluation also needs full episode WAVs under:

```text
data/raw/PodcastFillers/audio/episode_wav/<split>/
```

The default evaluation split is `test`.

## One Command For All Models

To train all model variants for `X` epochs, export each best model, benchmark
them, and write all result files with plots:

```bash
uv run --extra train filler-benchmark \
  --mode full \
  --run-name my-run \
  --epochs X \
  --device auto \
  --progress lines
```

By default, `filler-benchmark` trains all variants:

```text
baseline3
binary
strong_cnn
```

You can restrict the run with `--variants`, but final comparison runs should keep
all three unless you are intentionally debugging one model.

## Profiles

Profiles are shortcuts for common benchmark configurations. They set defaults,
but explicit flags still win. For example, `--profile quick --epochs 5` uses the
quick profile limits but trains for 5 epochs.

### `smoke`

Use this to verify that the full benchmark pipeline works.

```bash
uv run --extra train filler-benchmark \
  --profile smoke \
  --run-name smoke-check
```

Defaults:

- `--mode smoke`
- `--epochs 1`
- `--train-limit 96`
- `--validation-limit 48`
- `--eval-episode-limit 1`
- `--eval-window-limit 80`
- `--seed 13`
- `--progress lines`

This is not model evidence. It is a pipeline check.

### `quick`

Use this when you want a bounded all-model comparison without waiting for a full
report run.

```bash
uv run --extra train filler-benchmark \
  --profile quick \
  --run-name quick-compare
```

Defaults:

- `--mode smoke`
- `--epochs 3`
- `--train-limit 2048`
- `--validation-limit 512`
- `--eval-episode-limit 2`
- `--eval-window-limit 2000`
- `--optimizer adamw`
- `--weight-decay 0.0001`
- `--lr-scheduler plateau`
- `--lr-patience 2`
- `--lr-factor 0.5`
- `--early-stopping-patience 3`
- `--seed 13`
- `--progress lines`

This is directional evidence only. It can reveal obvious failures, such as a
variant getting high centered validation F1 but weak live-window performance.

### `report`

Use this for documentation-grade candidate runs.

```bash
uv run --extra train filler-benchmark \
  --profile report \
  --run-name final-v1
```

Defaults:

- `--mode full`
- `--epochs 30`
- `--seeds 13 37 101`
- `--optimizer adamw`
- `--weight-decay 0.0001`
- `--lr-scheduler plateau`
- `--lr-patience 3`
- `--lr-factor 0.5`
- `--early-stopping-patience 5`
- `--device auto`
- `--progress lines`

This profile removes smoke limits. It trains every selected variant once per
seed, evaluates full available episode audio for the configured split, and
writes aggregate mean/std metrics across seeds.

## Strong CNN Defaults

The default training path remains conservative:

- optimizer: `adam`
- weight decay: `0.0`
- LR scheduler: `none`
- seed: `13`

The stronger CNN should be evaluated with explicit regularization rather than
hidden special behavior. Use AdamW, small weight decay, and plateau scheduling as
benchmark conditions:

```bash
uv run --extra train filler-benchmark \
  --profile report \
  --run-name strong-cnn-regularized \
  --epochs X \
  --optimizer adamw \
  --weight-decay 0.0001 \
  --lr-scheduler plateau \
  --lr-patience 3 \
  --lr-factor 0.5
```

The same optimizer settings apply to all variants in that benchmark run. That is
intentional: changing regularization only for `strong_cnn` would make the
architecture comparison harder to defend.

## Output Layout

Every benchmark run writes to:

```text
reports/benchmarks/<run-id>/
```

The run directory is the export of the benchmark. It is ignored by git because it
contains generated model and report artifacts.

Important top-level files:

```text
config.json
summary_metrics.csv
summary_metrics.json
aggregate_metrics.csv
aggregate_metrics.json
variant_results.json
architecture_summary.csv
architecture_summary.json
source_label_distribution.csv
plots/
```

`summary_metrics.*` contains one row per variant and seed. `aggregate_metrics.*`
contains mean and standard deviation by variant across seeds. If you run one
seed, the aggregate standard deviations are `0.0`.

Plots are written under:

```text
reports/benchmarks/<run-id>/plots/
```

The plotter writes both `.png` and `.svg` files. If matplotlib is not available,
rerun with `--skip-plots`; JSON and CSV outputs are still written.

## Model Exports

Standalone `filler-train` writes its best model here by default:

```text
reports/runs/<run-id>/artifacts/best.pt
```

For a single-seed run, each best model export is here:

```text
reports/benchmarks/<run-id>/variants/<variant>/artifacts/best.pt
```

For a multi-seed run, each best model export is here:

```text
reports/benchmarks/<run-id>/variants/<variant>/seed-<seed>/artifacts/best.pt
```

Each TorchScript checkpoint has sidecars:

```text
best.pt.labels.json
best.pt.normalization.json
```

The label sidecar records the output label order. The normalization sidecar
records the training-feature mean and standard deviation used by evaluation and
inference.

Tracked training runs also write:

```text
artifacts/latest.pt
artifacts/epochs/epoch-XXXX.pt
metrics/history.json
metrics/latest.json
metrics/validation.json
logs/train.jsonl
config.yaml
```

`best.pt` is the model selected by validation filler F1, with validation
accuracy as the tie-breaker. It is not simply the last epoch.

## How To Read Results

Start with these files:

```text
aggregate_metrics.csv
summary_metrics.csv
plots/variant_f1_comparison.png
plots/validation_live_gap.png
plots/event_threshold_f1.png
plots/event_precision_recall_tradeoff.png
plots/source_false_positives.png
plots/false_positives_per_hour.png
```

Do not pick a model using centered validation F1 alone. For this project,
live-window false positives matter. Compare at least:

- `validation_filler_f1`
- `window_filler_precision`
- `window_filler_recall`
- `window_filler_f1`
- `event_filler_precision`
- `event_filler_recall`
- `event_filler_f1`
- `event_false_positives_per_hour`

The threshold sweep files show how each model behaves as the filler confidence
threshold changes:

```text
variants/<variant>/threshold_sweep.csv
variants/<variant>/seed-<seed>/threshold_sweep.csv
variants/<variant>/event_threshold_sweep.csv
variants/<variant>/seed-<seed>/event_threshold_sweep.csv
```

For live use, a model with slightly lower recall and far fewer false positives
may be better than a model that fires constantly.

## Common Commands

Fast pipeline check:

```bash
uv run --extra train filler-benchmark \
  --profile smoke \
  --run-name smoke-check
```

Bounded comparison for all models:

```bash
uv run --extra train filler-benchmark \
  --profile quick \
  --run-name quick-compare
```

Run all models for exactly `X` epochs with report-style settings:

```bash
uv run --extra train filler-benchmark \
  --profile report \
  --run-name report-X-epochs \
  --epochs X
```

Rerun live-like evaluation and regenerate plots from an existing benchmark run
without retraining:

```bash
uv run --extra train filler-benchmark \
  --reuse-run reports/benchmarks/final-v1-02 \
  --run-name final-v1-02-rebench
```

Run only `strong_cnn` while debugging:

```bash
uv run --extra train filler-benchmark \
  --profile quick \
  --variants strong_cnn \
  --run-name strong-cnn-debug
```

Run without plots:

```bash
uv run --extra train filler-benchmark \
  --profile quick \
  --skip-plots
```

Use CPU explicitly:

```bash
uv run --extra train filler-benchmark \
  --profile quick \
  --device cpu
```

Use Apple Silicon or CUDA when available:

```bash
uv run --extra train filler-benchmark \
  --profile report \
  --device auto
```
