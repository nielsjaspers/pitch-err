# Benchmark and Reporting Suite

The benchmark suite trains and compares three from-scratch CNN variants:

- `baseline3`: current 3-class CNN with `filler`, `speech`, and `noise`.
- `binary`: same CNN shape, but labels become `filler` and `non_filler`. Speech and noise rows are still kept for subgroup reporting.
- `strong_cnn`: deeper custom CNN for log-mel tensors. It keeps the `[batch, 1, 64, 98]` input contract and does not use pretrained weights.

The live-like evaluation reads full episode WAV files from `data/raw/PodcastFillers/audio/episode_wav/<split>/`. It runs 1 second windows with the same default 0.5 second hop used by file and live inference, then evaluates filler detection as a window and event problem.

## Setup

The plotter uses matplotlib through the training/reporting extra:

```bash
uv sync --extra dev --extra train
```

If matplotlib is unavailable, `filler-benchmark --skip-plots` still writes JSON and CSV files.

For the full train/export/benchmark workflow and profile recommendations, see
[`docs/TRAINING_AND_BENCHMARKING.md`](TRAINING_AND_BENCHMARKING.md).

## Smoke benchmark

Smoke mode trains all three variants for one epoch on small row limits and evaluates a capped number of live-like windows. It is meant to verify the pipeline, not to produce final numbers.

```bash
uv run --extra train filler-benchmark \
  --profile smoke \
  --run-name smoke-check
```

Useful faster debug command:

```bash
uv run --extra train filler-benchmark \
  --mode smoke \
  --variants baseline3 \
  --train-limit 16 \
  --validation-limit 8 \
  --eval-episode-limit 1 \
  --eval-window-limit 8 \
  --skip-plots \
  --progress none
```

## Full benchmark

Full mode removes the smoke limits unless you pass explicit limits. This can take a long time because it trains three models and evaluates dense sliding windows over episode audio.

```bash
uv run --extra train filler-benchmark \
  --profile report \
  --run-name final-benchmark
```

Use `--epochs X` with `--profile report` when you want a specific epoch budget.
The default training configuration without a profile is still plain Adam with no
weight decay and no scheduler. The `report` profile opts into AdamW, weight
decay, plateau scheduling, early stopping, and three seeds.

Early stopping is disabled unless `--early-stopping-patience` is set. When it is
enabled, every variant uses the same patience and `--min-delta` settings, and
the benchmark still evaluates each variant's best validation checkpoint. The
delta setting controls when validation filler F1 is considered meaningfully
different before falling back to validation accuracy as the tie-breaker. Use the
same early-stopping settings across `baseline3`, `binary`, and `strong_cnn` for
final report numbers; changing patience per variant makes the comparison less
defensible.

Use a fixed run name when you want stable paths for report references:

```bash
uv run --extra train filler-benchmark \
  --profile report \
  --run-name final-benchmark \
  --epochs 30
```

## Re-evaluate existing models

Use `--reuse-run` when the models are already trained and you only want to rerun
live-like evaluation, threshold sweeps, CSV output, and plots:

```bash
uv run --extra train filler-benchmark \
  --reuse-run reports/benchmarks/final-v1-02 \
  --run-name final-v1-02-rebench
```

This does not retrain models. It reads each variant's `artifacts/best.pt`,
training history, and summary from the source run, then writes a fresh benchmark
report under `reports/benchmarks/<run-name>/`.

## Outputs

Each run writes to `reports/benchmarks/<run-id>/`, which is ignored by git.

Important files:

- `config.json`: command, seed, split, limits, thresholds, manifest hash, and model settings.
- `summary_metrics.csv` and `summary_metrics.json`: seed-level side-by-side variant comparison.
- `aggregate_metrics.csv` and `aggregate_metrics.json`: mean and standard deviation by variant across seeds.
- `architecture_summary.csv` and `architecture_summary.json`: labels, input shape, parameter count, and model structure.
- `source_label_distribution.csv`: distribution for the evaluated split.
- `variants/<variant>/summary.json`: per-variant headline metrics for a single-seed run.
- `variants/<variant>/seed-<seed>/summary.json`: per-variant headline metrics for a multi-seed run.
- `variants/<variant>/live_metrics.json` or `variants/<variant>/seed-<seed>/live_metrics.json`: full live-like metric payload.
- `variants/<variant>/threshold_sweep.csv` or `variants/<variant>/seed-<seed>/threshold_sweep.csv`: precision, recall, F1, and false positives per hour by threshold.
- `variants/<variant>/event_threshold_sweep.csv` or `variants/<variant>/seed-<seed>/event_threshold_sweep.csv`: event precision, recall, F1, and false positives per hour by threshold after cooldown and event matching.
- `variants/<variant>/source_breakdown.csv` or `variants/<variant>/seed-<seed>/source_breakdown.csv`: errors by target/source label.
- `variants/<variant>/runtime.csv` or `variants/<variant>/seed-<seed>/runtime.csv`: throughput and latency measurements per evaluated episode.
- `plots/*.png` and `plots/*.svg`: report-ready matplotlib figures when plots are enabled.

The live-like metrics are stricter than centered clip evaluation. A positive window is any 1 second window that overlaps a filler annotation. Event metrics apply the filler threshold and cooldown, then greedily match predictions to annotated filler events within the configured tolerance.

## Limitations

The suite uses the PodcastFillers full episode WAVs when they are available. If those files are missing, the current benchmark cannot honestly claim continuous-audio evaluation; rebuild or restore `data/raw/PodcastFillers/audio/episode_wav/` before using the results in final documentation.

False positives per hour is computed from the evaluated window duration. In smoke mode that duration is intentionally tiny, so the rate can look extreme. Use full mode or an explicit larger `--eval-window-limit` for report numbers.
