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

## Smoke benchmark

Smoke mode trains all three variants for one epoch on small row limits and evaluates a capped number of live-like windows. It is meant to verify the pipeline, not to produce final numbers.

```bash
uv run --extra train filler-benchmark \
  --mode smoke \
  --progress lines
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
  --mode full \
  --epochs 30 \
  --batch-size 32 \
  --learning-rate 0.001 \
  --early-stopping-patience 5 \
  --device auto \
  --progress lines
```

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
  --mode full \
  --run-name final-benchmark \
  --epochs 30 \
  --early-stopping-patience 5 \
  --device auto
```

## Outputs

Each run writes to `reports/benchmarks/<run-id>/`, which is ignored by git.

Important files:

- `config.json`: command, seed, split, limits, thresholds, manifest hash, and model settings.
- `summary_metrics.csv` and `summary_metrics.json`: side-by-side variant comparison.
- `architecture_summary.csv` and `architecture_summary.json`: labels, input shape, parameter count, and model structure.
- `source_label_distribution.csv`: distribution for the evaluated split.
- `variants/<variant>/summary.json`: per-variant headline metrics.
- `variants/<variant>/live_metrics.json`: full live-like metric payload.
- `variants/<variant>/live_confusion.csv`: binary live-window confusion matrix.
- `variants/<variant>/threshold_sweep.csv`: precision, recall, F1, and false positives per hour by threshold.
- `variants/<variant>/source_breakdown.csv`: errors by target/source label.
- `variants/<variant>/runtime.csv`: throughput and latency measurements per evaluated episode.
- `plots/*.png` and `plots/*.svg`: report-ready matplotlib figures when plots are enabled.

The live-like metrics are stricter than centered clip evaluation. A positive window is any 1 second window that overlaps a filler annotation. Event metrics apply the filler threshold and cooldown, then greedily match predictions to annotated filler events within the configured tolerance.

## Limitations

The suite uses the PodcastFillers full episode WAVs when they are available. If those files are missing, the current benchmark cannot honestly claim continuous-audio evaluation; rebuild or restore `data/raw/PodcastFillers/audio/episode_wav/` before using the results in final documentation.

False positives per hour is computed from the evaluated window duration. In smoke mode that duration is intentionally tiny, so the rate can look extreme. Use full mode or an explicit larger `--eval-window-limit` for report numbers.
