# Reports

Generated evaluation metrics and figures belong here.

Typical outputs:

```text
reports/runs/<run-id>/
reports/runs/<run-id>/artifacts/best.pt
reports/metrics/test_metrics.json
reports/metrics/test_confusion.csv
reports/benchmarks/<run-id>/
reports/benchmarks/<run-id>/variants/<variant>/artifacts/best.pt
reports/benchmarks/<run-id>/plots/
```

Benchmark run directories contain JSON/CSV metrics plus matplotlib PNG/SVG plots.
Standalone training run directories contain model checkpoints, metrics, logs,
and config files. Generated report artifacts are ignored by git.
