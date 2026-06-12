# Models

This directory is only for manually copied or legacy model artifacts.

Normal training and benchmark runs now write generated models under `reports/`:

```text
reports/runs/<run-id>/artifacts/best.pt
reports/benchmarks/<run-id>/variants/<variant>/artifacts/best.pt
```

Those generated artifacts are ignored by git.
