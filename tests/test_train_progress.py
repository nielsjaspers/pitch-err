from __future__ import annotations

from io import StringIO

import numpy as np

from filler_classify.metrics import classification_metrics
from filler_classify.train import ProgressReporter


class TtyBuffer(StringIO):
    def isatty(self) -> bool:
        return True


def test_auto_progress_uses_inline_bar_for_tty_stream() -> None:
    stream = TtyBuffer()
    reporter = ProgressReporter("auto", stream=stream)

    reporter.training(
        epoch=1,
        epochs=2,
        batch=1,
        batches=4,
        loss=0.5,
        best_epoch=0,
        best_filler_f1=None,
        force=True,
    )
    reporter.finish()

    output = stream.getvalue()
    assert "\repoch 1/2" in output
    assert "batch 1/4" in output
    assert output.endswith("\n")


def test_line_progress_keeps_epoch_summary_line() -> None:
    stream = StringIO()
    reporter = ProgressReporter("lines", stream=stream)
    metrics = classification_metrics(
        np.array(
            [
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
            ],
            dtype=np.int64,
        ),
        ["filler", "speech", "noise"],
    )

    reporter.epoch_done(
        epoch=1,
        epochs=2,
        train_loss=0.5,
        validation_metrics=metrics,
        best_epoch=1,
        best_filler_f1=1.0,
        is_best=True,
    )

    output = stream.getvalue()
    assert "epoch=1" in output
    assert "val_filler_f1=1.0000" in output
    assert "new_best" in output
