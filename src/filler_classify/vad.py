from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import SAMPLE_RATE


@dataclass(frozen=True)
class SilenceEvent:
    start_seconds: float
    end_seconds: float
    label: str = "silence_long"


def rms_dbfs(audio: np.ndarray) -> float:
    if len(audio) == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float32)))))
    if rms <= 1e-8:
        return -120.0
    return 20.0 * np.log10(rms)


def is_silent(audio: np.ndarray, *, threshold_dbfs: float = -45.0) -> bool:
    return rms_dbfs(audio) < threshold_dbfs


def detect_long_silence(
    audio: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE,
    threshold_dbfs: float = -45.0,
    min_duration_seconds: float = 1.5,
    frame_seconds: float = 0.1,
) -> list[SilenceEvent]:
    frame_size = max(1, int(round(frame_seconds * sample_rate)))
    min_frames = max(1, int(round(min_duration_seconds / frame_seconds)))
    events: list[SilenceEvent] = []
    run_start: int | None = None
    silent_frames = 0

    for frame_index, start in enumerate(range(0, len(audio), frame_size)):
        frame = audio[start : start + frame_size]
        if is_silent(frame, threshold_dbfs=threshold_dbfs):
            if run_start is None:
                run_start = frame_index
            silent_frames += 1
            continue

        if run_start is not None and silent_frames >= min_frames:
            events.append(
                SilenceEvent(
                    start_seconds=run_start * frame_seconds,
                    end_seconds=frame_index * frame_seconds,
                )
            )
        run_start = None
        silent_frames = 0

    if run_start is not None and silent_frames >= min_frames:
        events.append(
            SilenceEvent(
                start_seconds=run_start * frame_seconds,
                end_seconds=min(len(audio) / sample_rate, (run_start + silent_frames) * frame_seconds),
            )
        )
    return events
