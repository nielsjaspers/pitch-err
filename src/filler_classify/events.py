from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Prediction:
    timestamp_seconds: float
    label: str
    confidence: float


@dataclass(frozen=True)
class RuntimeEvent:
    timestamp_seconds: float
    label: str
    confidence: float


def predictions_to_events(
    predictions: list[Prediction],
    *,
    filler_threshold: float = 0.6,
    cooldown_seconds: float = 1.0,
) -> list[RuntimeEvent]:
    events: list[RuntimeEvent] = []
    last_filler_at = -1_000_000.0
    for prediction in predictions:
        if prediction.label != "filler" or prediction.confidence < filler_threshold:
            continue
        if prediction.timestamp_seconds - last_filler_at < cooldown_seconds:
            continue
        events.append(
            RuntimeEvent(
                timestamp_seconds=prediction.timestamp_seconds,
                label="filler",
                confidence=prediction.confidence,
            )
        )
        last_filler_at = prediction.timestamp_seconds
    return events
