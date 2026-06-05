from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

DEFAULT_FILLER_THRESHOLD = 0.6
DEFAULT_FILLER_COOLDOWN_SECONDS = 1.0
DEFAULT_SILENCE_MIN_SECONDS = 1.0
DEFAULT_SILENCE_REPEAT_SECONDS = 3.0
SECONDS_EPSILON = 1e-9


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


def prediction_from_probabilities(
    *,
    timestamp_seconds: float,
    labels: Sequence[str],
    probabilities: Sequence[float],
    filler_threshold: float = DEFAULT_FILLER_THRESHOLD,
) -> Prediction:
    probabilities = [float(probability) for probability in probabilities]
    if len(labels) != len(probabilities):
        raise ValueError("Labels and probabilities must have the same length.")

    best_index = max(range(len(probabilities)), key=lambda index: probabilities[index])
    if labels[best_index] == "filler" and probabilities[best_index] < filler_threshold:
        non_filler_indices = [index for index, label in enumerate(labels) if label != "filler"]
        if non_filler_indices:
            best_index = max(non_filler_indices, key=lambda index: probabilities[index])

    return Prediction(
        timestamp_seconds=timestamp_seconds,
        label=labels[best_index],
        confidence=probabilities[best_index],
    )


def predictions_to_events(
    predictions: list[Prediction],
    *,
    filler_threshold: float = DEFAULT_FILLER_THRESHOLD,
    cooldown_seconds: float = DEFAULT_FILLER_COOLDOWN_SECONDS,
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


@dataclass
class LiveEventState:
    filler_threshold: float = DEFAULT_FILLER_THRESHOLD
    filler_cooldown_seconds: float = DEFAULT_FILLER_COOLDOWN_SECONDS
    silence_min_duration_seconds: float = DEFAULT_SILENCE_MIN_SECONDS
    silence_repeat_seconds: float = DEFAULT_SILENCE_REPEAT_SECONDS
    last_filler_at: float | None = None
    silent_since: float | None = None
    last_silence_event_at: float | None = None

    def events_for_window(
        self,
        prediction: Prediction,
        *,
        is_silent_window: bool,
        window_start_seconds: float | None = None,
    ) -> list[RuntimeEvent]:
        events: list[RuntimeEvent] = []
        if self._should_emit_filler(prediction):
            events.append(
                RuntimeEvent(
                    timestamp_seconds=prediction.timestamp_seconds,
                    label="filler",
                    confidence=prediction.confidence,
                )
            )
            self.last_filler_at = prediction.timestamp_seconds

        if not is_silent_window:
            self.silent_since = None
            self.last_silence_event_at = None
            return events

        if self.silent_since is None:
            self.silent_since = (
                prediction.timestamp_seconds
                if window_start_seconds is None
                else window_start_seconds
            )

        silence_duration = prediction.timestamp_seconds - self.silent_since
        if silence_duration + SECONDS_EPSILON < self.silence_min_duration_seconds:
            return events

        if (
            self.last_silence_event_at is not None
            and prediction.timestamp_seconds - self.last_silence_event_at + SECONDS_EPSILON
            < self.silence_repeat_seconds
        ):
            return events

        events.append(
            RuntimeEvent(
                timestamp_seconds=prediction.timestamp_seconds,
                label="silence_long",
                confidence=1.0,
            )
        )
        self.last_silence_event_at = prediction.timestamp_seconds
        return events

    def _should_emit_filler(self, prediction: Prediction) -> bool:
        if prediction.label != "filler" or prediction.confidence < self.filler_threshold:
            return False
        if self.last_filler_at is None:
            return True
        return (
            prediction.timestamp_seconds - self.last_filler_at + SECONDS_EPSILON
            >= self.filler_cooldown_seconds
        )
