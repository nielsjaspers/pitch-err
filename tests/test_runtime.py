from __future__ import annotations

import numpy as np

from filler_classify.audio_receiver import PCMStreamBuffer, pcm16_bytes_to_float32
from filler_classify.events import Prediction, predictions_to_events
from filler_classify.feedback_client import FeedbackClient


def test_pcm16_conversion_and_buffer_latest() -> None:
    samples = np.array([0, 32767, -32768], dtype="<i2")
    audio = pcm16_bytes_to_float32(samples.tobytes())
    assert audio.dtype == np.float32
    assert audio[0] == 0.0
    assert audio[1] > 0.99
    assert audio[2] == -1.0

    buffer = PCMStreamBuffer(max_seconds=1.0)
    buffer.append_pcm16(samples.tobytes())
    assert buffer.latest(3) is not None
    assert buffer.latest(4) is None


def test_prediction_events_use_threshold_and_cooldown() -> None:
    predictions = [
        Prediction(0.0, "filler", 0.7),
        Prediction(0.5, "filler", 0.9),
        Prediction(1.2, "filler", 0.8),
        Prediction(2.0, "speech", 0.9),
    ]
    events = predictions_to_events(predictions, cooldown_seconds=1.0)
    assert [event.timestamp_seconds for event in events] == [0.0, 1.2]


def test_feedback_client_mock_records_buzzable_events() -> None:
    client = FeedbackClient()
    client.send("filler", confidence=0.8, timestamp_seconds=1.0)
    client.send("speech", confidence=0.9, timestamp_seconds=2.0)
    assert client.mock_events[0]["pattern"] == "short"
    assert client.mock_events[1]["pattern"] == "none"
