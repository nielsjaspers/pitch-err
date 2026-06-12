from __future__ import annotations

import json
import socket

import numpy as np

from filler_classify.audio_receiver import PCMStreamBuffer, pcm16_bytes_to_float32
from filler_classify.events import (
    LiveEventState,
    Prediction,
    prediction_from_probabilities,
    predictions_to_events,
)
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
    events = predictions_to_events(predictions, filler_threshold=0.6, cooldown_seconds=1.0)
    assert [event.timestamp_seconds for event in events] == [0.0, 1.2]


def test_low_confidence_filler_prediction_falls_back_to_non_filler() -> None:
    labels = ["filler", "speech", "noise"]

    below_default = prediction_from_probabilities(
        timestamp_seconds=0.0,
        labels=labels,
        probabilities=[0.59, 0.4, 0.01],
    )
    at_default = prediction_from_probabilities(
        timestamp_seconds=0.0,
        labels=labels,
        probabilities=[0.6, 0.39, 0.01],
    )

    assert below_default.label == "speech"
    assert below_default.confidence == 0.4
    assert at_default.label == "filler"
    assert at_default.confidence == 0.6


def test_live_event_state_keeps_filler_cooldown_between_windows() -> None:
    state = LiveEventState(filler_threshold=0.6, filler_cooldown_seconds=1.0)

    first = state.events_for_window(Prediction(0.0, "filler", 0.9), is_silent_window=False)
    suppressed = state.events_for_window(Prediction(0.5, "filler", 0.9), is_silent_window=False)
    cooled_down = state.events_for_window(Prediction(1.0, "filler", 0.9), is_silent_window=False)
    below_threshold = state.events_for_window(
        Prediction(2.0, "filler", 0.5),
        is_silent_window=False,
    )

    assert [event.timestamp_seconds for event in first] == [0.0]
    assert suppressed == []
    assert [event.timestamp_seconds for event in cooled_down] == [1.0]
    assert below_threshold == []


def test_live_event_state_repeats_long_silence_at_controlled_interval() -> None:
    state = LiveEventState(silence_min_duration_seconds=1.0, silence_repeat_seconds=2.0)

    first = state.events_for_window(
        Prediction(1.0, "speech", 0.9),
        is_silent_window=True,
        window_start_seconds=0.0,
    )
    suppressed = state.events_for_window(
        Prediction(1.5, "speech", 0.9),
        is_silent_window=True,
        window_start_seconds=0.5,
    )
    repeated = state.events_for_window(
        Prediction(3.0, "speech", 0.9),
        is_silent_window=True,
        window_start_seconds=2.0,
    )
    reset = state.events_for_window(Prediction(3.5, "speech", 0.9), is_silent_window=False)
    after_reset = state.events_for_window(
        Prediction(4.6, "speech", 0.9),
        is_silent_window=True,
        window_start_seconds=3.6,
    )

    assert [event.label for event in first] == ["silence_long"]
    assert suppressed == []
    assert [event.timestamp_seconds for event in repeated] == [3.0]
    assert reset == []
    assert [event.timestamp_seconds for event in after_reset] == [4.6]


def test_feedback_client_mock_records_buzzable_events() -> None:
    client = FeedbackClient()
    client.send("filler", confidence=0.8, timestamp_seconds=1.0)
    client.send("silence_long", timestamp_seconds=1.5)
    client.send("speech", confidence=0.9, timestamp_seconds=2.0)
    assert client.mock_events[0]["pattern"] == "double_strong"
    assert client.mock_events[1]["pattern"] == "long_soft"
    assert client.mock_events[2]["pattern"] == "none"


def test_feedback_client_sends_buzzable_events_over_udp() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as server:
        server.bind(("127.0.0.1", 0))
        server.settimeout(1.0)
        host, port = server.getsockname()

        client = FeedbackClient(f"udp://{host}:{port}")
        client.send("filler", confidence=0.8, timestamp_seconds=1.0)
        data, _addr = server.recvfrom(512)

    payload = json.loads(data.decode("utf-8"))
    assert payload["label"] == "filler"
    assert payload["pattern"] == "double_strong"
