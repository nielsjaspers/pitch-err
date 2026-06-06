from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .audio_receiver import PCMStreamBuffer, udp_pcm_packets
from .config import DEFAULT_HOP_SECONDS, SAMPLE_RATE, WINDOW_SECONDS
from .events import (
    DEFAULT_FILLER_THRESHOLD,
    DEFAULT_FILLER_COOLDOWN_SECONDS,
    DEFAULT_SILENCE_MIN_SECONDS,
    DEFAULT_SILENCE_REPEAT_SECONDS,
    LiveEventState,
    prediction_from_probabilities,
)
from .features import (
    load_feature_normalization,
    log_mel_spectrogram,
    normalize_feature,
    pad_or_trim,
)
from .feedback_client import FeedbackClient
from .model import import_torch, load_labels
from .vad import is_silent


def run_live(
    model_path: Path,
    *,
    listen_host: str,
    listen_port: int,
    feedback_url: str | None,
    hop_seconds: float = DEFAULT_HOP_SECONDS,
    filler_threshold: float = DEFAULT_FILLER_THRESHOLD,
    filler_cooldown_seconds: float = DEFAULT_FILLER_COOLDOWN_SECONDS,
    silence_min_duration_seconds: float = DEFAULT_SILENCE_MIN_SECONDS,
    silence_repeat_seconds: float = DEFAULT_SILENCE_REPEAT_SECONDS,
) -> None:
    torch = import_torch()
    labels = load_labels(model_path)
    normalization = load_feature_normalization(model_path)
    model = torch.jit.load(str(model_path))
    model.eval()
    feedback = FeedbackClient(feedback_url)
    buffer = PCMStreamBuffer(sample_rate=SAMPLE_RATE)
    window_samples = int(round(WINDOW_SECONDS * SAMPLE_RATE))
    hop_samples = int(round(hop_seconds * SAMPLE_RATE))
    samples_since_prediction = 0
    stream_start = time.monotonic()
    event_state = LiveEventState(
        filler_threshold=filler_threshold,
        filler_cooldown_seconds=filler_cooldown_seconds,
        silence_min_duration_seconds=silence_min_duration_seconds,
        silence_repeat_seconds=silence_repeat_seconds,
    )

    for packet in udp_pcm_packets(listen_host, listen_port):
        buffer.append_pcm16(packet)
        samples_since_prediction += len(packet) // 2
        if samples_since_prediction < hop_samples:
            continue
        samples_since_prediction = 0

        chunk = buffer.latest(window_samples)
        if chunk is None:
            continue

        timestamp = time.monotonic() - stream_start
        feature = normalize_feature(
            log_mel_spectrogram(pad_or_trim(chunk), sample_rate=SAMPLE_RATE),
            normalization,
        )
        with torch.no_grad():
            x = torch.tensor(feature[None, None, :, :], dtype=torch.float32)
            probabilities = torch.softmax(model(x), dim=1).cpu().numpy()[0]
        prediction = prediction_from_probabilities(
            timestamp_seconds=timestamp,
            labels=labels,
            probabilities=probabilities,
            filler_threshold=filler_threshold,
        )
        events = event_state.events_for_window(
            prediction,
            is_silent_window=is_silent(chunk),
            window_start_seconds=max(0.0, timestamp - WINDOW_SECONDS),
        )
        print(
            json.dumps(
                {"prediction": prediction.__dict__, "events": [event.__dict__ for event in events]}
            ),
            flush=True,
        )
        for event in events:
            feedback.send(
                event.label,
                confidence=getattr(event, "confidence", None),
                timestamp_seconds=getattr(event, "timestamp_seconds", None),
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run live UDP PCM inference.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--listen-host", default="0.0.0.0")
    parser.add_argument("--listen-port", type=int, default=5005)
    parser.add_argument("--feedback-url")
    parser.add_argument("--hop-seconds", type=float, default=DEFAULT_HOP_SECONDS)
    parser.add_argument("--filler-threshold", type=float, default=DEFAULT_FILLER_THRESHOLD)
    parser.add_argument(
        "--filler-cooldown-seconds",
        type=float,
        default=DEFAULT_FILLER_COOLDOWN_SECONDS,
    )
    parser.add_argument(
        "--silence-min-duration-seconds",
        type=float,
        default=DEFAULT_SILENCE_MIN_SECONDS,
    )
    parser.add_argument(
        "--silence-repeat-seconds",
        type=float,
        default=DEFAULT_SILENCE_REPEAT_SECONDS,
    )
    args = parser.parse_args(argv)
    run_live(
        args.model,
        listen_host=args.listen_host,
        listen_port=args.listen_port,
        feedback_url=args.feedback_url,
        hop_seconds=args.hop_seconds,
        filler_threshold=args.filler_threshold,
        filler_cooldown_seconds=args.filler_cooldown_seconds,
        silence_min_duration_seconds=args.silence_min_duration_seconds,
        silence_repeat_seconds=args.silence_repeat_seconds,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
