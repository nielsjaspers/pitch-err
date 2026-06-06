from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import DEFAULT_HOP_SECONDS, SAMPLE_RATE, WINDOW_SECONDS
from .events import (
    DEFAULT_FILLER_THRESHOLD,
    Prediction,
    prediction_from_probabilities,
    predictions_to_events,
)
from .features import (
    load_feature_normalization,
    load_wav_mono,
    log_mel_spectrogram,
    normalize_feature,
    pad_or_trim,
)
from .model import import_torch, load_labels
from .vad import detect_long_silence


def classify_windows(
    model_path: Path,
    wav_path: Path,
    *,
    hop_seconds: float = DEFAULT_HOP_SECONDS,
    filler_threshold: float = DEFAULT_FILLER_THRESHOLD,
) -> list[Prediction]:
    torch = import_torch()
    labels = load_labels(model_path)
    normalization = load_feature_normalization(model_path)
    model = torch.jit.load(str(model_path))
    model.eval()
    audio, sample_rate = load_wav_mono(wav_path)
    window_size = int(round(WINDOW_SECONDS * sample_rate))
    hop_size = int(round(hop_seconds * sample_rate))
    predictions: list[Prediction] = []

    with torch.no_grad():
        for start in range(0, max(len(audio) - window_size + 1, 1), hop_size):
            chunk = pad_or_trim(audio[start : start + window_size], sample_rate=sample_rate)
            feature = normalize_feature(
                log_mel_spectrogram(chunk, sample_rate=sample_rate),
                normalization,
            )
            x = torch.tensor(feature[None, None, :, :], dtype=torch.float32)
            probabilities = torch.softmax(model(x), dim=1).cpu().numpy()[0]
            predictions.append(
                prediction_from_probabilities(
                    timestamp_seconds=start / sample_rate,
                    labels=labels,
                    probabilities=probabilities,
                    filler_threshold=filler_threshold,
                )
            )
    return predictions


def infer_file(
    model_path: Path,
    wav_path: Path,
    *,
    hop_seconds: float = DEFAULT_HOP_SECONDS,
    filler_threshold: float = DEFAULT_FILLER_THRESHOLD,
) -> dict[str, object]:
    predictions = classify_windows(
        model_path,
        wav_path,
        hop_seconds=hop_seconds,
        filler_threshold=filler_threshold,
    )
    audio, sample_rate = load_wav_mono(wav_path)
    filler_events = predictions_to_events(predictions, filler_threshold=filler_threshold)
    silence_events = detect_long_silence(audio, sample_rate=sample_rate)
    return {
        "wav": str(wav_path),
        "filler_threshold": filler_threshold,
        "predictions": [prediction.__dict__ for prediction in predictions],
        "events": [event.__dict__ for event in filler_events]
        + [event.__dict__ for event in silence_events],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run file inference on a WAV file.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--hop-seconds", type=float, default=DEFAULT_HOP_SECONDS)
    parser.add_argument("--filler-threshold", type=float, default=DEFAULT_FILLER_THRESHOLD)
    args = parser.parse_args(argv)
    print(
        json.dumps(
            infer_file(
                args.model,
                args.wav,
                hop_seconds=args.hop_seconds,
                filler_threshold=args.filler_threshold,
            ),
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
