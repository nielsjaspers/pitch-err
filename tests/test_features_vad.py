from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from filler_classify.features import (
    compute_feature_normalization,
    features_for_file,
    load_feature_normalization,
    log_mel_spectrogram,
    normalization_sidecar_path,
    normalize_feature,
    save_feature_normalization,
)
from filler_classify.vad import detect_long_silence, is_silent


def test_log_mel_shape_for_one_second_audio() -> None:
    audio = np.zeros(16_000, dtype=np.float32)
    features = log_mel_spectrogram(audio)
    assert features.shape == (64, 98)


def test_features_for_pcm_wav(tmp_path: Path) -> None:
    path = tmp_path / "clip.wav"
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16_000)
        handle.writeframes(b"\x00\x00" * 16_000)
    assert features_for_file(path).shape == (64, 98)


def test_feature_normalization_sidecar_roundtrip_and_application(tmp_path: Path) -> None:
    features = [
        np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        np.array([[5.0, 6.0]], dtype=np.float32),
    ]
    stats = compute_feature_normalization(features)
    model_path = tmp_path / "model.pt"

    save_feature_normalization(model_path, stats)
    loaded = load_feature_normalization(model_path)
    normalized = normalize_feature(np.array([[1.0, 6.0]], dtype=np.float32), loaded)

    assert normalization_sidecar_path(model_path).exists()
    assert loaded == stats
    assert normalized.dtype == np.float32
    assert np.allclose(normalized, np.array([[-1.4638501, 1.4638501]], dtype=np.float32))


def test_vad_detects_long_silence() -> None:
    silence = np.zeros(32_000, dtype=np.float32)
    speech_like = np.ones(16_000, dtype=np.float32) * 0.1
    audio = np.concatenate([speech_like, silence, speech_like])
    events = detect_long_silence(audio, min_duration_seconds=1.5)
    assert len(events) == 1
    assert 0.9 <= events[0].start_seconds <= 1.1
    assert 2.9 <= events[0].end_seconds <= 3.1
    assert is_silent(silence)
