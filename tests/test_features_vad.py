from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from filler_classify.features import features_for_file, log_mel_spectrogram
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


def test_vad_detects_long_silence() -> None:
    silence = np.zeros(32_000, dtype=np.float32)
    speech_like = np.ones(16_000, dtype=np.float32) * 0.1
    audio = np.concatenate([speech_like, silence, speech_like])
    events = detect_long_silence(audio, min_duration_seconds=1.5)
    assert len(events) == 1
    assert 0.9 <= events[0].start_seconds <= 1.1
    assert 2.9 <= events[0].end_seconds <= 3.1
    assert is_silent(silence)
