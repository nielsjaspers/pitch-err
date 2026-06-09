from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from filler_classify.features import (
    FeatureCache,
    compute_feature_normalization,
    features_for_file,
    load_feature_normalization,
    load_wav_mono,
    log_mel_spectrogram,
    normalization_sidecar_path,
    normalize_feature,
    save_feature_normalization,
)
from filler_classify.vad import detect_long_silence, is_silent


def _write_silent_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16_000)
        handle.writeframes(b"\x00\x00" * 16_000)


def test_log_mel_shape_for_one_second_audio() -> None:
    audio = np.zeros(16_000, dtype=np.float32)
    features = log_mel_spectrogram(audio)
    assert features.shape == (64, 98)


def test_features_for_pcm_wav(tmp_path: Path) -> None:
    path = tmp_path / "clip.wav"
    _write_silent_wav(path)
    assert features_for_file(path).shape == (64, 98)


def test_load_wav_mono_supports_24_bit_pcm(tmp_path: Path) -> None:
    path = tmp_path / "clip_24bit.wav"
    samples = [-8_388_608, 0, 8_388_607]
    frames = bytearray()
    for sample in samples:
        frames.extend(int(sample).to_bytes(3, byteorder="little", signed=True))

    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(3)
        handle.setframerate(16_000)
        handle.writeframes(bytes(frames))

    audio, sample_rate = load_wav_mono(path)

    assert sample_rate == 16_000
    assert np.allclose(audio, np.array([-1.0, 0.0, 8_388_607 / 8_388_608], dtype=np.float32))


def test_feature_cache_stores_precomputed_log_mel_features(tmp_path: Path) -> None:
    path = tmp_path / "clip.wav"
    cache = FeatureCache(tmp_path / "feature_cache")
    _write_silent_wav(path)

    first = cache.load_or_compute(path)
    cached_path = cache.path_for_file(path)
    second = cache.load_or_compute(path)

    assert cached_path.exists()
    assert list(cache.cache_dir.glob("*.npy")) == [cached_path]
    assert first.shape == (64, 98)
    assert np.array_equal(second, first)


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
