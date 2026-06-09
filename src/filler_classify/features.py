from __future__ import annotations

import hashlib
import json
import wave
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .config import SAMPLE_RATE, WINDOW_SECONDS


MIN_NORMALIZATION_STD = 1e-6
FEATURE_CACHE_VERSION = 1


@dataclass(frozen=True)
class FeatureNormalization:
    mean: float
    std: float
    count: int


class FeatureCache:
    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)

    def load_or_compute(self, path: Path) -> np.ndarray:
        cache_path = self.path_for_file(path)
        if cache_path.exists():
            return np.load(cache_path).astype(np.float32, copy=False)

        feature = features_for_file(path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, feature)
        return feature

    def path_for_file(self, path: Path) -> Path:
        path = Path(path)
        stat = path.stat()
        key = "|".join(
            [
                f"v{FEATURE_CACHE_VERSION}",
                str(path.resolve()),
                str(stat.st_size),
                str(stat.st_mtime_ns),
                str(SAMPLE_RATE),
                str(WINDOW_SECONDS),
            ]
        )
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
        return self.cache_dir / f"{digest}.npy"


def normalization_sidecar_path(model_path: Path) -> Path:
    return Path(str(model_path) + ".normalization.json")


def compute_feature_normalization(features: Iterable[np.ndarray]) -> FeatureNormalization:
    total = 0.0
    total_squared = 0.0
    count = 0

    for feature in features:
        values = feature.astype(np.float64, copy=False)
        total += float(values.sum())
        total_squared += float(np.square(values).sum())
        count += int(values.size)

    if count == 0:
        raise ValueError("Cannot compute normalization stats without features.")

    mean = total / count
    variance = max(total_squared / count - mean * mean, 0.0)
    std = max(float(np.sqrt(variance)), MIN_NORMALIZATION_STD)
    return FeatureNormalization(mean=mean, std=std, count=count)


def normalize_feature(
    feature: np.ndarray,
    normalization: FeatureNormalization | None,
) -> np.ndarray:
    if normalization is None:
        return feature.astype(np.float32, copy=False)
    return ((feature - normalization.mean) / normalization.std).astype(np.float32)


def save_feature_normalization(model_path: Path, normalization: FeatureNormalization) -> None:
    sidecar = normalization_sidecar_path(model_path)
    sidecar.write_text(json.dumps(asdict(normalization), indent=2), encoding="utf-8")


def load_feature_normalization(model_path: Path) -> FeatureNormalization | None:
    sidecar = normalization_sidecar_path(model_path)
    if not sidecar.exists():
        return None
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    return FeatureNormalization(
        mean=float(payload["mean"]),
        std=max(float(payload["std"]), MIN_NORMALIZATION_STD),
        count=int(payload["count"]),
    )


def load_wav_mono(path: Path, *, target_rate: int = SAMPLE_RATE) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        source_rate = handle.getframerate()
        sample_width = handle.getsampwidth()
        frames = handle.readframes(handle.getnframes())

    if sample_width == 2:
        audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 3:
        raw = np.frombuffer(frames, dtype=np.uint8)
        if len(raw) % 3:
            raw = raw[: -(len(raw) % 3)]
        samples = raw.reshape(-1, 3).astype(np.int32)
        values = samples[:, 0] | (samples[:, 1] << 8) | (samples[:, 2] << 16)
        values = np.where(values >= 0x800000, values - 0x1000000, values)
        audio = values.astype(np.float32) / 8388608.0
    elif sample_width == 4:
        audio = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes")

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    if source_rate != target_rate:
        audio = resample_linear(audio, source_rate, target_rate)
    return audio.astype(np.float32, copy=False), target_rate


def resample_linear(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate or len(audio) == 0:
        return audio.astype(np.float32, copy=False)
    duration = len(audio) / source_rate
    source_times = np.linspace(0.0, duration, num=len(audio), endpoint=False)
    target_length = int(round(duration * target_rate))
    target_times = np.linspace(0.0, duration, num=target_length, endpoint=False)
    return np.interp(target_times, source_times, audio).astype(np.float32)


def pad_or_trim(
    audio: np.ndarray,
    *,
    seconds: float = WINDOW_SECONDS,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    target = int(round(seconds * sample_rate))
    if len(audio) == target:
        return audio.astype(np.float32, copy=False)
    if len(audio) > target:
        return audio[:target].astype(np.float32, copy=False)
    out = np.zeros(target, dtype=np.float32)
    out[: len(audio)] = audio
    return out


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(
    *,
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = 400,
    n_mels: int = 64,
    f_min: float = 20.0,
    f_max: float | None = None,
) -> np.ndarray:
    f_max = f_max or sample_rate / 2
    mel_points = np.linspace(
        _hz_to_mel(np.array([f_min]))[0],
        _hz_to_mel(np.array([f_max]))[0],
        n_mels + 2,
    )
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    filters = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for mel_index in range(1, n_mels + 1):
        left, center, right = bins[mel_index - 1], bins[mel_index], bins[mel_index + 1]
        if center == left:
            center += 1
        if right == center:
            right += 1
        for bin_index in range(left, center):
            filters[mel_index - 1, bin_index] = (bin_index - left) / (center - left)
        for bin_index in range(center, right):
            if bin_index < filters.shape[1]:
                filters[mel_index - 1, bin_index] = (right - bin_index) / (right - center)
    return filters


def log_mel_spectrogram(
    audio: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = 400,
    hop_length: int = 160,
    n_mels: int = 64,
) -> np.ndarray:
    audio = pad_or_trim(audio, sample_rate=sample_rate)
    if len(audio) < n_fft:
        audio = pad_or_trim(audio, seconds=n_fft / sample_rate, sample_rate=sample_rate)

    frame_count = 1 + (len(audio) - n_fft) // hop_length
    shape = (frame_count, n_fft)
    strides = (audio.strides[0] * hop_length, audio.strides[0])
    frames = np.lib.stride_tricks.as_strided(audio, shape=shape, strides=strides).copy()
    frames *= np.hanning(n_fft).astype(np.float32)
    spectrum = np.fft.rfft(frames, n=n_fft)
    power = (np.abs(spectrum) ** 2).astype(np.float32)
    mel = power @ mel_filterbank(sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels).T
    return np.log1p(mel).T.astype(np.float32)


def features_for_file(path: Path) -> np.ndarray:
    audio, sample_rate = load_wav_mono(path)
    return log_mel_spectrogram(audio, sample_rate=sample_rate)
