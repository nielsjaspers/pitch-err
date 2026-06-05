from __future__ import annotations

import socket
from collections import deque
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

from .config import SAMPLE_RATE


def pcm16_bytes_to_float32(data: bytes) -> np.ndarray:
    if len(data) % 2:
        data = data[:-1]
    return (np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0).astype(np.float32)


@dataclass
class PCMStreamBuffer:
    sample_rate: int = SAMPLE_RATE
    max_seconds: float = 5.0
    _chunks: deque[np.ndarray] = field(default_factory=deque)
    _sample_count: int = 0

    def append_pcm16(self, data: bytes) -> None:
        chunk = pcm16_bytes_to_float32(data)
        if len(chunk) == 0:
            return
        self._chunks.append(chunk)
        self._sample_count += len(chunk)
        max_samples = int(round(self.max_seconds * self.sample_rate))
        while self._sample_count > max_samples and self._chunks:
            removed = self._chunks.popleft()
            self._sample_count -= len(removed)

    def samples(self) -> np.ndarray:
        if not self._chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(list(self._chunks)).astype(np.float32, copy=False)

    def latest(self, sample_count: int) -> np.ndarray | None:
        samples = self.samples()
        if len(samples) < sample_count:
            return None
        return samples[-sample_count:]


def udp_pcm_packets(host: str, port: int, *, packet_size: int = 4096) -> Iterator[bytes]:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind((host, port))
        while True:
            data, _addr = sock.recvfrom(packet_size)
            yield data
