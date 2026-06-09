from __future__ import annotations

import pytest

from filler_classify.train import resolve_training_device


class Backend:
    def __init__(self, available: bool, built: bool = True):
        self.available = available
        self.built = built

    def is_available(self) -> bool:
        return self.available

    def is_built(self) -> bool:
        return self.built


class CudaBackend:
    def __init__(self, available: bool):
        self.available = available

    def is_available(self) -> bool:
        return self.available


class TorchStub:
    def __init__(self, *, mps_available: bool, cuda_available: bool):
        self.backends = type("Backends", (), {"mps": Backend(mps_available)})()
        self.cuda = CudaBackend(cuda_available)


def test_auto_device_prefers_mps_then_cuda_then_cpu() -> None:
    assert resolve_training_device(
        "auto",
        TorchStub(mps_available=True, cuda_available=True),
    ) == "mps"
    assert resolve_training_device(
        "auto",
        TorchStub(mps_available=False, cuda_available=True),
    ) == "cuda"
    assert resolve_training_device(
        "auto",
        TorchStub(mps_available=False, cuda_available=False),
    ) == "cpu"


def test_requested_mps_fails_when_unavailable() -> None:
    with pytest.raises(RuntimeError, match="Apple Metal"):
        resolve_training_device("mps", TorchStub(mps_available=False, cuda_available=False))


def test_cpu_device_is_always_allowed() -> None:
    assert resolve_training_device(
        "cpu",
        TorchStub(mps_available=False, cuda_available=False),
    ) == "cpu"
