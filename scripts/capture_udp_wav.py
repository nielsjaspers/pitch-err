from __future__ import annotations

import argparse
from dataclasses import dataclass
import socket
import time
import wave
from pathlib import Path


@dataclass
class CaptureStats:
    packets: int
    bytes_received: int
    first_sender: tuple[str, int] | None


def capture_udp_wav(
    output: Path,
    *,
    host: str,
    port: int,
    seconds: float,
    sample_rate: int,
) -> CaptureStats:
    deadline = time.monotonic() + seconds
    output.parent.mkdir(parents=True, exist_ok=True)
    packets = 0
    bytes_received = 0
    first_sender: tuple[str, int] | None = None

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind((host, port))
        sock.settimeout(0.5)
        with wave.open(str(output), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)

            while time.monotonic() < deadline:
                try:
                    data, sender = sock.recvfrom(4096)
                except (TimeoutError, socket.timeout):
                    continue
                if first_sender is None:
                    first_sender = sender
                packets += 1
                bytes_received += len(data)
                wav_file.writeframes(data)

    return CaptureStats(packets=packets, bytes_received=bytes_received, first_sender=first_sender)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Capture UDP PCM16 audio to a WAV file.")
    parser.add_argument("--output", type=Path, default=Path("tmp/pico-capture.wav"))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--sample-rate", type=int, default=16_000)
    args = parser.parse_args(argv)

    stats = capture_udp_wav(
        args.output,
        host=args.host,
        port=args.port,
        seconds=args.seconds,
        sample_rate=args.sample_rate,
    )
    if stats.packets == 0:
        print(
            "No UDP audio packets received. Join the Pico Wi-Fi network or check the Pico target "
            f"IP/port, then retry. Output contains only an empty WAV header: {args.output}"
        )
        return 1

    print(
        f"{args.output} packets={stats.packets} bytes={stats.bytes_received} "
        f"first_sender={stats.first_sender[0]}:{stats.first_sender[1]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
