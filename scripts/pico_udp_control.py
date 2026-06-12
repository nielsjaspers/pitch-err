from __future__ import annotations

import argparse
import socket


def send_control(host: str, port: int, command: str, *, timeout_seconds: float) -> int:
    data = command.encode("utf-8")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.settimeout(timeout_seconds)
        sock.sendto(data, (host, port))
        if command != "status":
            return 0
        try:
            response, _addr = sock.recvfrom(512)
        except (TimeoutError, socket.timeout):
            print("No UDP status response received")
            return 1
    print(response.decode("utf-8").strip())
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Send a UDP control command to the recording Pico.")
    parser.add_argument("command", choices=("blink", "filler", "silence_long", "status"))
    parser.add_argument("--host", default="192.168.4.1")
    parser.add_argument("--port", type=int, default=5006)
    parser.add_argument("--timeout-seconds", type=float, default=1.0)
    args = parser.parse_args(argv)
    return send_control(
        args.host,
        args.port,
        args.command,
        timeout_seconds=args.timeout_seconds,
    )


if __name__ == "__main__":
    raise SystemExit(main())
