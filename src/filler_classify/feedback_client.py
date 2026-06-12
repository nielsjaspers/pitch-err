from __future__ import annotations

import json
import socket
import urllib.parse
import urllib.request
from dataclasses import dataclass, field


FEEDBACK_PATTERNS = {
    "filler": "double_strong",
    "silence_long": "long_soft",
    "speech": "none",
    "noise": "none",
}


@dataclass
class FeedbackClient:
    url: str | None = None
    timeout_seconds: float = 0.5
    mock_events: list[dict[str, object]] = field(default_factory=list)

    def send(self, label: str, *, confidence: float | None = None, timestamp_seconds: float | None = None) -> None:
        pattern = FEEDBACK_PATTERNS.get(label, "none")
        payload = {"label": label, "pattern": pattern, "confidence": confidence, "timestamp_seconds": timestamp_seconds}
        if self.url is None or pattern == "none":
            self.mock_events.append(payload)
            return

        data = json.dumps(payload).encode("utf-8")
        parsed = urllib.parse.urlparse(self.url)
        if parsed.scheme == "udp":
            port = parsed.port
            if parsed.hostname is None or port is None:
                raise ValueError("UDP feedback URL must include host and port")
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.settimeout(self.timeout_seconds)
                sock.sendto(data, (parsed.hostname, port))
            return

        request = urllib.request.Request(
            self.url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            response.read()


def feedback_url_with_query(base_url: str, label: str) -> str:
    separator = "&" if "?" in base_url else "?"
    return f"{base_url}{separator}{urllib.parse.urlencode({'event': label})}"
