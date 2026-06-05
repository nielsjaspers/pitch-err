from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass, field


FEEDBACK_PATTERNS = {
    "filler": "short",
    "silence_long": "double",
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
