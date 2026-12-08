"""Optional backend event reporting.

Disabled by default (``backend_enabled=False``) so the detector runs fully
standalone for the school demo. When enabled, emergency events are POSTed to the
backend as JSON; if the network is down, events are queued and resent later so
nothing is lost.
"""

from __future__ import annotations

import collections
import logging
import uuid

from .config import CONFIG

log = logging.getLogger("siren.api")

try:
    import requests
except ImportError:  # requests is optional
    requests = None  # type: ignore


def build_event(result, cfg: Config = CONFIG, timestamp: str = "") -> dict:
    """Assemble the emergency event payload described in the project spec."""
    return {
        "event": "emergency_vehicle_detected",
        "event_id": str(uuid.uuid4()),
        "type": result.subtype if result.subtype != "unknown" else result.class_name,
        "class_name": result.class_name,
        "confidence": result.confidence,
        "timestamp": timestamp,
        "peak_freq_hz": result.peak_freq,
        "modulation_hz": result.modulation_hz,
        "device_id": cfg.device_id,
        "source": "microphone",
        "location": {"lat": None, "lng": None},   # placeholder until GPS wired in
        "direction": None,                          # future enhancement
    }


class EventClient:
    def __init__(self, cfg: Config = CONFIG):
        self.cfg = cfg
        self._queue: collections.deque[dict] = collections.deque(maxlen=500)

    def _post(self, event: dict) -> bool:
        if requests is None:
            log.warning("requests not installed — cannot reach backend")
            return False
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        try:
            r = requests.post(self.cfg.api_url, json=event, headers=headers, timeout=5)
            r.raise_for_status()
            return True
        except Exception as e:  # noqa: BLE001 - network errors are expected
            log.debug("backend POST failed: %s", e)
            return False

    def _flush_queue(self) -> None:
        while self._queue:
            if self._post(self._queue[0]):
                self._queue.popleft()
            else:
                break  # still offline; try again next time

    def send(self, event: dict) -> None:
        """Send an event, or queue it for later if the backend is unreachable."""
        if not self.cfg.backend_enabled:
            return
        self._flush_queue()
        if not self._post(event):
            self._queue.append(event)
            log.info("Backend offline — event queued (%d pending)", len(self._queue))
