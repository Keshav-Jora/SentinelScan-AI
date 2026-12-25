"""Distinguish serial-port state from validated sensor telemetry freshness."""
import time

from config import TELEMETRY_STALE_SECONDS


class TelemetryStatus:
    DISCONNECTED = "DISCONNECTED"
    CONNECTING = "CONNECTING"
    AWAITING = "AWAITING TELEMETRY"
    RECEIVING = "RECEIVING TELEMETRY"
    STALE = "STALE TELEMETRY"
    ERROR = "SERIAL ERROR"

    def __init__(self, stale_after=TELEMETRY_STALE_SECONDS):
        self.stale_after = max(0.25, float(stale_after))
        self.port_open = False
        self.opening = False
        self.error = None
        self.last_message_at = None
        self.last_message_wall = None
        self.last_message_kind = None

    def begin_connect(self):
        self.port_open = False
        self.opening = True
        self.error = None
        self.last_message_at = None
        self.last_message_wall = None
        self.last_message_kind = None

    def connected(self):
        self.port_open = True
        self.opening = False
        self.error = None

    def mark_valid(self, kind, now=None, wall_time=None):
        self.last_message_at = time.monotonic() if now is None else float(now)
        self.last_message_wall = time.time() if wall_time is None else float(wall_time)
        self.last_message_kind = str(kind)
        self.error = None

    def set_error(self, message):
        self.port_open = False
        self.opening = False
        self.error = str(message or "Serial connection failed")

    def disconnect(self):
        self.port_open = False
        self.opening = False
        self.error = None
        self.last_message_at = None
        self.last_message_wall = None
        self.last_message_kind = None

    def state(self, now=None):
        if self.error:
            return self.ERROR
        if self.opening:
            return self.CONNECTING
        if not self.port_open:
            return self.DISCONNECTED
        if self.last_message_at is None:
            return self.AWAITING
        current = time.monotonic() if now is None else float(now)
        if current - self.last_message_at > self.stale_after:
            return self.STALE
        return self.RECEIVING

    def age(self, now=None):
        if self.last_message_at is None:
            return None
        current = time.monotonic() if now is None else float(now)
        return max(0.0, current - self.last_message_at)
