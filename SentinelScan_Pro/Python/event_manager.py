"""CSV event logging."""
import csv
import json
import logging
import threading
from collections import deque
from uuid import uuid4
from datetime import datetime
from pathlib import Path

from config import EVENTS_FILE


class EventManager:
    def __init__(self):
        self.path = Path(EVENTS_FILE)
        self.metadata_path = self.path.with_name("events_metadata.jsonl")
        self._write_lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists() or self.path.stat().st_size == 0:
            with self.path.open("w", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerow(["timestamp", "event", "details"])
        try:
            with self.path.open("r", newline="", encoding="utf-8") as handle:
                self._row_count = max(0, sum(1 for _row in csv.reader(handle)) - 1)
        except OSError:
            self._row_count = 0

    @staticmethod
    def _source_for_event(event):
        upper = str(event).upper()
        if "DEMO" in upper:
            return "demo"
        if "CAMERA" in upper or "VISUAL" in upper or "AI DETECTION" in upper:
            return "camera"
        if any(term in upper for term in ("ULTRASONIC", "PROXIMITY", "OBJECT DETECTED",
                                          "AREA CLEAR", "BASELINE")):
            return "ultrasonic"
        if any(term in upper for term in ("BOTH SOURCES", "CORRELATED", "COINCIDENCE",
                                          "OBSERVATIONS", "SENSOR DISAGREEMENT")):
            return "fusion"
        if any(term in upper for term in ("ARDUINO", "SERIAL", "CONNECTION")):
            return "serial"
        return "system"

    def add(self, event: str, details: str = "", source: str | None = None,
            correlation_id: str | None = None) -> tuple[str, str, str]:
        now = datetime.now().astimezone()
        timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
        row = (timestamp, event, details)
        with self._write_lock:
            with self.path.open("a", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerow(row)
            self._row_count += 1
            csv_row = self._row_count
        metadata = {
            "event_id": uuid4().hex,
            "correlation_id": str(correlation_id) if correlation_id else None,
            "timestamp": now.isoformat(timespec="seconds"),
            "event": str(event),
            "source": source or self._source_for_event(event),
            "csv_row": csv_row,
        }
        try:
            with self.metadata_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(metadata, ensure_ascii=False) + "\n")
        except OSError:
            # CSV history is authoritative; metadata failure must not roll back
            # or hide a successfully recorded event.
            logging.exception("Could not append event metadata sidecar")
        return row

    def read_recent(self, limit: int = 200, latest_first: bool = False) -> list[tuple[str, str, str]]:
        if not self.path.exists():
            return []
        limit = max(0, int(limit))
        if limit == 0:
            return []
        with self.path.open("r", newline="", encoding="utf-8") as handle:
            rows = deque(csv.DictReader(handle), maxlen=limit)
        result = [
            (r.get("timestamp", ""), r.get("event", ""), r.get("details", ""))
            for r in rows
        ]
        return list(reversed(result)) if latest_first else result


class EventImageWriter:
    """Write event evidence away from Tk's event loop using a bounded queue."""

    def __init__(self, max_pending=4):
        import queue

        self._queue = queue.Queue(maxsize=max(1, int(max_pending)))
        self._errors = queue.Queue()
        self._stop = object()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="SentinelScanEventImages")
        self._thread.start()

    def submit(self, path, frame):
        import queue

        if frame is None:
            return False
        try:
            self._queue.put_nowait((str(path), frame.copy()))
            return True
        except queue.Full:
            self._errors.put(f"Evidence queue full; image was not saved: {path}")
            return False

    def _run(self):
        import cv2

        while True:
            item = self._queue.get()
            try:
                if item is self._stop:
                    return
                path, frame = item
                if not cv2.imwrite(path, frame):
                    self._errors.put(f"OpenCV could not save evidence: {path}")
            except Exception as exc:
                self._errors.put(f"Could not save evidence {item[0]}: {exc}")
                logging.exception("Event evidence writer failed")
            finally:
                self._queue.task_done()

    def drain_errors(self):
        errors = []
        while True:
            try:
                errors.append(self._errors.get_nowait())
            except Exception:
                return errors

    def stop(self, timeout=2.0):
        import queue

        try:
            self._queue.put(self._stop, timeout=max(0.0, timeout))
        except queue.Full:
            self._errors.put("Evidence writer shutdown timed out with pending images")
            return False
        self._thread.join(timeout=max(0.0, timeout))
        return not self._thread.is_alive()
