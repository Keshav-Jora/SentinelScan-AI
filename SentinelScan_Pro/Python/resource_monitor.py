"""Non-blocking cross-platform process and system resource sampling via psutil."""
import logging
import time

import psutil


class ResourceMonitor:
    """Sample CPU and memory at a bounded rate without blocking the Tk thread."""

    def __init__(self, interval_seconds=1.0, process=None):
        self.interval_seconds = max(0.25, float(interval_seconds))
        self._last_sample_at = 0.0
        self._process = process or psutil.Process()
        self._metrics = {
            "cpu_process_one_core_percent": None,
            "cpu_system_percent": None,
            "process_rss_mb": None,
            "available_memory_gib": None,
        }

    def sample(self, force=False):
        now = time.monotonic()
        if not force and now - self._last_sample_at < self.interval_seconds:
            return dict(self._metrics)
        self._last_sample_at = now
        try:
            # psutil's interval=None calls are non-blocking. The first CPU
            # sample is a baseline and may be zero; later values are measured.
            self._metrics.update({
                "cpu_process_one_core_percent": float(self._process.cpu_percent(interval=None)),
                "cpu_system_percent": float(psutil.cpu_percent(interval=None)),
                "process_rss_mb": self._process.memory_info().rss / (1024 ** 2),
                "available_memory_gib": psutil.virtual_memory().available / (1024 ** 3),
            })
        except (psutil.Error, OSError, AttributeError, TypeError, ValueError) as exc:
            logging.getLogger(__name__).warning("Resource sample unavailable: %s", exc)
        return dict(self._metrics)
