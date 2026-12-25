"""Background camera capture with backend fallback, bounded buffering and health metrics."""
from collections import deque
from dataclasses import dataclass
import logging
import queue
import threading
import time

from config import CAMERA_CAPTURE_FPS


@dataclass(frozen=True)
class CameraFrame:
    frame: object
    captured_at: float
    sequence: int
    generation: int
    captured_wall_time: float | None = None


class CameraManager:
    STOPPED = "STOPPED"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    STOPPING = "STOPPING"
    RECOVERING = "RECOVERING"
    ERROR = "ERROR"

    BACKOFF_SECONDS = (0.2, 0.5, 1.0)

    def __init__(self, camera_index=0, width=640, height=480, max_retries=3,
                 capture_fps=CAMERA_CAPTURE_FPS):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.max_retries = max(0, int(max_retries))
        self.capture_fps = max(1.0, float(capture_fps))
        self.frames = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread = None
        self._generation = 0
        self._sequence = 0
        self._latest_packet = None
        self._restart_pending = False
        self._lock = threading.RLock()
        self.error = None
        self.state = self.STOPPED
        self.metrics = {
            "backend": "unavailable", "requested_resolution": f"{width}x{height}",
            "actual_resolution": "unknown", "negotiated_resolution": "unknown",
            "reported_fps": 0.0,
            "observed_fps": 0.0, "read_latency_ms": 0.0, "dropped_frames": 0,
            "frames_published": 0,
            "consecutive_read_failures": 0, "retry_count": 0,
            "read_failures": 0,
            "last_frame_age_seconds": None,
            "render_replacements": 0,
        }
        self._frame_times = deque(maxlen=30)
        self._last_frame_time = None

    @property
    def running(self):
        return self.state in (self.STARTING, self.RUNNING, self.RECOVERING)

    @property
    def generation(self):
        with self._lock:
            return self._generation

    @property
    def thread_alive(self):
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def status_snapshot(self):
        with self._lock:
            result = dict(self.metrics)
            if self._last_frame_time is not None:
                result["last_frame_age_seconds"] = max(0.0, time.monotonic() - self._last_frame_time)
            return result

    @staticmethod
    def _backend_candidates(cv2):
        candidates = []
        for name in ("CAP_MSMF", "CAP_DSHOW", "CAP_ANY"):
            value = getattr(cv2, name, None)
            if value is not None and value not in [item[1] for item in candidates]:
                candidates.append((name.removeprefix("CAP_"), value))
        return candidates

    def start(self):
        thread = None
        with self._lock:
            if self.state in (self.STARTING, self.RUNNING, self.RECOVERING):
                return False
            if self._thread and self._thread.is_alive():
                if self.state in (self.STOPPING, self.ERROR):
                    if not self._restart_pending:
                        self._generation += 1
                        self._restart_pending = True
                        self.error = "Restart queued until the prior camera thread exits."
                    return False
                self.error = "Camera thread is still active; restart was not started."
                return False
            self._generation += 1
            thread = self._prepare_start_locked()
        self._clear_frames()
        thread.start()
        return True

    def _prepare_start_locked(self):
        self.error = None
        self.state = self.STARTING
        self._restart_pending = False
        self._stop.clear()
        self._frame_times.clear()
        self._last_frame_time = None
        self.metrics.update({
            "backend": "probing", "actual_resolution": "unknown",
            "negotiated_resolution": "unknown",
            "reported_fps": 0.0, "observed_fps": 0.0, "read_latency_ms": 0.0,
            "dropped_frames": 0, "consecutive_read_failures": 0,
            "frames_published": 0,
            "retry_count": 0, "last_frame_age_seconds": None,
            "read_failures": 0,
            "render_replacements": 0,
        })
        thread = threading.Thread(target=self._capture, args=(self._generation,), daemon=True,
                                  name="SentinelScanCamera")
        self._thread = thread
        return thread

    def service_pending_start(self):
        """Start a queued request only after the previous capture thread has exited."""
        with self._lock:
            if (not self._restart_pending or
                    (self._thread is not None and self._thread.is_alive())):
                return False
            thread = self._prepare_start_locked()
        self._clear_frames()
        thread.start()
        return True

    def _set_error(self, message, generation):
        with self._lock:
            if generation == self._generation and not self._stop.is_set():
                self.error = message
                self.state = self.ERROR

    def _open_capture(self, cv2, excluded_backend=None):
        for backend_name, backend in self._backend_candidates(cv2):
            if backend_name == excluded_backend:
                continue
            if self._stop.is_set():
                return None
            capture = None
            try:
                capture = cv2.VideoCapture(self.camera_index, backend)
                if capture is not None and capture.isOpened():
                    capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                    capture.set(cv2.CAP_PROP_FPS, self.capture_fps)
                    with self._lock:
                        self.metrics["backend"] = backend_name
                        get_property = getattr(capture, "get", lambda _key: 0.0)
                        actual_w = get_property(cv2.CAP_PROP_FRAME_WIDTH)
                        actual_h = get_property(cv2.CAP_PROP_FRAME_HEIGHT)
                        fps = get_property(cv2.CAP_PROP_FPS)
                        self.metrics["negotiated_resolution"] = (
                            f"{int(actual_w)}x{int(actual_h)}" if actual_w and actual_h
                            else "reported on first frame"
                        )
                        self.metrics["reported_fps"] = float(fps) if fps and fps > 0 else 0.0
                    return capture
            except Exception:
                logging.exception("Camera open failed with %s", backend_name)
            if capture is not None:
                try:
                    capture.release()
                except Exception:
                    logging.exception("Could not release failed camera backend")
        return None

    def _publish_frame(self, frame, completed_at, generation, captured_wall_time=None):
        # VideoCapture returns a newly owned ndarray for each successful read.
        # Freeze it before sharing the packet with the UI and VisionWorker so
        # neither consumer can accidentally corrupt the other's frame.
        if hasattr(frame, "setflags"):
            frame.setflags(write=False)
        with self._lock:
            if generation != self._generation or self._stop.is_set():
                return False
            self._sequence += 1
            packet = CameraFrame(
                frame, completed_at, self._sequence, generation,
                time.time() if captured_wall_time is None else captured_wall_time,
            )
            self._latest_packet = packet
        try:
            self.frames.put_nowait(packet)
        except queue.Full:
            try:
                self.frames.get_nowait()
                with self._lock:
                    self.metrics["dropped_frames"] += 1
            except queue.Empty:
                pass
            try:
                self.frames.put_nowait(packet)
            except queue.Full:
                with self._lock:
                    self.metrics["dropped_frames"] += 1
        with self._lock:
            if self._last_frame_time is not None:
                self._frame_times.append(completed_at - self._last_frame_time)
                intervals = [value for value in self._frame_times if value > 0]
                self.metrics["observed_fps"] = len(intervals) / sum(intervals) if intervals else 0.0
            self._last_frame_time = completed_at
            self.metrics["frames_published"] += 1
            self.metrics["actual_resolution"] = f"{frame.shape[1]}x{frame.shape[0]}"
            self.metrics["last_frame_age_seconds"] = 0.0
            # Opening a device handle is not evidence of a working camera.
            if self.state in (self.STARTING, self.RECOVERING):
                self.state = self.RUNNING
        return True

    def _capture(self, generation):
        import cv2

        capture = None
        retries = 0
        failed_backend = None
        try:
            while not self._stop.is_set():
                if self._stop.is_set() or generation != self.generation:
                    return
                capture = self._open_capture(cv2, excluded_backend=failed_backend)
                if capture is None:
                    self._set_error("Camera unavailable or permission denied on supported backends.", generation)
                    return
                consecutive_failures = 0
                while not self._stop.is_set():
                    started = time.monotonic()
                    ok, frame = capture.read()
                    ended = time.monotonic()
                    with self._lock:
                        self.metrics["read_latency_ms"] = (ended - started) * 1000.0
                    if not ok or frame is None:
                        consecutive_failures += 1
                        with self._lock:
                            self.metrics["read_failures"] += 1
                            self.metrics["consecutive_read_failures"] = consecutive_failures
                        if consecutive_failures < 3:
                            continue
                        failed_backend = self.metrics_snapshot_backend()
                        try:
                            capture.release()
                        finally:
                            capture = None
                        if retries >= self.max_retries:
                            self._set_error(
                                "Camera stopped returning frames after recovery retries.",
                                generation,
                            )
                            return
                        delay = self.BACKOFF_SECONDS[min(retries, len(self.BACKOFF_SECONDS) - 1)]
                        retries += 1
                        with self._lock:
                            self.metrics["retry_count"] = retries
                            self.metrics["backend"] = "recovering"
                            self.state = self.RECOVERING
                        if self._stop.wait(delay):
                            return
                        break
                    consecutive_failures = 0
                    with self._lock:
                        self.metrics["consecutive_read_failures"] = 0
                    self._publish_frame(frame, ended, generation, time.time())
                if capture is not None:
                    capture.release()
                    capture = None
                if self._stop.is_set():
                    return
        except Exception as exc:
            logging.exception("Camera capture failed")
            self._set_error(f"Camera error: {exc}", generation)
        finally:
            if capture is not None:
                try:
                    capture.release()
                except Exception as exc:
                    logging.exception("Could not release webcam")
                    with self._lock:
                        self.error = f"Camera release error: {exc}"
                        self.state = self.ERROR
            with self._lock:
                if self.state != self.ERROR:
                    if not self._restart_pending:
                        self.state = self.STOPPED

    def _clear_frames(self):
        with self._lock:
            self._latest_packet = None
        while True:
            try:
                self.frames.get_nowait()
            except queue.Empty:
                return

    def metrics_snapshot_backend(self):
        with self._lock:
            return self.metrics.get("backend")

    def get_frame(self):
        try:
            packet = self.frames.get_nowait()
        except queue.Empty:
            return None
        with self._lock:
            if packet.generation != self._generation:
                return None
        return packet.frame

    def get_frame_packet(self):
        try:
            packet = self.frames.get_nowait()
        except queue.Empty:
            return None
        with self._lock:
            if packet.generation != self._generation or self.state in (self.STOPPING, self.STOPPED, self.ERROR):
                return None
        return packet

    def latest_frame_packet(self, copy_frame=True):
        """Return a non-consuming snapshot for event capture and other readers.

        The preview remains the sole consumer of the one-slot queue. The packet
        shares the camera-owned immutable array unless a caller explicitly asks
        for its own writable copy.
        """
        with self._lock:
            packet = self._latest_packet
            if (packet is None or packet.generation != self._generation
                    or self.state != self.RUNNING):
                return None
            if not copy_frame:
                return packet
            return CameraFrame(
                packet.frame.copy(), packet.captured_at, packet.sequence,
                packet.generation, packet.captured_wall_time,
            )

    def stop(self, wait=False, timeout=1.5):
        with self._lock:
            thread = self._thread
            alive = thread is not None and thread.is_alive()
            self._restart_pending = False
            if alive:
                if self.state != self.STOPPING:
                    self._generation += 1
                    self.state = self.STOPPING
                    self._stop.set()
            else:
                self._generation += 1
                self.state = self.STOPPED
                self.error = None
        if wait and alive:
            thread.join(timeout=timeout)
            with self._lock:
                if not thread.is_alive() and self.state != self.ERROR:
                    self.state = self.STOPPED
                    self.error = None
        self._clear_frames()
