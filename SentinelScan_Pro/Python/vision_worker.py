"""Bounded background image analysis; GUI polling never performs inference."""
from dataclasses import dataclass
import logging
import queue
import threading
import time
from concurrent.futures import Future, InvalidStateError, TimeoutError as FutureTimeout
from collections import deque
import math
import zlib

import cv2
import numpy as np

from config import (
    DETECTOR_CONFIDENCE, DETECTOR_MODEL_TYPE, RESOURCE_CONSCIOUS_MODE,
    RESOURCE_CPU_THROTTLE_PERCENT, RESOURCE_LOW_MEMORY_GIB,
    VISION_MAX_INPUT_AGE_SECONDS, VISION_MIN_PROCESS_FPS, VISION_PROCESS_FPS,
    VISION_STATIC_FALLBACK_FPS, VISUAL_CHANGE_THRESHOLD,
)
from sensor_logic import visual_change_ratio
from detection_tracker import DetectionTracker


@dataclass(frozen=True)
class VisionResult:
    captured_at: float
    processed_at: float
    change_ratio: float | None
    processing_ms: float
    detections: tuple
    inference_ms: float | None
    error: str | None = None
    annotated_frame: object = None
    sequence: int = 0
    generation: int = 0
    captured_wall_time: float | None = None
    brightness_mean: float | None = None
    sharpness_variance: float | None = None
    source_frame: object = None
    preprocessing_ms: float | None = None
    onnx_ms: float | None = None
    postprocessing_ms: float | None = None
    nms_ms: float | None = None
    filtering_ms: float | None = None
    tracking_ms: float | None = None


class VisionWorker:
    """Observe latest frames, using motion for cadence and bounded fallback checks."""

    def __init__(self, model_path=None, process_fps=VISION_PROCESS_FPS,
                 model_type=DETECTOR_MODEL_TYPE, nms_threshold=None,
                 allowed_classes=None, min_box_area_ratio=0.0005,
                 class_confidence_thresholds=None, include_annotated_frame=True):
        self.process_fps = max(0.2, float(process_fps))
        self.min_process_fps = min(self.process_fps, max(0.2, float(VISION_MIN_PROCESS_FPS)))
        self.model_type = str(model_type).lower()
        self.resource_conscious = RESOURCE_CONSCIOUS_MODE
        self.resource_cpu_threshold = RESOURCE_CPU_THROTTLE_PERCENT
        self.resource_memory_threshold = RESOURCE_LOW_MEMORY_GIB
        self.confidence_threshold = float(DETECTOR_CONFIDENCE)
        from config import DETECTOR_NMS_THRESHOLD
        self.nms_threshold = DETECTOR_NMS_THRESHOLD if nms_threshold is None else float(nms_threshold)
        self.allowed_classes = frozenset(allowed_classes or ())
        self.class_confidence_thresholds = {
            str(name): float(value)
            for name, value in (class_confidence_thresholds or {}).items()
        }
        self.min_box_area_ratio = min(0.2, max(0.0, float(min_box_area_ratio)))
        self.include_annotated_frame = bool(include_annotated_frame)
        self.performance_mode = "Balanced" if self.process_fps > 1.5 else "Low Resource"
        self.tracker = DetectionTracker()
        self._resource_snapshot = {}
        self._throttle_level = 0
        self._pressure_since = None
        self._recovery_since = None
        self._throttle_reason = None
        self._generation = 0
        self._frames = queue.Queue(maxsize=1)
        self._results = queue.Queue(maxsize=1)
        self._event_jobs = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread = None
        self._lock = threading.Lock()
        self._reference = None
        self.model_path = model_path
        self.detector_state = "NOT CONFIGURED"
        self._detector_initialized = False
        self.last_error = None
        self.dropped_frames = 0
        self.dropped_results = 0
        self.scheduled_skips = 0
        self._inference_times = deque(maxlen=30)
        self._inference_latencies = deque(maxlen=30)
        self._frame_ages_ms = deque(maxlen=30)
        self._stage_times = {
            name: deque(maxlen=30) for name in (
                "preprocessing_ms", "onnx_ms", "postprocessing_ms", "nms_ms",
                "filtering_ms", "tracking_ms",
            )
        }
        self.model_load_ms = None
        self.stale_frames_dropped = 0

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def set_reference(self, frame):
        reference = None if frame is None else frame.copy()
        with self._lock:
            self._reference = reference

    def set_generation(self, generation):
        with self._lock:
            self._generation = int(generation)
            self.tracker.reset()
        self._clear_queue(self._frames)
        self._clear_queue(self._results)

    def display_detections(self, timestamp=None, generation=None):
        """Return short-lived tracker overlays for the live preview only."""
        now = time.monotonic() if timestamp is None else float(timestamp)
        with self._lock:
            if generation is not None and int(generation) != self._generation:
                return ()
            return self.tracker.overlay_predictions(now)

    @staticmethod
    def _clear_queue(target):
        while True:
            try:
                target.get_nowait()
            except queue.Empty:
                return

    def set_confidence(self, value):
        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError("Confidence threshold must be between 0 and 1")
        with self._lock:
            self.confidence_threshold = value

    def set_detection_options(self, confidence=None, nms_threshold=None,
                              allowed_classes=None, min_box_area_ratio=None,
                              class_confidence_thresholds=None):
        if confidence is not None:
            confidence = float(confidence)
            if not 0.05 <= confidence <= 0.95:
                raise ValueError("Confidence must be between 0.05 and 0.95")
        if nms_threshold is not None:
            nms_threshold = float(nms_threshold)
            if not 0.1 <= nms_threshold <= 0.9:
                raise ValueError("NMS threshold must be between 0.1 and 0.9")
        if min_box_area_ratio is not None:
            min_box_area_ratio = float(min_box_area_ratio)
            if not 0 <= min_box_area_ratio <= 0.2:
                raise ValueError("Minimum box area must be between 0 and 20 percent")
        thresholds = None
        if class_confidence_thresholds is not None:
            thresholds = {str(name): float(value)
                          for name, value in class_confidence_thresholds.items()}
            if any(not 0.05 <= value <= 0.95 for value in thresholds.values()):
                raise ValueError("Per-class confidence thresholds must be between 0.05 and 0.95")
        with self._lock:
            if confidence is not None:
                self.confidence_threshold = confidence
            if nms_threshold is not None:
                self.nms_threshold = nms_threshold
            if allowed_classes is not None:
                self.allowed_classes = frozenset(allowed_classes)
            if min_box_area_ratio is not None:
                self.min_box_area_ratio = min_box_area_ratio
            if thresholds is not None:
                self.class_confidence_thresholds = thresholds

    def set_performance_mode(self, mode):
        mode = str(mode).strip().title()
        if mode == "Light":  # Migrate saved settings from the previous UI name.
            mode = "Low Resource"
        if mode not in {"Low Resource", "Balanced", "Quality"}:
            raise ValueError("Performance mode must be Low Resource, Balanced, or Quality")
        from config import VISION_BALANCED_FPS, VISION_LOW_RESOURCE_FPS, VISION_QUALITY_FPS
        target = {
            "Low Resource": VISION_LOW_RESOURCE_FPS,
            "Balanced": VISION_BALANCED_FPS,
            "Quality": VISION_QUALITY_FPS,
        }[mode]
        with self._lock:
            self.performance_mode = mode
            self.process_fps = target
            self.min_process_fps = min(target, max(0.2, float(VISION_MIN_PROCESS_FPS)))
            self.tracker.max_age_seconds = max(2.0, 2.5 / target)
            self._throttle_level = 0
            self._pressure_since = None
            self._recovery_since = None
            self._throttle_reason = None

    @staticmethod
    def _finite_metric(metrics, name):
        try:
            value = float(metrics.get(name))
            return value if math.isfinite(value) else None
        except (TypeError, ValueError):
            return None

    def set_resource_snapshot(self, metrics, sampled_at=None):
        """Apply resource throttling with sustained-pressure and recovery hysteresis.

        A single noisy 1-second CPU sample no longer drops Balanced mode to
        0.5 FPS. Moderate pressure halves the selected rate after 2.5 seconds;
        severe pressure uses the minimum rate only after 3 seconds. Recovery
        restores one step every 5 seconds.
        """
        now = time.monotonic() if sampled_at is None else float(sampled_at)
        with self._lock:
            self._resource_snapshot = dict(metrics or {})
            if not self.resource_conscious:
                self._throttle_level = 0
                self._pressure_since = self._recovery_since = None
                self._throttle_reason = None
                return

            snapshot = self._resource_snapshot
            process_cpu = self._finite_metric(snapshot, "cpu_process_one_core_percent")
            system_cpu = self._finite_metric(snapshot, "cpu_system_percent")
            available_memory = self._finite_metric(snapshot, "available_memory_gib")
            severe_reasons = []
            moderate_reasons = []
            if process_cpu is not None:
                if process_cpu >= 100.0:
                    severe_reasons.append(f"process CPU {process_cpu:.0f}%/core")
                elif process_cpu >= self.resource_cpu_threshold:
                    moderate_reasons.append(f"process CPU {process_cpu:.0f}%/core")
            if system_cpu is not None:
                if system_cpu >= 96.0:
                    severe_reasons.append(f"system CPU {system_cpu:.0f}%")
                elif system_cpu >= 92.0:
                    moderate_reasons.append(f"system CPU {system_cpu:.0f}%")
            critical_memory = available_memory is not None and available_memory < 0.5
            if available_memory is not None:
                if available_memory < 0.75:
                    severe_reasons.append(f"free RAM {available_memory:.1f} GB")
                elif available_memory < 1.0:
                    moderate_reasons.append(f"free RAM {available_memory:.1f} GB")

            if critical_memory:
                self._throttle_level = 2
                self._throttle_reason = severe_reasons[-1]
                self._pressure_since = None
                self._recovery_since = None
                return

            if severe_reasons or moderate_reasons:
                self._recovery_since = None
                if self._pressure_since is None:
                    self._pressure_since = now
                pressure_age = max(0.0, now - self._pressure_since)
                if severe_reasons and pressure_age >= 3.0:
                    self._throttle_level = 2
                    self._throttle_reason = ", ".join(severe_reasons)
                elif pressure_age >= 2.5:
                    self._throttle_level = max(1, self._throttle_level)
                    self._throttle_reason = ", ".join(severe_reasons or moderate_reasons)
                return

            known_metrics = any(value is not None for value in
                                (process_cpu, system_cpu, available_memory))
            normal = (
                known_metrics
                and (process_cpu is None or process_cpu < 80.0)
                and (system_cpu is None or system_cpu < 85.0)
                and (available_memory is None or available_memory >= 1.5)
            )
            self._pressure_since = None
            if normal and self._throttle_level:
                if self._recovery_since is None:
                    self._recovery_since = now
                elif now - self._recovery_since >= 5.0:
                    self._throttle_level -= 1
                    self._recovery_since = now if self._throttle_level else None
                    if self._throttle_level == 0:
                        self._throttle_reason = None
            elif normal:
                self._recovery_since = None
                self._throttle_reason = None
            else:
                self._recovery_since = None

    def _effective_fps(self):
        with self._lock:
            if self._throttle_level >= 2:
                return self.min_process_fps
            if self._throttle_level == 1:
                return max(self.min_process_fps, self.process_fps * 0.5)
            return self.process_fps

    def _observation_fps(self, change_ratio, reference_available):
        """Use the configured rate during change; periodically recheck static scenes."""
        active_fps = self._effective_fps()
        if (reference_available and change_ratio is not None
                and change_ratio < VISUAL_CHANGE_THRESHOLD):
            return min(active_fps, VISION_STATIC_FALLBACK_FPS)
        return active_fps

    @property
    def performance_warning(self):
        return self._effective_fps() < self.process_fps

    def start(self):
        if self.running:
            return
        if self._thread is not None and self._thread.is_alive():
            # A timed-out stop must never spawn a second worker.
            return
        self._thread = None
        self._stop.clear()
        self._detector_initialized = False
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="SentinelScanVision")
        self._thread.start()

    def submit(self, frame, captured_at=None, sequence=0, generation=None,
               captured_wall_time=None):
        if frame is None:
            return
        with self._lock:
            frame_generation = self._generation if generation is None else int(generation)
            if frame_generation != self._generation:
                return
        # CameraManager hands off a new ndarray for each read. The worker treats
        # it as immutable and annotates a separate copy, avoiding one full-frame
        # allocation for every preview frame.
        payload = (frame, captured_at if captured_at is not None else time.monotonic(),
                   sequence, frame_generation,
                   captured_wall_time if captured_wall_time is not None else time.time())
        try:
            self._frames.put_nowait(payload)
        except queue.Full:
            try:
                self._frames.get_nowait()
                self.dropped_frames += 1
            except queue.Empty:
                pass
            try:
                self._frames.put_nowait(payload)
            except queue.Full:
                self.dropped_frames += 1

    def analyze_event_frame(self, frame, timeout=10.0):
        """Run one priority event inference through the existing detector thread.

        This shares the already loaded ONNX session and serializes event work
        with live inference, so sensor events cannot create a second model
        session or race detector configuration.
        """
        if frame is None or getattr(frame, "size", 0) == 0:
            raise ValueError("Sensor event frame is empty")
        if not self.running:
            raise RuntimeError("Live vision worker is not running")
        future = Future()
        job = (frame.copy(), future)
        try:
            self._event_jobs.put_nowait(job)
        except queue.Full as exc:
            raise RuntimeError("Sensor event inference queue is full") from exc
        try:
            return future.result(timeout=max(0.1, float(timeout)))
        except FutureTimeout as exc:
            future.cancel()
            raise TimeoutError("Sensor event inference timed out") from exc

    def _run_event_job(self, detector, frame, future):
        if future.cancelled():
            return
        if detector is None:
            try:
                future.set_exception(RuntimeError(
                    self.last_error or "Object detector unavailable"
                ))
            except InvalidStateError:
                pass
            return
        try:
            with self._lock:
                threshold = self.confidence_threshold
                nms_threshold = self.nms_threshold
                allowed_classes = self.allowed_classes
                minimum_area = self.min_box_area_ratio
                class_thresholds = dict(self.class_confidence_thresholds)
            detector.set_confidence(threshold)
            detector.set_nms_threshold(nms_threshold)
            inference = detector.infer(frame)
            detections = self._filter_detections(
                inference["detections"], frame.shape,
                default_confidence=threshold,
                class_thresholds=class_thresholds,
                allowed_classes=allowed_classes,
                min_box_area_ratio=minimum_area,
            )
            for detection in detections:
                detection["status"] = "EVENT"
            annotated = frame.copy()
            self._draw_detections(annotated, detections)
            if not future.cancelled():
                future.set_result({
                    "detections": tuple(detections),
                    "annotated_frame": annotated,
                    "inference_ms": inference.get("inference_ms"),
                    "model": inference.get("model", self.model_type),
                })
        except Exception as exc:
            if not future.done():
                try:
                    future.set_exception(exc)
                except InvalidStateError:
                    pass

    def _make_detector(self):
        if self.model_path is None:
            self.detector_state = "DISABLED"
            return None
        try:
            from pathlib import Path
            if not Path(self.model_path).is_file():
                self.detector_state = "MODEL MISSING"
                self.last_error = f"ONNX model file not found: {self.model_path}"
                return None
            import time
            from object_detector import NanoDetOnnxDetector, YoloXOnnxDetector
            detector_class = NanoDetOnnxDetector if self.model_type == "nanodet" else YoloXOnnxDetector
            started = time.perf_counter()
            detector = detector_class(
                self.model_path, confidence=self.confidence_threshold,
                nms_threshold=self.nms_threshold, intra_op_threads=1
            )
            self.model_load_ms = (time.perf_counter() - started) * 1000.0
            self.detector_state = f"READY · {self.model_type.upper()} CPU"
            self.last_error = None
            return detector
        except Exception as exc:
            self.last_error = str(exc)
            self.detector_state = "UNAVAILABLE"
            logging.exception("Object detector initialization failed")
            return None

    def _publish(self, result):
        with self._lock:
            if result.generation != self._generation:
                return
        try:
            self._results.put_nowait(result)
        except queue.Full:
            try:
                self._results.get_nowait()
                self.dropped_results += 1
            except queue.Empty:
                pass
            try:
                self._results.put_nowait(result)
            except queue.Full:
                pass

    def _run(self):
        detector = None
        next_process = 0.0
        if not self._detector_initialized:
            detector = self._make_detector()
            self._detector_initialized = True
        while not self._stop.is_set():
            try:
                event_frame, event_future = self._event_jobs.get_nowait()
            except queue.Empty:
                event_frame = event_future = None
            if event_future is not None:
                self._run_event_job(detector, event_frame, event_future)
                self._event_jobs.task_done()
                continue
            try:
                frame, captured_at, sequence, generation, captured_wall_time = self._frames.get(timeout=0.05)
            except queue.Empty:
                continue
            with self._lock:
                if generation != self._generation:
                    continue
            now = time.monotonic()
            while now < next_process and not self._stop.is_set():
                if self._stop.wait(min(next_process - now, 0.25)):
                    break
                now = time.monotonic()
            if self._stop.is_set():
                break
            if now >= next_process:
                # Once the processing slot is available, select the newest
                # waiting frame rather than analyzing the stale one held above.
                while True:
                    try:
                        newer = self._frames.get_nowait()
                    except queue.Empty:
                        break
                    frame, captured_at, sequence, generation, captured_wall_time = newer
                    self.scheduled_skips += 1
                with self._lock:
                    if generation != self._generation:
                        continue
            frame_age = max(0.0, time.monotonic() - captured_at)
            if frame_age > VISION_MAX_INPUT_AGE_SECONDS:
                self.stale_frames_dropped += 1
                next_process = time.monotonic() + 1.0 / self._effective_fps()
                continue
            frame_age_ms = frame_age * 1000.0
            process_slot_started = time.monotonic()
            started = time.perf_counter()
            try:
                with self._lock:
                    reference = None if self._reference is None else self._reference.copy()
                # Downscale both inputs for change analysis; original-resolution
                # frames remain untouched for the preview and local evidence file.
                resized_frame = cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA)
                brightness_mean, sharpness_variance = self._measure_frame_quality(resized_frame)
                resized_reference = None
                if reference is not None:
                    resized_reference = cv2.resize(reference, (320, 240), interpolation=cv2.INTER_AREA)
                ratio = visual_change_ratio(resized_reference, resized_frame)
                detections = ()
                inference_ms = None
                stage_values = {}
                annotated = frame.copy() if self.include_annotated_frame else None
                if detector is not None:
                    with self._lock:
                        threshold = self.confidence_threshold
                        nms_threshold = self.nms_threshold
                        allowed_classes = self.allowed_classes
                        minimum_area = self.min_box_area_ratio
                        class_thresholds = dict(self.class_confidence_thresholds)
                    # Ask the model for a narrow lower-confidence band so an
                    # existing track can survive score wobble. The tracker
                    # still requires the configured floor to create new IDs.
                    default_track_floor = max(0.05, threshold - 0.06)
                    class_track_floors = {
                        name: max(0.05, value - 0.06)
                        for name, value in class_thresholds.items()
                    }
                    model_floor = min(
                        [default_track_floor, *class_track_floors.values()]
                    )
                    detector.set_confidence(model_floor)
                    detector.set_nms_threshold(nms_threshold)
                    result = detector.infer(frame)
                    stage_values = {
                        name: result.get(name)
                        for name in ("preprocessing_ms", "onnx_ms",
                                     "postprocessing_ms", "nms_ms")
                    }
                    filtering_started = time.perf_counter()
                    candidates = self._filter_detections(
                        result["detections"], frame.shape,
                        default_confidence=default_track_floor,
                        class_thresholds=class_track_floors,
                        allowed_classes=allowed_classes,
                        min_box_area_ratio=minimum_area,
                    )
                    stage_values["filtering_ms"] = (
                        time.perf_counter() - filtering_started
                    ) * 1000.0
                    effective_fps = self._effective_fps()
                    tracking_started = time.perf_counter()
                    with self._lock:
                        # set_generation() can run while ONNX inference is in
                        # progress. Never let that old session repopulate the
                        # freshly reset tracker, even though _publish() would
                        # later reject its result.
                        if generation != self._generation:
                            continue
                        self.tracker.max_age_seconds = max(2.0, 2.5 / effective_fps)
                        detections = self.tracker.update(
                            candidates, captured_at,
                            minimum_confidence=threshold,
                            class_confidence_thresholds=class_thresholds,
                        )
                    stage_values["tracking_ms"] = (
                        time.perf_counter() - tracking_started
                    ) * 1000.0
                    inference_ms = result["inference_ms"]
                    if annotated is not None:
                        self._draw_detections(annotated, detections)
                    with self._lock:
                        self._inference_times.append(time.monotonic())
                        self._inference_latencies.append(inference_ms)
                        for name, value in stage_values.items():
                            if value is not None and math.isfinite(float(value)):
                                self._stage_times[name].append(float(value))
                    self.detector_state = f"READY · {self.model_type.upper()} CPU"
                processed = time.monotonic()
                frame_age_ms = max(0.0, processed - captured_at) * 1000.0
                self._publish(VisionResult(
                    captured_at=captured_at,
                    processed_at=processed,
                    change_ratio=ratio,
                    processing_ms=(time.perf_counter() - started) * 1000.0,
                    detections=detections,
                    inference_ms=inference_ms,
                    annotated_frame=annotated,
                    sequence=sequence,
                    generation=generation,
                    captured_wall_time=captured_wall_time,
                    brightness_mean=brightness_mean,
                    sharpness_variance=sharpness_variance,
                    **stage_values,
                    # CameraManager publishes an immutable, newly owned frame.
                    # Dashboard mode can retain that reference and draw scaled
                    # overlays after resize instead of copying/annotating 720p.
                    source_frame=(frame if not self.include_annotated_frame else None),
                ))
                self.last_error = None
            except Exception as exc:
                frame_age_ms = max(0.0, time.monotonic() - captured_at) * 1000.0
                self.last_error = str(exc)
                self.detector_state = "DEGRADED"
                logging.exception("Vision processing failed")
                self._publish(VisionResult(
                    captured_at=captured_at, processed_at=time.monotonic(),
                    change_ratio=None, processing_ms=(time.perf_counter() - started) * 1000.0,
                    detections=(), inference_ms=None, error=str(exc),
                    annotated_frame=(frame.copy() if self.include_annotated_frame else None), sequence=sequence,
                    generation=generation,
                    captured_wall_time=captured_wall_time,
                    source_frame=(frame if not self.include_annotated_frame else None),
                ))
            # Schedule start-to-start instead of sleeping a full interval after
            # inference. The previous end-to-start delay added model time to
            # every period, so a nominal 3 FPS target ran materially slower.
            next_process = max(
                process_slot_started + 1.0 / self._observation_fps(
                    ratio, reference_available=reference is not None
                ),
                time.monotonic(),
            )
            with self._lock:
                self._frame_ages_ms.append(frame_age_ms)
        while True:
            try:
                _frame, future = self._event_jobs.get_nowait()
            except queue.Empty:
                break
            if not future.done():
                try:
                    future.set_exception(RuntimeError("Live vision worker stopped"))
                except InvalidStateError:
                    pass
            self._event_jobs.task_done()

    @staticmethod
    def _measure_frame_quality(frame):
        """Return lightweight luminance and focus proxies for operator feedback."""
        if frame is None or getattr(frame, "size", 0) == 0:
            return None, None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(np.mean(gray)), float(cv2.Laplacian(gray, cv2.CV_64F).var())

    @staticmethod
    def _filter_detections(detections, frame_shape, default_confidence=0.4,
                           class_thresholds=None, allowed_classes=(),
                           min_box_area_ratio=0.0005):
        """Reject malformed boxes and apply class-specific post-inference floors."""
        height, width = int(frame_shape[0]), int(frame_shape[1])
        if height <= 0 or width <= 0:
            return []
        frame_area = height * width
        thresholds = class_thresholds or {}
        allowed = set(allowed_classes or ())
        accepted = []
        for source in detections:
            try:
                name = str(source["class"])
                confidence = float(source["confidence"])
                x, y, box_width, box_height = map(float, source["box_xywh"])
                if (not name or not all(np.isfinite(value) for value in
                        (confidence, x, y, box_width, box_height))
                        or not 0.0 <= confidence <= 1.0
                        or box_width <= 0.0 or box_height <= 0.0):
                    continue
                if allowed and name not in allowed:
                    continue
                if confidence < float(thresholds.get(name, default_confidence)):
                    continue
                left = min(float(width), max(0.0, x))
                top = min(float(height), max(0.0, y))
                right = min(float(width), max(0.0, x + box_width))
                bottom = min(float(height), max(0.0, y + box_height))
                clipped_width, clipped_height = right - left, bottom - top
                if clipped_width <= 0.0 or clipped_height <= 0.0:
                    continue
                if clipped_width * clipped_height / frame_area < min_box_area_ratio:
                    continue
                item = dict(source)
                item["box_xywh"] = [left, top, clipped_width, clipped_height]
                accepted.append(item)
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
        return accepted

    @staticmethod
    def _draw_detections(frame, detections):
        """Annotate the exact inference frame; source/evidence frames stay untouched."""
        height, width = frame.shape[:2]
        occupied_labels = []
        # This method is called on the already-fitted preview, so its pixel
        # dimensions are the actual display scale (including expanded view).
        font_scale = min(0.65, max(0.42, width / 1450.0))
        font_thickness = 2 if font_scale >= 0.72 else 1
        for item in detections:
            try:
                x, y, box_w, box_h = (float(value) for value in item["box_xywh"])
                confidence = float(item["confidence"])
                label = str(item["class"])
                if not all(map(lambda value: value == value and abs(value) != float("inf"),
                               (x, y, box_w, box_h, confidence))):
                    continue
                x1, y1 = max(0, int(x)), max(0, int(y))
                x2, y2 = min(width - 1, int(x + box_w)), min(height - 1, int(y + box_h))
                if x2 <= x1 or y2 <= y1:
                    continue
                # Stable per-class hue with readable contrast against the image.
                hue = zlib.crc32(label.encode("utf-8")) % 180
                color = tuple(int(channel) for channel in cv2.cvtColor(
                    np.uint8([[[hue, 220, 255]]]), cv2.COLOR_HSV2BGR
                )[0, 0])
                status = str(item.get("status", "candidate")).upper()
                track = item.get("track_id")
                predicted = bool(item.get("predicted"))
                age = max(0.0, float(item.get("observation_age_seconds", 0.0)))
                prefix = "PRED" if predicted else status
                words = [prefix, label, f"{confidence:.0%}"]
                if track:
                    words.append(f"#{track}")
                if predicted:
                    words.append(f"{age * 1000:.0f}ms")
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label_scale = font_scale
                label_thickness = font_thickness
                max_text_width = max(1, width - 12)
                # Wrap metadata instead of letting a long label leave the
                # fitted preview; only unusually long single class names need
                # a small per-label scale adjustment.
                while label_scale > 0.34 and any(
                    cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX,
                                    label_scale, label_thickness)[0][0] > max_text_width
                    for word in words
                ):
                    label_scale = max(0.34, label_scale - 0.04)
                    label_thickness = 2 if label_scale >= 0.72 else 1
                label_lines = []
                current_line = ""
                for word in words:
                    candidate_line = f"{current_line} {word}".strip()
                    candidate_width = cv2.getTextSize(
                        candidate_line, cv2.FONT_HERSHEY_SIMPLEX,
                        label_scale, label_thickness
                    )[0][0]
                    if current_line and candidate_width > max_text_width:
                        label_lines.append(current_line)
                        current_line = word
                    else:
                        current_line = candidate_line
                if current_line:
                    label_lines.append(current_line)
                line_sizes = [cv2.getTextSize(
                    line, cv2.FONT_HERSHEY_SIMPLEX, label_scale, label_thickness
                ) for line in label_lines]
                text_w = max((size[0][0] for size in line_sizes), default=0)
                text_h = max((size[0][1] for size in line_sizes), default=1)
                baseline = max((size[1] for size in line_sizes), default=0)
                line_height = text_h + baseline + 1
                label_height = len(label_lines) * line_height + 3
                label_width = min(width, text_w + 6)
                label_left = min(max(0, x1), max(0, width - label_width))
                label_right = min(width - 1, label_left + label_width)
                candidate_tops = []
                if y1 >= label_height:
                    top = y1
                    while top >= label_height:
                        candidate_tops.append(top)
                        top -= label_height + 2
                    # If labels above this box are occupied, try below it.
                    candidate_tops.append(min(height - 1, y2 + label_height))
                else:
                    # The box is too close to the top edge for a label above it.
                    candidate_tops.append(min(height - 1, max(label_height,
                                                               y2 + label_height)))
                chosen = None
                for top in candidate_tops:
                    label_box = (label_left, top - label_height, label_right, top)
                    overlaps = any(
                        label_box[0] < previous[2] and label_box[2] > previous[0]
                        and label_box[1] < previous[3] and label_box[3] > previous[1]
                        for previous in occupied_labels
                    )
                    if not overlaps:
                        chosen = label_box
                        break
                if chosen is None:
                    safe_top = min(height - 1, max(label_height, y1))
                    chosen = (label_left, max(0, safe_top - label_height),
                              label_right, safe_top)
                occupied_labels.append(chosen)
                cv2.rectangle(frame, (chosen[0], chosen[1]),
                              (chosen[2], chosen[3]), color, -1)
                baseline_y = chosen[1] + 2 + text_h
                for line in label_lines:
                    cv2.putText(frame, line, (chosen[0] + 3, baseline_y),
                                cv2.FONT_HERSHEY_SIMPLEX, label_scale, (12, 20, 30),
                                label_thickness, cv2.LINE_AA)
                    baseline_y += line_height
            except (KeyError, TypeError, ValueError, OverflowError):
                continue

    def metrics_snapshot(self):
        with self._lock:
            times = list(self._inference_times)
            latencies = sorted(self._inference_latencies)
            frame_ages = sorted(self._frame_ages_ms)
            stage_averages = {
                name: (sum(values) / len(values) if values else None)
                for name, values in self._stage_times.items()
            }
        fps = 0.0
        if len(times) >= 2 and times[-1] > times[0]:
            fps = (len(times) - 1) / (times[-1] - times[0])
        p95 = (latencies[min(len(latencies) - 1, int(0.95 * (len(latencies) - 1)))]
               if latencies else None)
        age_p95 = (frame_ages[min(len(frame_ages) - 1, int(0.95 * (len(frame_ages) - 1)))]
                   if frame_ages else None)
        return {
            "inference_fps": fps,
            "average_inference_ms": sum(latencies) / len(latencies) if latencies else None,
            "p95_inference_ms": p95,
            **stage_averages,
            "median_result_age_ms": (frame_ages[len(frame_ages) // 2] if frame_ages else None),
            "p95_result_age_ms": age_p95,
            "model_load_ms": self.model_load_ms,
            "target_inference_fps": self._effective_fps(),
            "performance_warning": self.performance_warning,
            "model_type": self.model_type,
            "performance_mode": self.performance_mode,
            "throttle_level": self._throttle_level,
            "throttle_reason": self._throttle_reason,
            "queue_replacements": self.dropped_frames,
            "scheduled_skips": self.scheduled_skips,
            "display_replacements": self.dropped_results,
            "stale_frames_dropped": self.stale_frames_dropped,
        }

    def get_result(self):
        try:
            return self._results.get_nowait()
        except queue.Empty:
            return None

    def stop(self, timeout=1.5):
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        if thread is None or not thread.is_alive():
            self._thread = None
