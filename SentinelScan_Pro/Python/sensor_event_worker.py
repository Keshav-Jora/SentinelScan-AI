"""Bounded asynchronous image burst and AI analysis for Arduino events."""
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import queue
import re
import threading
import time

import cv2
import numpy as np

from config import IMAGE_DIR


@dataclass(frozen=True)
class SensorVisionResult:
    event_id: str
    status: str
    details: str
    original_path: str | None = None
    annotated_path: str | None = None
    detections: tuple = ()
    sequence: int | None = None
    captured_wall_time: float | None = None
    capture_count: int = 0
    sharpness: float | None = None
    inference_ms: float | None = None
    error: str | None = None
    model: str | None = None
    processing_ms: float | None = None


class SensorEventVisionWorker:
    """Select a sharp frame burst member and analyze it off the GUI thread.

    Sensor readings and visual predictions are deliberately stored as separate
    fields. There is no camera/servo calibration in this project, so a model
    result never claims to identify the ultrasonic return.
    """

    BURST_SIZE = 5
    SAMPLE_INTERVAL_SECONDS = 0.09
    CAPTURE_TIMEOUT_SECONDS = 2.0
    MAX_FRAME_AGE_SECONDS = 0.75
    MIN_BRIGHTNESS = 8.0
    MAX_BRIGHTNESS = 248.0
    MIN_SHARPNESS = 4.0

    def __init__(self, camera, vision_worker, image_dir=IMAGE_DIR):
        self.camera = camera
        self.vision_worker = vision_worker
        self.image_dir = Path(image_dir) / "sensor_events"
        self._requests = queue.Queue(maxsize=1)
        self._results = queue.Queue(maxsize=8)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._status = "WAITING FOR SENSOR"
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="SentinelScanSensorVision")
        self._thread.start()

    @property
    def status(self):
        with self._lock:
            return self._status

    @property
    def thread_alive(self):
        return self._thread.is_alive()

    def submit(self, event_id, angle=None, distance_cm=None,
               sensor_event_at=None, sensor_wall_time=None):
        request = {
            "event_id": str(event_id),
            "angle": angle,
            "distance_cm": distance_cm,
            "sensor_event_at": sensor_event_at,
            "sensor_wall_time": sensor_wall_time,
        }
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", request["event_id"]):
            return False
        with self._lock:
            if self._stop.is_set():
                return False
            try:
                self._requests.put_nowait(request)
            except queue.Full:
                return False
            self._status = "CAPTURING SENSOR EVENT"
        return True

    def drain_results(self, limit=8):
        items = []
        for _ in range(max(1, int(limit))):
            try:
                items.append(self._results.get_nowait())
            except queue.Empty:
                break
        return items

    @staticmethod
    def _quality(frame):
        if frame is None or getattr(frame, "size", 0) == 0:
            return None
        if len(frame.shape) != 3 or frame.shape[2] != 3:
            return None
        height, width = frame.shape[:2]
        if height < 2 or width < 2:
            return None
        scale = min(1.0, 320.0 / width, 240.0 / height)
        small = cv2.resize(frame, (max(1, round(width * scale)),
                                  max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if (not np.isfinite(brightness) or not np.isfinite(sharpness)
                or brightness < SensorEventVisionWorker.MIN_BRIGHTNESS
                or brightness > SensorEventVisionWorker.MAX_BRIGHTNESS
                or sharpness < SensorEventVisionWorker.MIN_SHARPNESS):
            return None
        return sharpness

    def _capture_burst(self):
        samples = []
        seen = set()
        deadline = time.monotonic() + self.CAPTURE_TIMEOUT_SECONDS
        while (not self._stop.is_set() and len(samples) < self.BURST_SIZE
               and time.monotonic() < deadline):
            if getattr(self.camera, "state", None) in {
                    getattr(self.camera, "STOPPED", "STOPPED"),
                    getattr(self.camera, "ERROR", "ERROR")}:
                break
            packet = self.camera.latest_frame_packet(copy_frame=True)
            if packet is not None and packet.sequence not in seen:
                seen.add(packet.sequence)
                age = max(0.0, time.monotonic() - packet.captured_at)
                if age <= self.MAX_FRAME_AGE_SECONDS:
                    sharpness = self._quality(packet.frame)
                    if sharpness is not None:
                        samples.append((sharpness, packet))
            self._stop.wait(self.SAMPLE_INTERVAL_SECONDS)
        return samples

    def _analyze(self, request):
        started = time.perf_counter()
        event_id = request["event_id"]
        samples = self._capture_burst()
        if not samples:
            return SensorVisionResult(
                event_id, "VISUAL_IDENTIFICATION_UNCONFIRMED",
                self._detail(request, "no fresh, sufficiently clear camera frames"),
                error="No usable camera frame was available for the sensor event.",
            )
        sharpness, packet = max(samples, key=lambda item: item[0])
        with self._lock:
            self._status = "ANALYZING SENSOR IMAGE"
        inference = self.vision_worker.analyze_event_frame(packet.frame)
        detections = inference["detections"]
        annotated = inference["annotated_frame"]

        self.image_dir.mkdir(parents=True, exist_ok=True)
        original_path = self.image_dir / f"sensor_event_{event_id}_original.jpg"
        annotated_path = self.image_dir / f"sensor_event_{event_id}_annotated.jpg"
        reserved = []
        try:
            for target in (original_path, annotated_path):
                with target.open("xb"):
                    pass
                reserved.append(target)
            if not cv2.imwrite(str(original_path), packet.frame):
                raise OSError(f"Could not write original event image: {original_path}")
            if not cv2.imwrite(str(annotated_path), annotated):
                raise OSError(f"Could not write annotated event image: {annotated_path}")
        except Exception:
            # Remove only partial files created for this unique, previously
            # unused event ID. Existing user evidence is never touched.
            for target in reserved:
                target.unlink(missing_ok=True)
            raise

        labels = [
            {"class": item["class"], "confidence": round(float(item["confidence"]), 4),
             "box_xywh": [round(float(value), 2) for value in item["box_xywh"]]}
            for item in detections
        ]
        status = "VISUAL_IDENTIFICATION_UNCONFIRMED"
        note = ("camera detections are model predictions only; camera-to-ultrasonic "
                "association is not calibrated")
        processing_ms = (time.perf_counter() - started) * 1000.0
        return SensorVisionResult(
            event_id, status,
            self._detail(request, note, labels, original_path, annotated_path,
                         packet.sequence, packet.captured_wall_time, sharpness,
                         inference.get("inference_ms"),
                         inference.get("model"), len(samples),
                         processing_ms),
            str(original_path), str(annotated_path), tuple(labels), packet.sequence,
            packet.captured_wall_time, len(samples), sharpness,
            inference.get("inference_ms"), model=inference.get("model"),
            processing_ms=processing_ms,
        )

    @staticmethod
    def _detail(request, note, detections=None, original=None, annotated=None,
                frame_sequence=None, captured_wall_time=None, sharpness=None,
                inference_ms=None, model=None, capture_count=0,
                processing_ms=None):
        return json.dumps({
            "event_id": request["event_id"],
            "sensor_angle_deg": request.get("angle"),
            "ultrasonic_distance_cm": request.get("distance_cm"),
            "sensor_event_at": request.get("sensor_wall_time"),
            "camera_frame_sequence": frame_sequence,
            "camera_frame_captured_at": captured_wall_time,
            "selected_frame_sharpness": sharpness,
            "inference_ms": inference_ms,
            "processing_ms": processing_ms,
            "capture_count": capture_count,
            "model": model,
            "visual_association": "VISUAL_IDENTIFICATION_UNCONFIRMED",
            "detections": detections or [],
            "original_image": str(original) if original else None,
            "annotated_image": str(annotated) if annotated else None,
            "note": note,
        }, ensure_ascii=False, separators=(",", ":"))

    def _publish(self, result):
        try:
            self._results.put_nowait(result)
        except queue.Full:
            try:
                self._results.get_nowait()
            except queue.Empty:
                pass
            try:
                self._results.put_nowait(result)
            except queue.Full:
                logging.error("Sensor vision result queue remained full; event=%s",
                              result.event_id)

    def _run(self):
        while not self._stop.is_set():
            try:
                request = self._requests.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                with self._lock:
                    self._status = "CAPTURING FRAMES"
                result = self._analyze(request)
            except FileExistsError as exc:
                logging.warning("Sensor event evidence collision: %s", exc)
                result = SensorVisionResult(
                    request["event_id"], "ANALYSIS FAILED",
                    self._detail(request, f"evidence path already exists: {exc}"),
                    error=str(exc),
                )
            except Exception as exc:
                logging.exception("Sensor-triggered visual analysis failed")
                result = SensorVisionResult(
                    request["event_id"], "ANALYSIS FAILED",
                    self._detail(request, f"analysis error: {exc}"), error=str(exc),
                )
            self._publish(result)
            with self._lock:
                self._status = result.status
            self._requests.task_done()

    def stop(self, timeout=2.0):
        with self._lock:
            self._stop.set()
        self._thread.join(timeout=max(0.0, timeout))
        return not self._thread.is_alive()
