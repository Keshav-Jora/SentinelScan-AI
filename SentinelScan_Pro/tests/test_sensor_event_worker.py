import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))

from sensor_event_worker import SensorEventVisionWorker


class FreshFrameCamera:
    RUNNING = "RUNNING"

    def __init__(self):
        self.state = self.RUNNING
        self.sequence = 0

    def latest_frame_packet(self, copy_frame=True):
        self.sequence += 1
        rng = np.random.default_rng(self.sequence)
        frame = rng.integers(30, 220, size=(240, 320, 3), dtype=np.uint8)
        if not copy_frame:
            frame.setflags(write=False)
        return SimpleNamespace(
            frame=frame, captured_at=time.monotonic(), sequence=self.sequence,
            generation=3, captured_wall_time=time.time(),
        )


class FakeVisionWorker:
    def analyze_event_frame(self, frame):
        detections = ({"class": "bottle", "confidence": 0.81,
                       "box_xywh": [70, 45, 90, 140], "status": "EVENT"},)
        annotated = frame.copy()
        cv2.rectangle(annotated, (70, 45), (160, 185), (0, 255, 0), 2)
        return {
            "detections": detections,
            "annotated_frame": annotated,
            "inference_ms": 12.5,
            "model": "test-detector",
        }


class SensorEventVisionWorkerTests(unittest.TestCase):
    def test_confirmed_sensor_event_captures_burst_runs_ai_and_saves_unique_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = SensorEventVisionWorker(
                FreshFrameCamera(), FakeVisionWorker(),
                image_dir=Path(directory),
            )
            try:
                self.assertTrue(worker.submit(
                    "event_a1", angle=90, distance_cm=24.3,
                    sensor_event_at=time.monotonic(), sensor_wall_time=time.time(),
                ))
                deadline = time.monotonic() + 4
                result = None
                while time.monotonic() < deadline and result is None:
                    available = worker.drain_results()
                    result = available[0] if available else None
                    time.sleep(0.01)
            finally:
                self.assertTrue(worker.stop(timeout=1))

            self.assertIsNotNone(result)
            self.assertEqual(result.status, "VISUAL_IDENTIFICATION_UNCONFIRMED")
            self.assertEqual(result.capture_count, 5)
            self.assertGreater(result.sharpness, worker.MIN_SHARPNESS)
            self.assertEqual(result.detections[0]["class"], "bottle")
            self.assertNotIn("track_id", result.detections[0])
            original = cv2.imread(result.original_path)
            annotated = cv2.imread(result.annotated_path)
            self.assertEqual(original.shape, (240, 320, 3))
            self.assertEqual(annotated.shape, original.shape)
            self.assertFalse(np.array_equal(original, annotated))
            detail = json.loads(result.details)
            self.assertEqual(detail["visual_association"],
                             "VISUAL_IDENTIFICATION_UNCONFIRMED")
            self.assertEqual(detail["camera_frame_sequence"], result.sequence)
            self.assertEqual(detail["sensor_angle_deg"], 90)
            self.assertEqual(detail["ultrasonic_distance_cm"], 24.3)
            self.assertEqual(detail["model"], "test-detector")

    def test_event_ids_cannot_escape_evidence_path(self):
        worker = SensorEventVisionWorker(FreshFrameCamera(), FakeVisionWorker())
        try:
            self.assertFalse(worker.submit("..\\outside", angle=90,
                                           distance_cm=20))
        finally:
            self.assertTrue(worker.stop(timeout=1))

    def test_existing_event_evidence_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "sensor_events"
            folder.mkdir()
            existing = folder / "sensor_event_keep_original_original.jpg"
            existing.write_bytes(b"existing evidence")
            worker = SensorEventVisionWorker(
                FreshFrameCamera(), FakeVisionWorker(), image_dir=Path(directory)
            )
            try:
                self.assertTrue(worker.submit("keep_original"))
                deadline = time.monotonic() + 3
                results = []
                while time.monotonic() < deadline and not results:
                    results = worker.drain_results()
                    time.sleep(0.01)
            finally:
                self.assertTrue(worker.stop(timeout=1))
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].status, "ANALYSIS FAILED")
            self.assertEqual(existing.read_bytes(), b"existing evidence")

    def test_dark_or_blurred_frames_are_rejected(self):
        dark = np.zeros((240, 320, 3), dtype=np.uint8)
        blurred = np.full((240, 320, 3), 120, dtype=np.uint8)
        self.assertIsNone(SensorEventVisionWorker._quality(dark))
        self.assertIsNone(SensorEventVisionWorker._quality(blurred))

    def test_camera_unavailable_keeps_sensor_event_unconfirmed_without_images(self):
        class StoppedCamera(FreshFrameCamera):
            def __init__(self):
                super().__init__()
                self.state = "STOPPED"

            def latest_frame_packet(self, copy_frame=True):
                return None

        with tempfile.TemporaryDirectory() as directory:
            worker = SensorEventVisionWorker(
                StoppedCamera(), FakeVisionWorker(), image_dir=directory
            )
            worker.CAPTURE_TIMEOUT_SECONDS = 0.03
            worker.SAMPLE_INTERVAL_SECONDS = 0.005
            try:
                self.assertTrue(worker.submit("event_b2", angle=120,
                                              distance_cm=18.0))
                deadline = time.monotonic() + 1
                results = []
                while time.monotonic() < deadline and not results:
                    results = worker.drain_results()
                    time.sleep(0.005)
            finally:
                self.assertTrue(worker.stop(timeout=1))

            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].status,
                             "VISUAL_IDENTIFICATION_UNCONFIRMED")
            self.assertIsNone(results[0].original_path)
            self.assertFalse((Path(directory) / "sensor_events").exists())


if __name__ == "__main__":
    unittest.main()
