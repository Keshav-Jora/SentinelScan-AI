import sys
import tempfile
import time
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))

from config import (MODEL_DIR, OBJECT_DETECTOR_MODEL, REFERENCE_IMAGE_FILE,
                    VISUAL_CHANGE_THRESHOLD)
from object_detector import NanoDetOnnxDetector, YoloXOnnxDetector
from vision_worker import VisionWorker
from detection_tracker import DetectionTracker
from settings_manager import default_settings
import vision_worker

YOLOX_MODEL = MODEL_DIR / "object_detection_yolox_2022nov.onnx"
BOTTLE_SCENE = REFERENCE_IMAGE_FILE.parent / "event_20261122_165637_884752.jpg"


class VisionWorkerTests(unittest.TestCase):
    def test_yolox_unletterbox_clips_using_unclipped_model_box(self):
        # At scale 0.5, x=-20 and width=100 end at source x=160. Clamping x
        # before unscaling would incorrectly expand the box to x=200.
        box = YoloXOnnxDetector._unletterbox_box((-20, 10, 100, 80), 0.5, (720, 1280))
        self.assertEqual(box, (0.0, 20.0, 160.0, 160.0))

    def test_tracker_keeps_id_across_brief_misses_then_expires(self):
        tracker = DetectionTracker(min_hits=3, max_missed_frames=2, max_age_seconds=3)
        detection = {"class": "person", "box_xywh": [10, 10, 40, 40], "confidence": 0.9}
        first = tracker.update([detection], 1.0)[0]
        tracker.update([detection], 1.5)
        tracked = tracker.update([detection], 2.0)[0]
        self.assertEqual(tracked["track_id"], first["track_id"])
        self.assertEqual(tracked["status"], "tracked")

        self.assertEqual(tracker.update([], 2.5), ())
        resumed = tracker.update([detection], 3.0)[0]
        self.assertEqual(resumed["track_id"], first["track_id"])
        self.assertEqual(resumed["persistence"], 1)
        self.assertEqual(resumed["status"], "candidate")

        tracker.update([], 3.5)
        tracker.update([], 4.0)
        tracker.update([], 4.5)
        restarted = tracker.update([detection], 5.0)[0]
        self.assertNotEqual(restarted["track_id"], first["track_id"])
        self.assertEqual(restarted["persistence"], 1)

    def test_tracker_motion_prediction_preserves_id_after_occlusion(self):
        tracker = DetectionTracker(iou_threshold=0.3, max_age_seconds=2.0,
                                   max_missed_frames=2)
        def box(x):
            return {"class": "person", "box_xywh": [x, 20, 30, 40], "confidence": 0.9}

        first = tracker.update([box(10)], 1.0)[0]
        tracker.update([box(20)], 1.5)
        moved = tracker.update([box(30)], 2.0)[0]
        self.assertEqual(moved["track_id"], first["track_id"])
        self.assertEqual(tracker.update([], 2.5), ())
        after_occlusion = tracker.update([box(50)], 3.0)[0]

        self.assertEqual(after_occlusion["track_id"], first["track_id"])
        self.assertEqual(after_occlusion["box_xywh"], (50.0, 20.0, 30.0, 40.0))
        self.assertEqual(after_occlusion["persistence"], 1)
        self.assertEqual(after_occlusion["status"], "candidate")

    def test_tracker_motion_prediction_keeps_two_same_class_ids_separate(self):
        tracker = DetectionTracker(iou_threshold=0.2, max_age_seconds=2.0)
        def box(x):
            return {"class": "person", "box_xywh": [x, 20, 30, 40], "confidence": 0.9}

        first = tracker.update([box(10), box(110)], 1.0)
        ids = [item["track_id"] for item in first]
        tracker.update([box(25), box(95)], 1.5)
        tracker.update([], 2.0)
        resumed = tracker.update([box(55), box(65)], 2.5)

        self.assertEqual([item["track_id"] for item in resumed], ids)

    def test_preview_tracker_overlays_are_predicted_short_lived_and_miss_gated(self):
        tracker = DetectionTracker(min_hits=3, max_age_seconds=2.0)
        detection = {"class": "person", "confidence": 0.84,
                     "box_xywh": [10, 10, 40, 40]}
        first = tracker.update([detection], 1.0)[0]
        tracker.update([detection], 1.1)
        confirmed = tracker.update([detection], 1.2)[0]

        overlay = tracker.overlay_predictions(1.32)
        self.assertEqual(len(overlay), 1)
        self.assertEqual(overlay[0]["track_id"], confirmed["track_id"])
        self.assertEqual(overlay[0]["class"], "person")
        self.assertTrue(overlay[0]["predicted"])
        self.assertAlmostEqual(overlay[0]["observation_age_seconds"], 0.12)
        self.assertEqual(first["track_id"], confirmed["track_id"])
        self.assertEqual(tracker.overlay_predictions(1.86), ())

        candidate_tracker = DetectionTracker(min_hits=3)
        candidate_tracker.update([detection], 2.0)
        self.assertEqual(len(candidate_tracker.overlay_predictions(2.1)), 1)
        self.assertEqual(candidate_tracker.overlay_predictions(2.16), ())

        tracker.update([], 1.4)
        self.assertEqual(len(tracker.overlay_predictions(1.41)), 1)
        tracker.update([], 1.5)
        self.assertEqual(tracker.overlay_predictions(1.41), ())

    def test_worker_display_overlays_are_generation_gated(self):
        worker = VisionWorker(model_path=None)
        worker.set_generation(7)
        worker.tracker.update([{"class": "bottle", "confidence": 0.8,
                                "box_xywh": [1, 2, 20, 30]}], 10.0)
        self.assertEqual(worker.display_detections(10.05, generation=6), ())
        self.assertEqual(len(worker.display_detections(10.05, generation=7)), 1)

    def test_tracker_smooths_stationary_jitter_but_follows_fast_motion(self):
        tracker = DetectionTracker(min_hits=2, max_age_seconds=2.0)
        def detection(x, confidence=0.85, width=40, height=80):
            return {"class": "person", "confidence": confidence,
                    "box_xywh": [x, 20, width, height]}

        first = tracker.update([detection(100)], 1.0)[0]
        second = tracker.update([detection(108)], 1.2)[0]
        self.assertEqual(first["track_id"], second["track_id"])
        self.assertLess(second["box_xywh"][0] - first["box_xywh"][0], 8)
        third = tracker.update([detection(148)], 1.4)[0]
        self.assertEqual(third["track_id"], first["track_id"])
        self.assertGreater(third["box_xywh"][0], second["box_xywh"][0])
        self.assertGreaterEqual(148 - third["box_xywh"][0], 0)
        self.assertLess(148 - third["box_xywh"][0], 10)

        posture_tracker = DetectionTracker(min_hits=2)
        upright = posture_tracker.update([detection(50, width=40, height=80)], 1.0)[0]
        changed_posture = posture_tracker.update(
            [detection(50, width=50, height=100)], 1.2
        )[0]
        self.assertEqual(changed_posture["track_id"], upright["track_id"])
        self.assertGreater(changed_posture["box_xywh"][2], 40)
        self.assertLess(changed_posture["box_xywh"][2], 50)
        self.assertGreater(changed_posture["box_xywh"][3], 80)
        self.assertLess(changed_posture["box_xywh"][3], 100)

    def test_confidence_hysteresis_continues_tracks_but_rejects_new_weak_boxes(self):
        tracker = DetectionTracker(min_hits=2)
        high = {"class": "person", "confidence": 0.7,
                "box_xywh": [10, 10, 40, 60]}
        first = tracker.update([high], 1.0, minimum_confidence=0.4)[0]
        weak_match = {**high, "confidence": 0.36,
                      "box_xywh": [12, 10, 40, 60]}
        continuing = tracker.update([weak_match], 1.2,
                                    minimum_confidence=0.4)[0]
        self.assertEqual(continuing["track_id"], first["track_id"])

        weak_new = {**weak_match, "box_xywh": [200, 10, 40, 60]}
        self.assertEqual(tracker.update([weak_new], 1.4,
                                       minimum_confidence=0.4), ())

    def test_worker_requests_hysteresis_band_and_keeps_the_existing_track(self):
        class ScoreWobbleDetector:
            def __init__(self):
                self.scores = iter((0.7, 0.36))
                self.confidence_floors = []

            def set_confidence(self, value):
                self.confidence_floors.append(value)

            def set_nms_threshold(self, _value):
                pass

            def infer(self, _frame):
                score = next(self.scores)
                return {"detections": [{
                    "class": "person", "confidence": score,
                    "box_xywh": [10, 10, 40, 60],
                }], "inference_ms": 1.0}

        worker = VisionWorker(model_path=None, process_fps=20)
        detector = ScoreWobbleDetector()
        with patch.object(worker, "_make_detector", return_value=detector):
            worker.start()
            try:
                frame = np.zeros((100, 100, 3), dtype=np.uint8)
                results = []
                for sequence in (1, 2):
                    worker.submit(frame, captured_at=time.monotonic(), sequence=sequence)
                    result = None
                    deadline = time.monotonic() + 1
                    while result is None and time.monotonic() < deadline:
                        time.sleep(0.005)
                        result = worker.get_result()
                    self.assertIsNotNone(result)
                    results.append(result.detections[0])
                self.assertEqual(results[0]["track_id"], results[1]["track_id"])
                self.assertEqual(detector.confidence_floors, [0.34, 0.34])
            finally:
                worker.stop()

    def test_confirmed_track_bridges_one_missed_detector_update_then_expires(self):
        tracker = DetectionTracker(min_hits=3)
        detection = {"class": "person", "confidence": 0.8,
                     "box_xywh": [20, 20, 50, 90]}
        observed = tracker.update([detection], 1.0)[0]
        tracker.update([detection], 1.1)
        tracker.update([detection], 1.2)
        tracker.update([], 1.3)

        bridge = tracker.overlay_predictions(1.35)
        self.assertEqual(len(bridge), 1)
        self.assertEqual(bridge[0]["track_id"], observed["track_id"])
        self.assertTrue(bridge[0]["predicted"])
        self.assertEqual(bridge[0]["missed_frames"], 1)
        tracker.update([], 1.4)
        self.assertEqual(tracker.overlay_predictions(1.41), ())

    def test_missing_model_is_detected_at_worker_start_without_camera_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "missing.onnx"
            worker = VisionWorker(model_path=model_path)
            worker.start()
            try:
                deadline = time.monotonic() + 2
                while worker.detector_state == "NOT CONFIGURED" and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertEqual(worker.detector_state, "MODEL MISSING")
                self.assertIn("not found", worker.last_error.lower())
            finally:
                worker.stop()

    @unittest.skipUnless(OBJECT_DETECTOR_MODEL.is_file(), "selected model unavailable")
    def test_bundled_model_validates_during_worker_start_without_camera_frames(self):
        worker = VisionWorker(model_path=OBJECT_DETECTOR_MODEL)
        worker.start()
        try:
            deadline = time.monotonic() + 4
            while worker.detector_state == "NOT CONFIGURED" and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(worker.detector_state.startswith("READY"), worker.last_error)
            self.assertGreater(worker.model_load_ms, 0)
        finally:
            worker.stop()

    def test_incompatible_model_error_is_reported_at_startup(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "bad.onnx"
            model_path.write_bytes(b"present but invalid")
            worker = VisionWorker(model_path=model_path)
            with patch("object_detector.NanoDetOnnxDetector", side_effect=ValueError("unexpected model input")):
                with self.assertLogs(level="ERROR"):
                    worker.start()
                    try:
                        deadline = time.monotonic() + 2
                        while worker.detector_state == "NOT CONFIGURED" and time.monotonic() < deadline:
                            time.sleep(0.01)
                        self.assertEqual(worker.detector_state, "UNAVAILABLE")
                        self.assertIn("unexpected model input", worker.last_error)
                    finally:
                        worker.stop()

    def test_filter_applies_class_thresholds_and_clips_or_rejects_boxes(self):
        detections = [
            {"class": "person", "confidence": 0.59, "box_xywh": [10, 10, 20, 20]},
            {"class": "person", "confidence": 0.61, "box_xywh": [-5, 10, 20, 20]},
            {"class": "chair", "confidence": 0.45, "box_xywh": [30, 30, 20, 20]},
            {"class": "person", "confidence": 0.9, "box_xywh": [float("nan"), 0, 10, 10]},
        ]
        accepted = VisionWorker._filter_detections(
            detections, (100, 100, 3), default_confidence=0.4,
            class_thresholds={"person": 0.6}, min_box_area_ratio=0.001,
        )
        self.assertEqual([item["class"] for item in accepted], ["person", "chair"])
        self.assertEqual(accepted[0]["box_xywh"], [0.0, 10.0, 15.0, 20.0])

    def test_frame_quality_proxies_distinguish_dark_and_detailed_frames(self):
        dark = np.zeros((40, 40, 3), dtype=np.uint8)
        mean_dark, sharp_dark = VisionWorker._measure_frame_quality(dark)
        detailed = np.zeros((40, 40, 3), dtype=np.uint8)
        detailed[:, 20:] = 255
        _mean_detail, sharp_detail = VisionWorker._measure_frame_quality(detailed)
        self.assertEqual(mean_dark, 0.0)
        self.assertEqual(sharp_dark, 0.0)
        self.assertGreater(sharp_detail, sharp_dark)

    def test_three_configurable_performance_profiles(self):
        worker = VisionWorker(model_path=None)
        for name, expected in (("Low Resource", 0.5), ("Balanced", 5.0), ("Quality", 8.0)):
            with self.subTest(name=name):
                worker.set_performance_mode(name)
                self.assertEqual(worker.metrics_snapshot()["target_inference_fps"], expected)
                self.assertGreaterEqual(worker.tracker.max_age_seconds, 2.5 / expected)

    def test_static_reference_uses_periodic_fallback_and_motion_restores_profile_rate(self):
        worker = VisionWorker(model_path=None, process_fps=5)
        self.assertEqual(worker._observation_fps(0.0, reference_available=True), 4.0)
        self.assertEqual(worker._observation_fps(0.10, reference_available=True), 5.0)
        # Without a captured reference, keep the normal detector cadence.
        self.assertEqual(worker._observation_fps(None, reference_available=False), 5.0)

    def test_resource_throttle_handles_unavailable_initial_cpu_samples(self):
        worker = VisionWorker(model_path=None, process_fps=5)
        worker.set_resource_snapshot({
            "cpu_process_one_core_percent": None,
            "cpu_system_percent": None,
            "available_memory_gib": None,
        })
        self.assertEqual(worker.metrics_snapshot()["target_inference_fps"], 5)

    def test_balanced_rate_survives_single_cpu_spike_and_throttles_only_sustained_load(self):
        worker = VisionWorker(model_path=None, process_fps=5)
        moderate = {
            "cpu_process_one_core_percent": 94,
            "cpu_system_percent": 40,
            "available_memory_gib": 8,
        }
        worker.set_resource_snapshot(moderate, sampled_at=10.0)
        self.assertEqual(worker.metrics_snapshot()["target_inference_fps"], 5)
        worker.set_resource_snapshot(moderate, sampled_at=12.4)
        self.assertEqual(worker.metrics_snapshot()["target_inference_fps"], 5)
        worker.set_resource_snapshot(moderate, sampled_at=12.6)
        self.assertEqual(worker.metrics_snapshot()["target_inference_fps"], 2.5)

        severe = {**moderate, "cpu_process_one_core_percent": 100}
        worker.set_resource_snapshot(severe, sampled_at=13.0)
        worker.set_resource_snapshot(severe, sampled_at=16.1)
        self.assertEqual(worker.metrics_snapshot()["target_inference_fps"], 2.0)

        normal = {
            "cpu_process_one_core_percent": 20,
            "cpu_system_percent": 30,
            "available_memory_gib": 8,
        }
        worker.set_resource_snapshot(normal, sampled_at=17.0)
        worker.set_resource_snapshot(normal, sampled_at=22.1)
        self.assertEqual(worker.metrics_snapshot()["target_inference_fps"], 2.5)
        worker.set_resource_snapshot(normal, sampled_at=27.2)
        self.assertEqual(worker.metrics_snapshot()["target_inference_fps"], 5)

    def test_generation_discards_old_input_and_result(self):
        worker = VisionWorker(model_path=None, process_fps=20)
        worker.set_generation(4)
        worker.start()
        try:
            frame = np.zeros((40, 40, 3), dtype=np.uint8)
            worker.submit(frame, captured_at=time.monotonic(), sequence=1, generation=3)
            worker.submit(frame, captured_at=time.monotonic(), sequence=2, generation=4)
            result = None
            deadline = time.monotonic() + 1
            while result is None and time.monotonic() < deadline:
                time.sleep(0.005)
                result = worker.get_result()
            self.assertIsNotNone(result)
            self.assertEqual(result.generation, 4)
            self.assertEqual(result.sequence, 2)
            worker.set_generation(5)
            self.assertIsNone(worker.get_result())
        finally:
            worker.stop()

    def test_generation_change_during_inference_cannot_seed_new_tracker(self):
        entered = threading.Event()
        release = threading.Event()

        class PausedDetector:
            calls = 0

            def set_confidence(self, _value):
                pass

            def set_nms_threshold(self, _value):
                pass

            def infer(self, _frame):
                self.calls += 1
                if self.calls == 1:
                    box = [2, 2, 20, 20]
                    entered.set()
                    release.wait(1)
                else:
                    box = [50, 50, 20, 20]
                return {
                    "detections": [{
                        "class": "person", "confidence": 0.9,
                        "box_xywh": box,
                    }],
                    "inference_ms": 1.0,
                }

        worker = VisionWorker(model_path=None, process_fps=20)
        detector = PausedDetector()
        worker.set_generation(1)
        with patch.object(worker, "_make_detector", return_value=detector):
            worker.start()
            try:
                frame = np.zeros((80, 80, 3), dtype=np.uint8)
                worker.submit(frame, sequence=1, generation=1)
                self.assertTrue(entered.wait(1))
                worker.set_generation(2)
                release.set()
                worker.submit(frame, sequence=2, generation=2)

                result = None
                deadline = time.monotonic() + 1.5
                while result is None and time.monotonic() < deadline:
                    time.sleep(0.005)
                    result = worker.get_result()

                self.assertIsNotNone(result)
                self.assertEqual(result.generation, 2)
                self.assertEqual(result.sequence, 2)
                self.assertEqual(len(result.detections), 1)
                self.assertEqual(result.detections[0]["track_id"], 1)
                self.assertEqual(result.detections[0]["persistence"], 1)
            finally:
                release.set()
                worker.stop()

    def test_live_preview_worker_can_skip_duplicate_full_frame_annotation(self):
        class EmptyDetector:
            def set_confidence(self, _value):
                pass

            def set_nms_threshold(self, _value):
                pass

            def infer(self, _frame):
                return {"detections": [], "inference_ms": 1.0}

        worker = VisionWorker(model_path=None, process_fps=20,
                              include_annotated_frame=False)
        with patch.object(worker, "_make_detector", return_value=EmptyDetector()):
            worker.start()
            try:
                frame = np.zeros((40, 60, 3), dtype=np.uint8)
                worker.submit(frame, captured_at=time.monotonic(), sequence=1)
                result = None
                deadline = time.monotonic() + 1
                while result is None and time.monotonic() < deadline:
                    time.sleep(0.005)
                    result = worker.get_result()
                self.assertIsNotNone(result)
                self.assertIsNone(result.annotated_frame)
                self.assertIs(result.source_frame, frame)
                self.assertEqual(result.sequence, 1)
            finally:
                worker.stop()

    def test_scheduled_worker_uses_latest_queued_frame_and_keeps_capture_time(self):
        entered = threading.Event()
        release = threading.Event()

        class FirstInferencePause:
            def __init__(self):
                self.calls = 0

            def set_confidence(self, _value):
                pass

            def set_nms_threshold(self, _value):
                pass

            def infer(self, _frame):
                self.calls += 1
                if self.calls == 1:
                    entered.set()
                    release.wait(1)
                return {
                    "detections": [], "inference_ms": 4.0,
                    "preprocessing_ms": 0.8, "onnx_ms": 2.6,
                    "postprocessing_ms": 0.4, "nms_ms": 0.02,
                }

        worker = VisionWorker(model_path=None, process_fps=2)
        fake_detector = FirstInferencePause()
        with patch.object(worker, "_make_detector", return_value=fake_detector):
            worker.start()
            try:
                frame = np.zeros((48, 64, 3), dtype=np.uint8)
                worker.submit(frame, captured_at=time.monotonic(), sequence=1,
                              captured_wall_time=1_700_000_000.125)
                self.assertTrue(entered.wait(1))
                for sequence in range(2, 11):
                    worker.submit(frame, captured_at=time.monotonic(), sequence=sequence,
                                  captured_wall_time=1_700_000_000.0 + sequence)
                release.set()

                first = None
                deadline = time.monotonic() + 1
                while first is None and time.monotonic() < deadline:
                    time.sleep(0.005)
                    first = worker.get_result()
                self.assertIsNotNone(first)
                self.assertEqual(first.sequence, 1)

                newest = None
                deadline = time.monotonic() + 1.5
                while newest is None and time.monotonic() < deadline:
                    time.sleep(0.005)
                    newest = worker.get_result()
                self.assertIsNotNone(newest)
                self.assertEqual(newest.sequence, 10)
                self.assertEqual(newest.captured_wall_time, 1_700_000_010.0)
                self.assertLess(time.monotonic() - newest.captured_at, 0.75)
                self.assertEqual(newest.onnx_ms, 2.6)
                self.assertEqual(worker.metrics_snapshot()["preprocessing_ms"], 0.8)
            finally:
                release.set()
                worker.stop()

    def test_event_inference_reuses_serialized_live_detector_without_tracking(self):
        detector_threads = []

        class EventDetector:
            def set_confidence(self, _value):
                pass

            def set_nms_threshold(self, _value):
                pass

            def infer(self, _frame):
                detector_threads.append(threading.current_thread().name)
                return {
                    "detections": [{"class": "bottle", "confidence": 0.8,
                                    "box_xywh": [10, 10, 30, 40]}],
                    "inference_ms": 5.0,
                    "model": "test NanoDet",
                }

        worker = VisionWorker(model_path=None, process_fps=2)
        frame = np.zeros((64, 80, 3), dtype=np.uint8)
        with patch.object(worker, "_make_detector", return_value=EventDetector()):
            worker.start()
            try:
                result = worker.analyze_event_frame(frame, timeout=2)
                self.assertEqual(len(detector_threads), 1)
                self.assertEqual(detector_threads[0], "SentinelScanVision")
                self.assertEqual(result["model"], "test NanoDet")
                self.assertEqual(result["detections"][0]["class"], "bottle")
                self.assertNotIn("track_id", result["detections"][0])
                self.assertFalse(np.array_equal(result["annotated_frame"], frame))
                self.assertTrue(np.array_equal(frame, np.zeros_like(frame)))
            finally:
                worker.stop()

    def test_inference_schedule_uses_start_to_start_deadlines(self):
        class MeasuredDetector:
            def set_confidence(self, _value):
                pass

            def set_nms_threshold(self, _value):
                pass

            def infer(self, _frame):
                time.sleep(0.04)
                return {"detections": [], "inference_ms": 40.0}

        worker = VisionWorker(model_path=None, process_fps=5)
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        stop = threading.Event()
        with patch.object(worker, "_make_detector", return_value=MeasuredDetector()):
            worker.start()
            try:
                deadline = time.monotonic() + 1.4
                sequence = 0
                while time.monotonic() < deadline:
                    sequence += 1
                    worker.submit(frame, captured_at=time.monotonic(), sequence=sequence)
                    stop.wait(1 / 30)
                metrics = worker.metrics_snapshot()
                self.assertGreater(metrics["inference_fps"], 4.0)
            finally:
                stop.set()
                worker.stop()

    def test_scheduled_worker_measures_2_5_and_8_fps_profiles(self):
        class FastDetector:
            def set_confidence(self, _value):
                pass

            def set_nms_threshold(self, _value):
                pass

            def infer(self, _frame):
                time.sleep(0.01)
                return {"detections": [], "inference_ms": 10.0}

        for target in (2, 5, 8):
            worker = VisionWorker(model_path=None, process_fps=target)
            frame = np.zeros((48, 64, 3), dtype=np.uint8)
            stopped = threading.Event()
            with self.subTest(target_fps=target), patch.object(
                    worker, "_make_detector", return_value=FastDetector()):
                worker.start()
                try:
                    deadline = time.monotonic() + 1.8
                    sequence = 0
                    while time.monotonic() < deadline:
                        sequence += 1
                        worker.submit(frame, captured_at=time.monotonic(), sequence=sequence)
                        stopped.wait(1 / 30)
                    measured = worker.metrics_snapshot()["inference_fps"]
                    self.assertGreaterEqual(measured, target * 0.65, (target, measured))
                finally:
                    stopped.set()
                    worker.stop()

    def test_stop_timeout_does_not_allow_duplicate_worker(self):
        entered = threading.Event()

        def slow_change(_reference, _frame):
            entered.set()
            time.sleep(0.12)
            return 0.0

        worker = VisionWorker(model_path=None, process_fps=10)
        with patch.object(vision_worker, "visual_change_ratio", side_effect=slow_change):
            worker.start()
            worker.submit(np.zeros((40, 40, 3), dtype=np.uint8))
            self.assertTrue(entered.wait(1))
            worker.stop(timeout=0.001)
            self.assertTrue(worker._thread.is_alive())
            worker.start()
            active = [t for t in threading.enumerate() if t.name == "SentinelScanVision"]
            self.assertEqual(len(active), 1)
            active[0].join(timeout=1)
            worker.stop()

    def test_worker_annotations_do_not_mutate_source(self):
        source = np.zeros((80, 100, 3), dtype=np.uint8)
        original = source.copy()
        annotated = source.copy()
        VisionWorker._draw_detections(annotated, ({
            "class": "person", "confidence": 0.91, "box_xywh": [10, 12, 40, 50],
        },))
        self.assertTrue(np.array_equal(source, original))
        self.assertGreater(int(annotated.sum()), 0)

    def test_overlapping_object_labels_are_stacked_instead_of_obscuring_each_other(self):
        frame = np.zeros((180, 260, 3), dtype=np.uint8)
        detections = (
            {"class": "person", "confidence": 0.7, "track_id": 1,
             "status": "tracked", "box_xywh": [40, 70, 140, 100]},
            {"class": "bottle", "confidence": 0.6, "track_id": 2,
             "status": "candidate", "box_xywh": [90, 72, 80, 90]},
        )
        with patch.object(cv2, "putText", wraps=cv2.putText) as put_text:
            VisionWorker._draw_detections(frame, detections)
        label_y_positions = [call.args[2][1] for call in put_text.call_args_list]
        self.assertEqual(len(label_y_positions), 2)
        self.assertNotEqual(label_y_positions[0], label_y_positions[1])
        rendered_labels = {call.args[1] for call in put_text.call_args_list}
        self.assertTrue(any("person" in label and "#1" in label for label in rendered_labels))
        self.assertTrue(any("bottle" in label and "#2" in label for label in rendered_labels))

    def test_detection_label_is_medium_sized_and_kept_inside_right_frame_edge(self):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        detection = {
            "class": "person", "confidence": 0.91, "track_id": 27,
            "status": "tracked", "box_xywh": [620, 80, 20, 200],
        }
        with patch.object(cv2, "putText", wraps=cv2.putText) as put_text:
            VisionWorker._draw_detections(frame, (detection,))

        self.assertEqual(put_text.call_count, 1)
        self.assertGreaterEqual(put_text.call_args.args[2][0], 0)
        self.assertLess(put_text.call_args.args[2][0], frame.shape[1])
        self.assertGreaterEqual(put_text.call_args.args[4], 0.42)
        self.assertLessEqual(put_text.call_args.args[4], 0.46)

    def test_label_size_scales_consistently_between_normal_and_expanded_widths(self):
        scales = []
        for width in (640, 1280):
            frame = np.zeros((360, width, 3), dtype=np.uint8)
            detection = {"class": "person", "confidence": 0.8,
                         "track_id": 2, "box_xywh": [20, 40, 100, 220]}
            with patch.object(cv2, "putText", wraps=cv2.putText) as put_text:
                VisionWorker._draw_detections(frame, (detection,))
            scales.append(put_text.call_args.args[4])
        self.assertGreater(scales[1], scales[0])
        self.assertLessEqual(scales[1], 0.65)

    def test_compact_label_metadata_stays_inside_a_small_preview(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        detection = {
            "class": "refrigerator", "confidence": 0.78, "track_id": 18,
            "status": "tracked", "predicted": True,
            "observation_age_seconds": 0.42, "box_xywh": [0, 0, 65, 100],
        }
        with patch.object(cv2, "putText", wraps=cv2.putText) as put_text:
            VisionWorker._draw_detections(frame, (detection,))
        self.assertGreaterEqual(put_text.call_count, 2)
        for call in put_text.call_args_list:
            _text_size, baseline = cv2.getTextSize(
                call.args[1], call.args[3], call.args[4], call.args[6]
            )
            x, y = call.args[2]
            self.assertLessEqual(x + _text_size[0], frame.shape[1])
            self.assertLessEqual(y + baseline, frame.shape[0])

    def test_predicted_label_shows_track_and_observation_age(self):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        detection = {
            "class": "bottle", "confidence": 0.83, "track_id": 12,
            "status": "tracked", "predicted": True,
            "observation_age_seconds": 0.24,
            "box_xywh": [40, 30, 100, 200],
        }
        with patch.object(cv2, "putText", wraps=cv2.putText) as put_text:
            VisionWorker._draw_detections(frame, (detection,))
        label = " ".join(call.args[1] for call in put_text.call_args_list)
        self.assertIn("PRED", label)
        self.assertIn("bottle", label)
        self.assertIn("83%", label)
        self.assertIn("#12", label)
        self.assertIn("240ms", label)

    def test_label_moves_below_a_box_that_touches_the_top_edge(self):
        frame = np.zeros((160, 240, 3), dtype=np.uint8)
        detection = {"class": "person", "confidence": 0.8,
                     "box_xywh": [20, 0, 80, 40]}
        with patch.object(cv2, "rectangle", wraps=cv2.rectangle) as rectangle:
            VisionWorker._draw_detections(frame, (detection,))
        label_top_left = rectangle.call_args_list[1].args[1]
        self.assertGreaterEqual(label_top_left[1], 40)
        self.assertLess(rectangle.call_args_list[1].args[2][1], frame.shape[0])

    @unittest.skipUnless(OBJECT_DETECTOR_MODEL.is_file(), "selected model unavailable")
    def test_nanodet_class_index_39_maps_to_bottle(self):
        detector = NanoDetOnnxDetector(OBJECT_DETECTOR_MODEL)
        score_outputs = [np.zeros((1, size, 80), dtype=np.float32)
                         for size in (2704, 676, 169)]
        score_outputs[0][0, 0, 39] = 0.9
        box_outputs = [np.zeros((1, size, 32), dtype=np.float32)
                       for size in (2704, 676, 169)]
        detections = detector._postprocess(
            score_outputs + box_outputs, scale=1.0, source_shape=(416, 416)
        )
        self.assertEqual([item["class"] for item in detections], ["bottle"])

    @unittest.skipUnless(OBJECT_DETECTOR_MODEL.is_file() and BOTTLE_SCENE.is_file(),
                         "selected model or archived bottle scene unavailable")
    def test_low_score_person_prediction_on_bottle_crop_stays_filtered(self):
        scene = cv2.imread(str(BOTTLE_SCENE))
        bottle_crop = scene[160:479, 95:230]
        detector = NanoDetOnnxDetector(OBJECT_DETECTOR_MODEL, confidence=0.4)
        raw = detector.infer(bottle_crop)["detections"]
        person_scores = [item["confidence"] for item in raw if item["class"] == "person"]
        self.assertTrue(person_scores, raw)
        self.assertLess(max(person_scores), 0.55)
        accepted = VisionWorker._filter_detections(
            raw, bottle_crop.shape, default_confidence=0.4,
            class_thresholds=default_settings()["class_confidence_thresholds"],
        )
        self.assertFalse(any(item["class"] == "person" for item in accepted), accepted)

    @unittest.skipUnless(YOLOX_MODEL.is_file(), "YOLOX model unavailable")
    def test_multiclass_nms_maps_subset_indices_to_global_candidates(self):
        detector = YoloXOnnxDetector(YOLOX_MODEL)
        output = np.zeros((1, 8400, 85), dtype=np.float32)
        output[0, 0, 4] = 0.95
        output[0, 0, 5] = 0.95
        output[0, 1, 4] = 0.90
        output[0, 1, 6] = 0.90
        detections = detector._postprocess(output)
        self.assertEqual({int(item[5]) for item in detections}, {0, 1})

    @unittest.skipUnless(YOLOX_MODEL.is_file(), "YOLOX model unavailable")
    def test_nms_removes_same_class_duplicate_but_keeps_overlapping_other_class(self):
        detector = YoloXOnnxDetector(YOLOX_MODEL, confidence=0.4, nms_threshold=0.5)
        output = np.zeros((1, 8400, 85), dtype=np.float32)
        # These three cells decode to the same 16x16 source box. The first two
        # are duplicate persons; the third is a distinct class and must survive
        # class-aware NMS.
        output[0, 0, :4] = [1.0, 0.0, np.log(2.0), np.log(2.0)]
        output[0, 1, :4] = [0.0, 0.0, np.log(2.0), np.log(2.0)]
        output[0, 2, :4] = [-1.0, 0.0, np.log(2.0), np.log(2.0)]
        output[0, 0, 4:6] = [0.95, 0.95]
        output[0, 1, 4:6] = [0.90, 0.90]
        output[0, 2, 4] = 0.9
        output[0, 2, 6] = 0.9

        detections = detector._postprocess(output)

        self.assertEqual(sorted(int(item[5]) for item in detections), [0, 1])

    def test_background_change_analysis_uses_latest_frame(self):
        worker = VisionWorker(model_path=None, process_fps=10)
        reference = np.zeros((80, 100, 3), dtype=np.uint8)
        worker.set_reference(reference)
        worker.start()
        try:
            changed = reference.copy()
            changed[:, 50:] = 255
            worker.submit(changed)
            result = None
            deadline = time.monotonic() + 2
            while result is None and time.monotonic() < deadline:
                time.sleep(0.01)
                result = worker.get_result()
            self.assertIsNotNone(result)
            self.assertGreater(result.change_ratio, VISUAL_CHANGE_THRESHOLD)
            self.assertGreaterEqual(result.processing_ms, 0)
        finally:
            worker.stop()

    @unittest.skipUnless(OBJECT_DETECTOR_MODEL.is_file(), "selected model unavailable")
    def test_selected_nanodet_cpu_model_smoke_with_local_input(self):
        image = (cv2.imread(str(REFERENCE_IMAGE_FILE)) if REFERENCE_IMAGE_FILE.is_file()
                 else np.zeros((480, 640, 3), dtype=np.uint8))
        detector = NanoDetOnnxDetector(OBJECT_DETECTOR_MODEL)
        result = detector.infer(image)
        self.assertEqual(result["runtime"], "ONNX Runtime CPUExecutionProvider")
        self.assertGreater(result["inference_ms"], 0)
        for key in ("preprocessing_ms", "onnx_ms", "postprocessing_ms", "nms_ms"):
            self.assertGreaterEqual(result[key], 0.0)
        self.assertGreaterEqual(result["postprocessing_ms"], result["nms_ms"])
        self.assertTrue(all(0 <= item["confidence"] <= 1 for item in result["detections"]))
        self.assertEqual(detector.session.get_inputs()[0].shape, [1, 3, 416, 416])

    @unittest.skipUnless(OBJECT_DETECTOR_MODEL.is_file() and REFERENCE_IMAGE_FILE.is_file(),
                         "selected model or known-positive reference unavailable")
    def test_default_person_floor_does_not_suppress_known_reference_person(self):
        frame = cv2.imread(str(REFERENCE_IMAGE_FILE))
        detector = NanoDetOnnxDetector(OBJECT_DETECTOR_MODEL, confidence=0.4)
        raw = detector.infer(frame)["detections"]
        self.assertTrue(any(item["class"] == "person" and item["confidence"] >= 0.55
                            for item in raw), raw)
        accepted = VisionWorker._filter_detections(
            raw, frame.shape, default_confidence=0.4,
            class_thresholds=default_settings()["class_confidence_thresholds"],
        )
        self.assertTrue(any(item["class"] == "person" for item in accepted), accepted)


if __name__ == "__main__":
    unittest.main()
