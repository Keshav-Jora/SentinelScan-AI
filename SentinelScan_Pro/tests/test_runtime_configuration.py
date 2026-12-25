import tempfile
import unittest
from pathlib import Path

from config import COLORS
from detection_tracker import DetectionTracker, box_iou
from radar import RadarDisplay
from settings_manager import SettingsStore, default_settings, validate_settings
from telemetry_status import TelemetryStatus


class SettingsStoreTests(unittest.TestCase):
    def test_round_trip_and_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            store = SettingsStore(Path(directory) / "settings.json")
            defaults = store.load()
            self.assertEqual(defaults["serial_port"], "AUTO")
            saved = store.save({**defaults, "serial_port": "com7", "camera_index": "2"})
            loaded = store.load()
            self.assertEqual(saved, loaded)
            self.assertEqual(loaded["serial_port"], "COM7")
            self.assertEqual(loaded["camera_index"], 2)

    def test_default_person_floor_preserves_bundled_reference_detection(self):
        self.assertEqual(default_settings()["class_confidence_thresholds"], {"person": 0.55})

    def test_old_light_mode_migrates_and_class_floors_are_canonicalized(self):
        settings = validate_settings({**default_settings(), "performance_mode": "Light",
                                      "class_confidence_thresholds": "Person:0.7"})
        self.assertEqual(settings["performance_mode"], "Low Resource")
        self.assertEqual(settings["class_confidence_thresholds"], {"person": 0.7})

    def test_rejects_invalid_values(self):
        for key, value in (("serial_port", "bad port"), ("baud_rate", 123),
                           ("confidence", 1.2), ("camera_resolution", "1x1"),
                           ("allowed_classes", "not-a-coco-class"), ("event_page_limit", 1000),
                           ("class_confidence_thresholds", "person:1.5"),
                           ("performance_mode", "Turbo")):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    validate_settings({**default_settings(), key: value})


class TelemetryStatusTests(unittest.TestCase):
    def test_connect_await_receive_stale_disconnect(self):
        status = TelemetryStatus(stale_after=1.0)
        self.assertEqual(status.state(now=10), status.DISCONNECTED)
        status.begin_connect()
        self.assertEqual(status.state(now=10), status.CONNECTING)
        status.connected()
        self.assertEqual(status.state(now=10), status.AWAITING)
        status.mark_valid("ANGLE", now=10)
        self.assertEqual(status.state(now=10.5), status.RECEIVING)
        self.assertEqual(status.state(now=11.1), status.STALE)
        status.disconnect()
        self.assertEqual(status.state(now=11.1), status.DISCONNECTED)


class DetectionTrackerTests(unittest.TestCase):
    def test_persistence_marks_track_without_claiming_class_confirmation(self):
        tracker = DetectionTracker(iou_threshold=0.3)
        box = {"class": "person", "box_xywh": (10, 10, 40, 60), "confidence": 0.8}
        first = tracker.update([box], 1.0)[0]
        second = tracker.update([{**box, "box_xywh": (12, 10, 40, 60)}], 1.5)[0]
        third = tracker.update([{**box, "box_xywh": (13, 10, 40, 60)}], 2.0)[0]
        self.assertEqual(first["status"], "candidate")
        self.assertEqual(second["status"], "candidate")
        self.assertEqual(third["status"], "tracked")
        self.assertTrue(third["newly_tracked"])
        self.assertEqual(first["track_id"], third["track_id"])

    def test_class_change_or_lost_track_does_not_confirm(self):
        tracker = DetectionTracker()
        one = tracker.update([{"class": "person", "box_xywh": (0, 0, 10, 10)}], 1)[0]
        different = tracker.update([{"class": "car", "box_xywh": (0, 0, 10, 10)}], 1.2)[0]
        self.assertNotEqual(one["track_id"], different["track_id"])
        self.assertEqual(different["status"], "candidate")

    def test_missing_inference_breaks_consecutive_confirmation(self):
        tracker = DetectionTracker()
        person = {"class": "person", "box_xywh": (0, 0, 10, 10)}
        first = tracker.update([person], 1.0)[0]
        tracker.update([], 1.2)
        after_gap = tracker.update([person], 1.4)[0]
        self.assertEqual(first["track_id"], after_gap["track_id"])
        self.assertEqual(after_gap["persistence"], 1)
        self.assertEqual(after_gap["status"], "candidate")
        self.assertFalse(after_gap["newly_tracked"])

    def test_tracker_assigns_overlapping_objects_by_global_iou_order(self):
        tracker = DetectionTracker(iou_threshold=0.1)
        first = tracker.update([
            {"class": "person", "box_xywh": (0, 0, 10, 10)},
            {"class": "person", "box_xywh": (5, 0, 10, 10)},
        ], 1.0)
        left_id, right_id = (item["track_id"] for item in first)

        # Detection order is intentionally adversarial for a one-pass greedy
        # matcher: the first box can overlap both old tracks, while the second
        # is a strong match only for the left one.
        updated = tracker.update([
            {"class": "person", "box_xywh": (2, 0, 10, 10)},
            {"class": "person", "box_xywh": (-1, 0, 10, 10)},
        ], 1.2)
        self.assertEqual(updated[0]["track_id"], right_id)
        self.assertEqual(updated[1]["track_id"], left_id)

    def test_iou_handles_bad_boxes(self):
        self.assertGreater(box_iou((0, 0, 10, 10), (5, 5, 10, 10)), 0)
        self.assertEqual(box_iou((0, 0, 0, 0), (1, 1, 2, 2)), 0)


class RadarCoordinateTests(unittest.TestCase):
    def test_polar_to_normalized_xy(self):
        self.assertEqual(RadarDisplay.measurement_to_xy(0, 50, 100), (0.0, 0.5))
        x, y = RadarDisplay.measurement_to_xy(90, 100, 200)
        self.assertAlmostEqual(x, 0.5)
        self.assertAlmostEqual(y, 0.0, places=10)
        x, y = RadarDisplay.measurement_to_xy(180, 50, 100)
        self.assertAlmostEqual(x, 0.0, places=10)
        self.assertAlmostEqual(y, -0.5)

    def test_radar_rejects_invalid_coordinates(self):
        for args in ((-1, 10, 100), (90, 101, 100), (90, float("nan"), 100)):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    RadarDisplay.measurement_to_xy(*args)

    def test_confirmed_hardware_marker_is_red_and_demo_marker_stays_visible(self):
        self.assertEqual(RadarDisplay.marker_color(20, confirmed=True), COLORS["red"])
        self.assertEqual(RadarDisplay.marker_color(20, simulated=True), COLORS["amber"])
        self.assertEqual(RadarDisplay.marker_color(20, stale=True), COLORS["muted"])
        self.assertEqual(RadarDisplay.marker_color(50), COLORS["cyan"])
        self.assertFalse(RadarDisplay.measurement_is_stale(0, 100, simulated=True))
        self.assertTrue(RadarDisplay.measurement_is_stale(0, 100, simulated=False))


if __name__ == "__main__":
    unittest.main()
