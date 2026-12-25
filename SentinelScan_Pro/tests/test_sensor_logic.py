import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))

from config import (BASELINE_MIN_SAMPLES, BASELINE_TOLERANCE_CM, COLORS, DETECTION_DISTANCE_CM,
                    FUSION_WINDOW_SECONDS, RESET_DISTANCE_CM, VISUAL_CHANGE_THRESHOLD)
from sensor_logic import (UltrasonicBaseline, classify_fusion, observations_within_window,
                          parse_serial_message, visual_change_ratio, DemoDetectionTracker,
                          HardwareEventTracker, FusionEventGate)
from radar import RadarDisplay


class SerialParsingTests(unittest.TestCase):
    def test_valid_messages(self):
        self.assertEqual(parse_serial_message("ANGLE:20"), ("ANGLE", 20))
        self.assertEqual(parse_serial_message("DISTANCE:42.5"), ("DISTANCE", 42.5))

    def test_invalid_angle_and_distance_values(self):
        for message in ("ANGLE:NaN", "ANGLE:inf", "ANGLE:-inf", "ANGLE:20.5", "ANGLE:19", "ANGLE:161", "ANGLE:nope",
                        "DISTANCE:NaN", "DISTANCE:inf", "DISTANCE:-inf", "DISTANCE:0", "DISTANCE:-1",
                        "DISTANCE:400.1", "DISTANCE:bad", "ANGLE:", "DISTANCE:", "unknown"):
            with self.subTest(message=message):
                self.assertIsNone(parse_serial_message(message))


class BaselineTests(unittest.TestCase):
    def test_collect_save_reload_and_compare(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.json"
            baseline = UltrasonicBaseline(path=path, min_samples=3, tolerance_cm=5)
            self.assertTrue(baseline.add(20, 100))
            self.assertTrue(baseline.add(20, 102))
            self.assertTrue(baseline.add(20, 101))
            self.assertFalse(baseline.add(20, 0))
            self.assertEqual(baseline.save(), 1)
            restored = UltrasonicBaseline(path=path, min_samples=3, tolerance_cm=5)
            self.assertEqual(restored.values[20]["samples"], 3)
            self.assertFalse(restored.compare(20, 105))
            self.assertTrue(restored.compare(20, 108))
            self.assertIsNone(restored.compare(25, 108))
            self.assertTrue(path.exists())

    def test_missing_or_corrupt_baseline_is_unavailable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing.json"
            baseline = UltrasonicBaseline(path=path)
            self.assertFalse(baseline.load())
            path.write_text("not-json", encoding="utf-8")
            self.assertFalse(baseline.load())
            self.assertEqual(baseline.values, {})


class VisualComparisonTests(unittest.TestCase):
    def test_identical_and_changed_generated_images(self):
        reference = np.zeros((120, 160, 3), dtype=np.uint8)
        unchanged = reference.copy()
        changed = reference.copy()
        cv2.rectangle(changed, (20, 20), (120, 100), (255, 255, 255), -1)
        self.assertEqual(visual_change_ratio(reference, unchanged), 0.0)
        ratio = visual_change_ratio(reference, changed)
        self.assertGreater(ratio, VISUAL_CHANGE_THRESHOLD)

    def test_missing_and_mismatched_images_are_unavailable(self):
        image = np.zeros((20, 20, 3), dtype=np.uint8)
        self.assertIsNone(visual_change_ratio(None, image))
        self.assertIsNone(visual_change_ratio(image, np.zeros((10, 20, 3), dtype=np.uint8)))

    def test_illumination_noise_and_small_camera_vibration_do_not_trigger(self):
        rng = np.random.default_rng(7)
        reference = np.full((240, 320, 3), 100, dtype=np.uint8)
        cv2.rectangle(reference, (20, 30), (90, 130), (45, 45, 45), -1)
        cv2.circle(reference, (220, 100), 35, (170, 170, 170), -1)
        texture = rng.integers(-4, 5, reference.shape[:2], dtype=np.int16)
        reference = np.clip(reference.astype(np.int16) + texture[:, :, None], 0, 255).astype(np.uint8)

        exposure = np.clip(reference.astype(np.int16) + 25, 0, 255).astype(np.uint8)
        sensor_noise = np.clip(
            reference.astype(np.int16) + rng.integers(-7, 8, reference.shape, dtype=np.int16),
            0, 255,
        ).astype(np.uint8)
        shifted = cv2.warpAffine(
            reference, np.float32([[1, 0, 3], [0, 1, -2]]), (320, 240),
            borderMode=cv2.BORDER_REFLECT101,
        )

        x, y = np.meshgrid(np.arange(320), np.arange(240))
        shadow_mask = np.exp(-(((x - 165) / 85) ** 2 + ((y - 130) / 55) ** 2) * 2)
        shadow = np.clip(
            reference.astype(np.float32) * (1 - 0.35 * shadow_mask[:, :, None]),
            0, 255,
        ).astype(np.uint8)

        for name, frame in (("exposure", exposure), ("noise", sensor_noise),
                            ("shadow", shadow), ("small translation", shifted)):
            with self.subTest(name=name):
                self.assertLess(visual_change_ratio(reference, frame), VISUAL_CHANGE_THRESHOLD)

    def test_structural_scene_change_remains_detectable(self):
        reference = np.zeros((120, 160, 3), dtype=np.uint8)
        changed = reference.copy()
        cv2.rectangle(changed, (20, 20), (120, 100), (255, 255, 255), -1)

        self.assertGreater(visual_change_ratio(reference, changed), VISUAL_CHANGE_THRESHOLD)


class FusionTests(unittest.TestCase):
    def test_fusion_event_gate_deduplicates_persistent_state_and_cools_down(self):
        gate = FusionEventGate(cooldown_seconds=5)
        self.assertTrue(gate.should_emit("CAMERA-ONLY OBSERVATION", 10))
        self.assertFalse(gate.should_emit("CAMERA-ONLY OBSERVATION", 12))
        gate.should_emit(None, 13)
        self.assertFalse(gate.should_emit("CAMERA-ONLY OBSERVATION", 14))
        gate.should_emit(None, 15)
        self.assertTrue(gate.should_emit("CAMERA-ONLY OBSERVATION", 16))

    def test_all_fusion_combinations(self):
        cases = {
            (True, True): "OBSERVATIONS OUTSIDE TIME WINDOW",
            (True, False): "SENSOR DISAGREEMENT",
            (False, True): "SENSOR DISAGREEMENT",
            (False, False): "NO CHANGE OBSERVED",
        }
        for observations, expected in cases.items():
            with self.subTest(observations=observations):
                self.assertEqual(classify_fusion(*observations), expected)
        self.assertEqual(classify_fusion(True, None), "ULTRASONIC-ONLY OBSERVATION")
        self.assertEqual(classify_fusion(None, True), "CAMERA-ONLY OBSERVATION")
        self.assertEqual(classify_fusion(False, None), "INSUFFICIENT EVIDENCE")

    def test_relationship_labels_require_explicit_association(self):
        self.assertEqual(
            classify_fusion(True, True, observations_coincident=True),
            "TEMPORAL COINCIDENCE · UNVERIFIED",
        )
        self.assertEqual(
            classify_fusion(True, True, observations_coincident=True, association_verified=True),
            "CORRELATED OBSERVATIONS",
        )
        self.assertEqual(
            classify_fusion(True, True, observations_coincident=False, association_verified=True),
            "OBSERVATIONS OUTSIDE TIME WINDOW",
        )

    def test_fusion_window(self):
        self.assertTrue(observations_within_window(1.0, 3.9, 3.0))
        self.assertFalse(observations_within_window(1.0, 4.1, 3.0))
        self.assertFalse(observations_within_window(None, 2.0, FUSION_WINDOW_SECONDS))


class ConfigurationTests(unittest.TestCase):
    def test_safe_defaults_exist(self):
        self.assertGreaterEqual(BASELINE_MIN_SAMPLES, 2)
        self.assertGreater(BASELINE_TOLERANCE_CM, 0)
        self.assertGreater(VISUAL_CHANGE_THRESHOLD, 0)
        self.assertGreater(FUSION_WINDOW_SECONDS, 0)

    def test_dark_dashboard_palette(self):
        expected = {
            "background": "#090D12", "sidebar": "#0D1319", "panel": "#111A22",
            "panel_alt": "#18232C", "blue": "#3B82F6", "cyan": "#22D3EE",
            "violet": "#8B5CF6",
            "text": "#E7F0F3", "muted": "#91A1AA", "border": "#26343D",
            "green": "#18C37E", "amber": "#F2B84B", "red": "#F05B68",
        }
        for key, value in expected.items():
            with self.subTest(key=key):
                self.assertEqual(COLORS[key], value)


class DemoDetectionTests(unittest.TestCase):
    def test_requires_three_consecutive_readings_and_uses_hysteresis_reset(self):
        tracker = DemoDetectionTracker()
        close = DETECTION_DISTANCE_CM - 1
        self.assertIsNone(tracker.process(close))
        self.assertIsNone(tracker.process(close))
        self.assertIsNone(tracker.process(DETECTION_DISTANCE_CM))
        self.assertEqual(tracker.close_readings, 0)
        self.assertIsNone(tracker.process(close))
        self.assertIsNone(tracker.process(close))
        self.assertEqual(tracker.process(close), "DETECTED")
        self.assertIsNone(tracker.process(DETECTION_DISTANCE_CM))
        self.assertTrue(tracker.alert_active)
        self.assertEqual(tracker.process(RESET_DISTANCE_CM), "RESET")
        self.assertFalse(tracker.alert_active)


class HardwareEventTests(unittest.TestCase):
    def test_duplicate_detection_lines_count_once_until_reset(self):
        tracker = HardwareEventTracker()
        self.assertEqual(tracker.process("EVENT:DETECTED"), "DETECTED")
        self.assertIsNone(tracker.process("EVENT:DETECTED"))
        self.assertEqual(tracker.process("SYSTEM:RESET"), "RESET")
        self.assertEqual(tracker.process("EVENT:DETECTED"), "DETECTED")

    def test_invalid_reading_breaks_demo_confirmation(self):
        tracker = DemoDetectionTracker()
        close = DETECTION_DISTANCE_CM - 1
        tracker.process(close)
        self.assertIsNone(tracker.process(float("nan")))
        self.assertIsNone(tracker.process(close))
        self.assertIsNone(tracker.process(close))
        self.assertEqual(tracker.process(close), "DETECTED")


class RadarAnimationTests(unittest.TestCase):
    def test_sweep_interpolates_only_between_measured_angles(self):
        radar = RadarDisplay.__new__(RadarDisplay)
        radar._tween_start = 20.0
        radar._tween_target = 40.0
        radar._tween_started = 10.0
        middle = radar._interpolated_angle(10.07)
        end = radar._interpolated_angle(10.14)
        self.assertGreater(middle, 20.0)
        self.assertLess(middle, 40.0)
        self.assertAlmostEqual(end, 40.0)

    def test_measurement_keeps_exact_servo_angle_and_centimetre_radius(self):
        from collections import deque

        radar = RadarDisplay.__new__(RadarDisplay)
        radar.angle_deg = 90.0
        radar.scan_direction = 0
        radar._has_angle_observation = False
        radar.max_range_cm = 400.0
        radar.distance_cm = None
        radar.last_measurement_at = None
        radar._history = deque(maxlen=RadarDisplay.MAX_TRAIL_POINTS)
        radar._tween_start = radar._tween_target = 90.0
        radar._tween_started = 5.0
        radar._dirty = False

        self.assertTrue(radar.add_measurement(180, 300, timestamp=5.1))

        self.assertEqual(radar.angle_deg, 180.0)
        self.assertEqual(radar.distance_cm, 300.0)
        self.assertEqual(radar._history[-1][:2], (180.0, 300.0))
        self.assertEqual(radar.last_measurement_at, 5.1)
        self.assertTrue(radar._dirty)

    def test_measurement_rejects_nonfinite_timestamp(self):
        from collections import deque

        radar = RadarDisplay.__new__(RadarDisplay)
        radar.angle_deg = 90.0
        radar._has_angle_observation = False
        radar._tween_start = radar._tween_target = 90.0
        radar._tween_started = 1.0
        radar.max_range_cm = 400.0
        radar._history = deque(maxlen=RadarDisplay.MAX_TRAIL_POINTS)
        radar._dirty = False

        self.assertFalse(radar.add_measurement(90, 50, timestamp=float("nan")))
        self.assertEqual(len(radar._history), 0)

    def test_animation_schedules_canvas_redraw_without_synchronous_draw(self):
        class Artist:
            def set_data(self, *_args): pass
            def set_offsets(self, *_args): pass
            def set_facecolors(self, *_args): pass
            def set_sizes(self, *_args): pass
            def set_edgecolors(self, *_args): pass

        class Label:
            def set_visible(self, *_args): pass

        radar = RadarDisplay.__new__(RadarDisplay)
        radar._tween_start = radar._tween_target = 90.0
        radar._tween_started = 0.0
        radar.display_angle = 90.0
        radar.display_paused = False
        radar.max_range_cm = 400.0
        radar._history = __import__("collections").deque(maxlen=4)
        radar._detection_started = None
        radar._detection_simulated = False
        radar._pulse_active = False
        radar._dirty = True
        radar._last_drawn = 0.0
        radar.sweep_line = Artist()
        radar.history_artist = Artist()
        radar.current_artist = Artist()
        radar.no_data_label = Label()
        radar.canvas = Mock()

        radar.animate(timestamp=10.0)

        radar.canvas.draw_idle.assert_called_once_with()
        radar.canvas.draw.assert_not_called()

    def test_scan_direction_requires_two_angle_observations(self):
        radar = RadarDisplay.__new__(RadarDisplay)
        radar.angle_deg = 90.0
        radar.scan_direction = 0
        radar._has_angle_observation = False
        radar._tween_start = radar._tween_target = 90.0
        radar._tween_started = 0.0
        radar._dirty = False

        radar.set_angle(80, timestamp=1.0)
        self.assertEqual(radar.scan_direction, 0)
        radar.set_angle(70, timestamp=1.1)
        self.assertEqual(radar.scan_direction, -1)
        radar.set_angle(75, timestamp=1.2)
        self.assertEqual(radar.scan_direction, 1)

    def test_paused_display_skips_animation_and_resumes(self):
        radar = RadarDisplay.__new__(RadarDisplay)
        radar.display_paused = False
        radar._dirty = False
        radar.sweep_line = Mock()
        radar.canvas = Mock()

        self.assertTrue(radar.set_display_paused(True))
        self.assertFalse(radar.animate(timestamp=1.0))
        radar.sweep_line.set_data.assert_not_called()
        radar.canvas.draw_idle.assert_not_called()
        self.assertTrue(radar.set_display_paused(False))
        self.assertTrue(radar._dirty)

    def test_clear_history_clears_only_plotted_sensor_points(self):
        from collections import deque

        radar = RadarDisplay.__new__(RadarDisplay)
        radar._history = deque([(90.0, 30.0, 1.0, False)])
        radar.history_artist = Mock()
        radar.current_artist = Mock()
        radar.no_data_label = Mock()
        radar.canvas = Mock()
        radar._dirty = False

        self.assertTrue(radar.clear_history())

        self.assertFalse(radar._history)
        self.assertIsNone(radar.distance_cm)
        self.assertIsNone(radar.last_measurement_at)
        radar.history_artist.set_offsets.assert_called_once()
        radar.current_artist.set_offsets.assert_called_once()
        radar.canvas.draw_idle.assert_called_once_with()
        self.assertTrue(radar._dirty)


if __name__ == "__main__":
    unittest.main()
