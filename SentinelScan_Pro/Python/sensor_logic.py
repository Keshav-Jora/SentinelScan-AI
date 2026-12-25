"""Pure helpers for validated sensor input, baselines, vision, and fusion."""
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from config import (
    BASELINE_FILE, BASELINE_MIN_SAMPLES, BASELINE_TOLERANCE_CM,
    DETECTION_DISTANCE_CM, MAX_VALID_DISTANCE_CM, RADAR_MAX_ANGLE, RADAR_MIN_ANGLE,
    RESET_DISTANCE_CM,
    VISUAL_CHANGE_THRESHOLD,
)


def parse_serial_message(message: str):
    """Return (kind, value), or None for unknown/invalid sensor messages."""
    if not isinstance(message, str) or ":" not in message:
        return None
    kind, raw = message.strip().split(":", 1)
    if kind == "ANGLE":
        try:
            value = float(raw)
        except ValueError:
            return None
        if not math.isfinite(value) or not value.is_integer():
            return None
        value = int(value)
        return (kind, value) if RADAR_MIN_ANGLE <= value <= RADAR_MAX_ANGLE else None
    if kind == "DISTANCE":
        try:
            value = float(raw)
        except ValueError:
            return None
        return (kind, value) if math.isfinite(value) and 0 < value <= MAX_VALID_DISTANCE_CM else None
    return None


class DemoDetectionTracker:
    """Apply the firmware's consecutive-reading and reset rules to demo data."""

    def __init__(self, threshold_cm=DETECTION_DISTANCE_CM,
                 reset_cm=RESET_DISTANCE_CM, confirmation_count=3):
        self.threshold_cm = float(threshold_cm)
        self.reset_cm = float(reset_cm)
        self.confirmation_count = int(confirmation_count)
        self.close_readings = 0
        self.alert_active = False

    def reset(self):
        self.close_readings = 0
        self.alert_active = False

    def process(self, distance):
        """Return DETECTED or RESET on transitions; otherwise return None."""
        try:
            value = float(distance)
        except (TypeError, ValueError):
            self.close_readings = 0
            return None
        if not math.isfinite(value) or not 0 < value <= MAX_VALID_DISTANCE_CM:
            self.close_readings = 0
            return None

        if self.alert_active:
            if value >= self.reset_cm:
                self.alert_active = False
                self.close_readings = 0
                return "RESET"
            return None

        if value < self.threshold_cm:
            self.close_readings += 1
            if self.close_readings >= self.confirmation_count:
                self.alert_active = True
                self.close_readings = 0
                return "DETECTED"
        else:
            self.close_readings = 0
        return None


class HardwareEventTracker:
    """Count one Arduino-confirmed detection until the matching reset event."""

    def __init__(self):
        self.active = False

    def reset(self):
        self.active = False

    def process(self, message):
        if message == "EVENT:DETECTED":
            if self.active:
                return None
            self.active = True
            return "DETECTED"
        if message == "SYSTEM:RESET":
            if not self.active:
                return None
            self.active = False
            return "RESET"
        return None


class UltrasonicBaseline:
    def __init__(self, path=BASELINE_FILE, min_samples=BASELINE_MIN_SAMPLES,
                 tolerance_cm=BASELINE_TOLERANCE_CM):
        self.path = Path(path)
        self.min_samples = int(min_samples)
        self.tolerance_cm = float(tolerance_cm)
        self.samples = defaultdict(list)
        self.values = {}
        self.load()

    def add(self, angle, distance):
        parsed = parse_serial_message(f"ANGLE:{angle}")
        valid = parse_serial_message(f"DISTANCE:{distance}")
        if parsed is None or valid is None:
            return False
        self.samples[parsed[1]].append(valid[1])
        return True

    def save(self):
        self.values = {
            str(angle): {"mean_cm": sum(values) / len(values), "samples": len(values)}
            for angle, values in self.samples.items() if len(values) >= self.min_samples
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
                   "angles": self.values}
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return len(self.values)

    def load(self):
        self.values = {}
        if not self.path.exists():
            return False
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            for angle, entry in data.get("angles", {}).items():
                a = int(angle)
                mean = float(entry["mean_cm"])
                count = int(entry["samples"])
                if (RADAR_MIN_ANGLE <= a <= RADAR_MAX_ANGLE and math.isfinite(mean)
                        and 0 < mean <= MAX_VALID_DISTANCE_CM and count >= self.min_samples):
                    self.values[a] = {"mean_cm": mean, "samples": count}
            return True
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            self.values = {}
            return False

    def compare(self, angle, distance):
        try:
            angle = int(angle)
        except (TypeError, ValueError):
            return None
        entry = self.values.get(angle)
        if entry is None or parse_serial_message(f"DISTANCE:{distance}") is None:
            return None
        return abs(float(distance) - entry["mean_cm"]) > self.tolerance_cm


def visual_change_ratio(reference, current):
    """Return a lighting-tolerant structural difference ratio.

    Local illumination is removed before comparison so global exposure shifts,
    gradual shadows and low-frequency sensor drift do not look like scene
    changes. A small, confident translation is compensated for camera vibration.
    """
    if reference is None or current is None:
        return None
    if getattr(reference, "shape", None) is None or reference.shape != current.shape:
        return None
    if reference.size == 0:
        return None

    def gray_u8(image):
        if len(image.shape) == 3:
            if image.shape[2] != 3:
                return None
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif len(image.shape) != 2:
            return None
        if image.dtype != np.uint8:
            image = np.nan_to_num(image, nan=0.0, posinf=255.0, neginf=0.0)
            if np.issubdtype(image.dtype, np.floating) and image.size and float(np.max(image)) <= 1.0:
                image = image * 255.0
            image = np.clip(image, 0, 255).astype(np.uint8)
        height, width = image.shape
        scale = min(1.0, 320.0 / width, 240.0 / height)
        if scale < 1.0:
            image = cv2.resize(
                image, (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        return image

    ref_gray = gray_u8(reference)
    cur_gray = gray_u8(current)
    if ref_gray is None or cur_gray is None or ref_gray.shape != cur_gray.shape:
        return None
    ref_smooth = cv2.GaussianBlur(ref_gray, (5, 5), 0)
    cur_smooth = cv2.GaussianBlur(cur_gray, (5, 5), 0)
    sigma = max(3.0, min(ref_gray.shape) / 16.0)
    ref_detail = ref_smooth.astype(np.float32) - cv2.GaussianBlur(
        ref_smooth, (0, 0), sigmaX=sigma
    ).astype(np.float32)
    cur_detail = cur_smooth.astype(np.float32) - cv2.GaussianBlur(
        cur_smooth, (0, 0), sigmaX=sigma
    ).astype(np.float32)

    # Correct only small, well-supported translations. Large motion may be a
    # genuine scene change and should remain visible to the comparison.
    try:
        (shift_x, shift_y), response = cv2.phaseCorrelate(ref_detail, cur_detail)
        if (np.isfinite(shift_x) and np.isfinite(shift_y) and response >= 0.10
                and abs(shift_x) <= 12.0 and abs(shift_y) <= 12.0):
            transform = np.float32([[1, 0, -shift_x], [0, 1, -shift_y]])
            cur_detail = cv2.warpAffine(
                cur_detail, transform, (ref_gray.shape[1], ref_gray.shape[0]),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101,
            )
    except cv2.error:
        pass

    diff = cv2.absdiff(ref_detail, cur_detail)
    _, mask = cv2.threshold(diff, 20.0, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(
        mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8)
    )
    return float(np.count_nonzero(mask)) / float(mask.size)


def classify_fusion(ultrasonic_change, camera_change, observations_coincident=False,
                    association_verified=False):
    """Describe evidence relationship without implying object identity."""
    if ultrasonic_change is True and camera_change is True:
        if association_verified and observations_coincident:
            return "CORRELATED OBSERVATIONS"
        if observations_coincident:
            return "TEMPORAL COINCIDENCE · UNVERIFIED"
        return "OBSERVATIONS OUTSIDE TIME WINDOW"
    if ultrasonic_change is True and camera_change is None:
        return "ULTRASONIC-ONLY OBSERVATION"
    if camera_change is True and ultrasonic_change is None:
        return "CAMERA-ONLY OBSERVATION"
    if ultrasonic_change is True or camera_change is True:
        return "SENSOR DISAGREEMENT"
    if ultrasonic_change is False and camera_change is False:
        return "NO CHANGE OBSERVED"
    return "INSUFFICIENT EVIDENCE"


def observations_within_window(first_time, second_time, window_seconds=3.0):
    return (first_time is not None and second_time is not None
            and abs(float(first_time) - float(second_time)) <= float(window_seconds))


class FusionEventGate:
    """Emit once per actionable-state transition, with a cross-event cooldown."""

    def __init__(self, cooldown_seconds=10.0):
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.active_key = None
        self.last_emitted_at = float("-inf")

    def should_emit(self, key, now):
        timestamp = float(now)
        if key is None:
            self.active_key = None
            return False
        normalized = tuple(key) if isinstance(key, (tuple, list)) else key
        if normalized == self.active_key:
            return False
        self.active_key = normalized
        if timestamp - self.last_emitted_at < self.cooldown_seconds:
            return False
        self.last_emitted_at = timestamp
        return True
