"""Validated, local-only runtime settings with atomic persistence."""
import json
import os
import tempfile
from pathlib import Path

from config import (
    ARDUINO_PORT, BAUD_RATE, DETECTOR_CONFIDENCE, DETECTOR_NMS_THRESHOLD,
    MAX_VALID_DISTANCE_CM, SETTINGS_FILE,
)


RESOLUTIONS = {
    "640x480": (640, 480),
    "800x600": (800, 600),
    "1280x720": (1280, 720),
}
ALLOWED_BAUD_RATES = {9600, 19200, 38400, 57600, 115200}


def default_settings():
    return {
        "serial_port": ARDUINO_PORT,
        "baud_rate": BAUD_RATE,
        "camera_index": 0,
        "camera_resolution": "640x480",
        "confidence": DETECTOR_CONFIDENCE,
        # Keep a modest person-specific floor above the global threshold. A
        # verified local person sample scored 0.572 and was suppressed at 0.60;
        # the floor is lowered to retain it without claiming accuracy gains.
        "class_confidence_thresholds": {"person": 0.55},
        "nms_threshold": DETECTOR_NMS_THRESHOLD,
        "allowed_classes": [],
        "min_box_area_ratio": 0.0005,
        "performance_mode": "Low Resource",
        "radar_max_range_cm": MAX_VALID_DISTANCE_CM,
        # This controls UI queries only. Source CSV history is never pruned.
        "event_page_limit": 200,
    }


def validate_settings(values):
    if not isinstance(values, dict):
        raise ValueError("Settings must be a JSON object")
    merged = default_settings()
    merged.update(values)
    port = str(merged["serial_port"]).strip().upper()
    if not port or len(port) > 128 or any(char.isspace() for char in port):
        raise ValueError("Enter AUTO or a valid serial port name, such as COM11")
    try:
        baud = int(merged["baud_rate"])
        camera_index = int(merged["camera_index"])
        confidence = float(merged["confidence"])
        nms = float(merged["nms_threshold"])
        min_area = float(merged["min_box_area_ratio"])
        radar_range = float(merged["radar_max_range_cm"])
        event_limit = int(merged["event_page_limit"])
    except (TypeError, ValueError) as exc:
        raise ValueError("A numeric setting has an invalid value") from exc
    if baud not in ALLOWED_BAUD_RATES:
        raise ValueError("Baud rate must be one of the supported serial rates")
    if not 0 <= camera_index <= 16:
        raise ValueError("Camera index must be between 0 and 16")
    resolution = str(merged["camera_resolution"])
    if resolution not in RESOLUTIONS:
        raise ValueError("Choose a supported camera resolution")
    if not 0.05 <= confidence <= 0.95:
        raise ValueError("Confidence must be between 0.05 and 0.95")
    if not 0.1 <= nms <= 0.9:
        raise ValueError("NMS threshold must be between 0.10 and 0.90")
    if not 0.0 <= min_area <= 0.2:
        raise ValueError("Minimum box area must be between 0 and 20 percent")
    if not 50 <= radar_range <= MAX_VALID_DISTANCE_CM:
        raise ValueError(f"Radar range must be between 50 and {MAX_VALID_DISTANCE_CM:.0f} cm")
    if not 25 <= event_limit <= 500:
        raise ValueError("Event display limit must be between 25 and 500")
    mode = str(merged["performance_mode"]).strip().title()
    if mode == "Light":
        mode = "Low Resource"
    if mode not in {"Low Resource", "Balanced", "Quality"}:
        raise ValueError("Performance mode must be Low Resource, Balanced, or Quality")
    classes = merged["allowed_classes"]
    if isinstance(classes, str):
        classes = [name.strip() for name in classes.split(",") if name.strip()]
    if not isinstance(classes, list) or any(not isinstance(name, str) for name in classes):
        raise ValueError("Allowed classes must be a list of class names")
    if classes:
        from object_detector import COCO_CLASSES
        normalized = {name.lower(): name for name in COCO_CLASSES}
        unknown = [name for name in classes if name.lower() not in normalized]
        if unknown:
            raise ValueError("Unknown COCO class: " + ", ".join(unknown))
        classes = sorted({normalized[name.lower()] for name in classes})
    class_thresholds = merged["class_confidence_thresholds"]
    if isinstance(class_thresholds, str):
        parsed = {}
        for entry in class_thresholds.split(","):
            if not entry.strip():
                continue
            name, separator, threshold = entry.partition(":")
            if not separator:
                raise ValueError("Class thresholds use class:confidence entries, such as person:0.60")
            parsed[name.strip()] = threshold.strip()
        class_thresholds = parsed
    if not isinstance(class_thresholds, dict):
        raise ValueError("Per-class thresholds must be a class-to-confidence mapping")
    if class_thresholds:
        from object_detector import COCO_CLASSES
        normalized = {name.lower(): name for name in COCO_CLASSES}
        validated_thresholds = {}
        for name, threshold in class_thresholds.items():
            canonical = normalized.get(str(name).strip().lower())
            if canonical is None:
                raise ValueError(f"Unknown COCO class in confidence thresholds: {name}")
            try:
                threshold = float(threshold)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid confidence threshold for {canonical}") from exc
            if not 0.05 <= threshold <= 0.95:
                raise ValueError(f"Confidence for {canonical} must be between 0.05 and 0.95")
            validated_thresholds[canonical] = threshold
        class_thresholds = validated_thresholds
    return {
        "serial_port": port,
        "baud_rate": baud,
        "camera_index": camera_index,
        "camera_resolution": resolution,
        "confidence": confidence,
        "class_confidence_thresholds": class_thresholds,
        "nms_threshold": nms,
        "allowed_classes": classes,
        "min_box_area_ratio": min_area,
        "performance_mode": mode,
        "radar_max_range_cm": radar_range,
        "event_page_limit": event_limit,
    }


class SettingsStore:
    def __init__(self, path=SETTINGS_FILE):
        self.path = Path(path)
        self.last_error = None

    def load(self):
        self.last_error = None
        if not self.path.is_file():
            return default_settings()
        try:
            return validate_settings(json.loads(self.path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            self.last_error = f"Saved settings could not be loaded: {exc}"
            return default_settings()

    def save(self, values):
        valid = validate_settings(values)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                    "w", encoding="utf-8", dir=self.path.parent,
                    prefix=self.path.name + ".", suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                json.dump(valid, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink(missing_ok=True)
        return valid
