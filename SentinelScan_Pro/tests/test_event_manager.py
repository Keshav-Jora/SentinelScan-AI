import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))

import event_manager
from event_manager import EventImageWriter, EventManager


class EventManagerTests(unittest.TestCase):
    def test_legacy_csv_columns_and_event_path(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data" / "events.csv"
            path.parent.mkdir()
            path.write_text("timestamp,event,details\n2025-01-01 00:00:00,OLD,kept\n", encoding="utf-8")
            with patch.object(event_manager, "EVENTS_FILE", path):
                manager = EventManager()
                row = manager.add("CAMERA", "image=data/images/test.jpg")
                recent = manager.read_recent()
            self.assertEqual(row[1:], ("CAMERA", "image=data/images/test.jpg"))
            self.assertEqual([item[1] for item in recent], ["OLD", "CAMERA"])
            with path.open(newline="", encoding="utf-8") as handle:
                self.assertEqual(next(csv.reader(handle)), ["timestamp", "event", "details"])

    def test_new_events_get_unique_source_metadata_without_rewriting_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.csv"
            with patch.object(event_manager, "EVENTS_FILE", path):
                manager = EventManager()
                manager.add("DEMO DETECTED", "three readings")
                manager.add("DEMO AREA CLEAR", "reset hysteresis")
            metadata = [json.loads(line) for line in manager.metadata_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual({item["source"] for item in metadata}, {"demo"})
            self.assertEqual(len({item["event_id"] for item in metadata}), 2)

    def test_related_event_updates_can_reuse_sensor_event_id(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.csv"
            with patch.object(event_manager, "EVENTS_FILE", path):
                manager = EventManager()
                manager.add("OBJECT DETECTED", "sensor event", source="ultrasonic",
                            correlation_id="event_123")
                manager.add("VISUAL IDENTIFICATION_UNCONFIRMED", "analysis complete",
                            source="ultrasonic", correlation_id="event_123")
            metadata = [json.loads(line) for line in manager.metadata_path.read_text(
                encoding="utf-8").splitlines()]
            self.assertEqual(len({item["event_id"] for item in metadata}), 2)
            self.assertEqual([item["correlation_id"] for item in metadata],
                             ["event_123", "event_123"])
            with path.open(newline="", encoding="utf-8") as handle:
                self.assertEqual(next(csv.reader(handle)), ["timestamp", "event", "details"])

    def test_read_recent_is_bounded_and_can_return_newest_first(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.csv"
            with patch.object(event_manager, "EVENTS_FILE", path):
                manager = EventManager()
                for index in range(10):
                    manager.add(f"EVENT {index}")
                chronological = manager.read_recent(3)
                newest = manager.read_recent(3, latest_first=True)
            self.assertEqual([row[1] for row in chronological], ["EVENT 7", "EVENT 8", "EVENT 9"])
            self.assertEqual([row[1] for row in newest], ["EVENT 9", "EVENT 8", "EVENT 7"])

    def test_event_image_writer_persists_image_and_stops(self):
        import cv2
        import numpy as np

        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "evidence.jpg"
            writer = EventImageWriter()
            self.assertTrue(writer.submit(target, np.zeros((20, 30, 3), dtype=np.uint8)))
            self.assertTrue(writer.stop(timeout=2))
            self.assertIsNotNone(cv2.imread(str(target)))


if __name__ == "__main__":
    unittest.main()
