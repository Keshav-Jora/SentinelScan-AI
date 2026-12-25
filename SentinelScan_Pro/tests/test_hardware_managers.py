import sys
import time
import unittest
import queue
import threading
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))

from camera_manager import CameraManager
from serial_manager import SerialManager


class FakeSerial:
    def __init__(self, *args, **kwargs):
        self.is_open = True
        self.messages = [b"ANGLE:90\n"]
        self.closed = False

    def reset_input_buffer(self):
        pass

    def readline(self):
        time.sleep(0.005)
        return self.messages.pop(0) if self.messages else b""

    def close(self):
        self.is_open = False
        self.closed = True


class FakeCapture:
    def __init__(self, opened=True):
        self.opened = opened
        self.released = False
        self.frame = np.zeros((20, 30, 3), dtype=np.uint8)
        self.read_count = 0

    def set(self, *_args):
        return True

    def isOpened(self):
        return self.opened

    def get(self, property_id):
        return {3: 640, 4: 480, 5: 30}.get(property_id, 0)

    def read(self):
        self.read_count += 1
        return (True, self.frame.copy()) if self.read_count == 1 else (False, None)

    def release(self):
        self.released = True


class LiveCapture(FakeCapture):
    def read(self):
        time.sleep(0.005)
        return True, self.frame.copy()


class ManagerTests(unittest.TestCase):
    def test_serial_disconnect_discards_queued_prior_generation(self):
        manager = SerialManager()
        manager._enqueue("EVENT:DETECTED")
        manager.disconnect()
        self.assertEqual(manager.drain(), [])

    def test_serial_manager_fake_connection_and_close(self):
        fake = FakeSerial()
        with patch("serial_manager.list_ports.comports", return_value=[]), \
                patch("serial_manager.serial.Serial", return_value=fake), \
                patch("serial_manager.SERIAL_RESET_DELAY", 0):
            manager = SerialManager()
            ok, _message = manager.connect("COM-test", 9600)
            self.assertTrue(ok)
            self.assertTrue(manager.is_connected)
            limit = time.monotonic() + 1
            while manager.messages.empty() and time.monotonic() < limit:
                time.sleep(0.01)
            self.assertIn("ANGLE:90", manager.drain())
            manager.disconnect()
            self.assertTrue(fake.closed)
            self.assertFalse(manager.is_connected)

    def test_serial_manager_serializes_overlapping_connect_attempts(self):
        open_started = threading.Event()
        allow_open = threading.Event()
        fake = FakeSerial()

        def blocked_open(*_args, **_kwargs):
            open_started.set()
            allow_open.wait(1)
            return fake

        manager = SerialManager()
        results = []
        with patch("serial_manager.list_ports.comports", return_value=[]), \
                patch("serial_manager.serial.Serial", side_effect=blocked_open), \
                patch("serial_manager.SERIAL_RESET_DELAY", 0):
            first = threading.Thread(
                target=lambda: results.append(manager.connect("COM-test", 9600))
            )
            first.start()
            self.assertTrue(open_started.wait(1))
            second = manager.connect("COM-test", 9600)
            self.assertFalse(second[0])
            self.assertIn("already in progress", second[1])
            allow_open.set()
            first.join(1)
            self.assertFalse(first.is_alive())
            self.assertTrue(results[0][0])
            manager.disconnect()

    def test_unexpected_serial_close_surfaces_a_reconnectable_error(self):
        fake = FakeSerial()
        with patch("serial_manager.list_ports.comports", return_value=[]), \
                patch("serial_manager.serial.Serial", return_value=fake), \
                patch("serial_manager.SERIAL_RESET_DELAY", 0):
            manager = SerialManager()
            ok, _message = manager.connect("COM-test", 9600)
            self.assertTrue(ok)
            fake.close()
            deadline = time.monotonic() + 1
            messages = []
            while time.monotonic() < deadline and not messages:
                messages = manager.drain()
                time.sleep(0.005)
        self.assertFalse(manager.is_connected)
        self.assertIn(
            "__CONNECTION_ERROR__:Serial device closed unexpectedly.", messages
        )
        manager.disconnect()

    def test_auto_discovery_uses_the_only_enumerated_port(self):
        fake = FakeSerial()
        port_info = SimpleNamespace(device="COM12", description="Arduino Uno",
                                    hwid="USB VID:PID=2341:0043")
        with patch("serial_manager.list_ports.comports", return_value=[port_info]), \
                patch("serial_manager.serial.Serial", return_value=fake) as open_port, \
                patch("serial_manager.SERIAL_RESET_DELAY", 0):
            manager = SerialManager()
            ok, message = manager.connect("AUTO", 9600)
            self.assertTrue(ok)
            self.assertEqual(manager.port, "COM12")
            self.assertIn("COM12", message)
            manager.disconnect()
        open_port.assert_called_once_with("COM12", 9600, timeout=0.25)
        self.assertTrue(fake.closed)

    def test_auto_discovery_requires_choice_when_multiple_ports_exist(self):
        ports = [
            SimpleNamespace(device="COM3", description="Serial A", hwid="A"),
            SimpleNamespace(device="COM11", description="Serial B", hwid="B"),
        ]
        with patch("serial_manager.list_ports.comports", return_value=ports), \
                patch("serial_manager.serial.Serial") as open_port:
            ok, message = SerialManager().connect("AUTO", 9600)
        self.assertFalse(ok)
        self.assertIn("Multiple serial devices", message)
        self.assertIn("COM3", message)
        self.assertIn("COM11", message)
        open_port.assert_not_called()

    def test_missing_saved_port_falls_back_to_only_detected_port(self):
        fake = FakeSerial()
        port_info = SimpleNamespace(device="COM11", description="USB Serial Device", hwid="USB")
        with patch("serial_manager.list_ports.comports", return_value=[port_info]), \
                patch("serial_manager.serial.Serial", return_value=fake) as open_port, \
                patch("serial_manager.SERIAL_RESET_DELAY", 0):
            manager = SerialManager()
            ok, message = manager.connect("COM7", 9600)
            manager.disconnect()
        self.assertTrue(ok)
        self.assertIn("Saved port COM7 is not present", message)
        open_port.assert_called_once_with("COM11", 9600, timeout=0.25)

    def test_access_denied_explains_exclusive_port_ownership(self):
        port_info = SimpleNamespace(device="COM11", description="USB Serial Device", hwid="USB")
        with patch("serial_manager.list_ports.comports", return_value=[port_info]), \
                patch("serial_manager.serial.Serial", side_effect=OSError(
                    "could not open port COM11: PermissionError(13, 'Access is denied.')")):
            ok, message = SerialManager().connect("COM11", 9600)
        self.assertFalse(ok)
        self.assertIn("already in use", message)
        self.assertIn("Arduino IDE Serial Monitor", message)

    def test_serial_manager_shutdown_rejects_late_connect(self):
        manager = SerialManager()
        manager.shutdown()
        with patch("serial_manager.serial.Serial") as serial_factory:
            ok, message = manager.connect("COM-test", 9600)
        self.assertFalse(ok)
        self.assertIn("closing", message.lower())
        serial_factory.assert_not_called()

    def test_serial_manager_preserves_priority_event_on_overflow(self):
        manager = SerialManager()
        manager.messages = queue.Queue(maxsize=2)
        manager._enqueue("ANGLE:20")
        manager._enqueue("DISTANCE:40")
        manager._enqueue("EVENT:DETECTED")
        self.assertIn("EVENT:DETECTED", manager.drain())
        self.assertEqual(manager.dropped_messages, 1)

    def test_camera_manager_fake_capture_and_release(self):
        fake = FakeCapture()
        with patch("cv2.VideoCapture", return_value=fake):
            manager = CameraManager(max_retries=0)
            manager.start()
            manager._thread.join(timeout=1)
            frame = manager.get_frame()
        self.assertIsNotNone(frame)
        self.assertEqual(frame.shape, (20, 30, 3))
        self.assertFalse(frame.flags.writeable)
        with self.assertRaises(ValueError):
            frame[0, 0] = (255, 0, 0)
        self.assertTrue(fake.released)
        self.assertEqual(manager.status_snapshot()["actual_resolution"], "30x20")

    def test_camera_running_to_stopped_state_release(self):
        fake = LiveCapture()
        with patch("cv2.VideoCapture", return_value=fake):
            manager = CameraManager()
            manager.start()
            limit = time.monotonic() + 1
            while manager.state != manager.RUNNING and time.monotonic() < limit:
                time.sleep(0.005)
            self.assertEqual(manager.state, manager.RUNNING)
            packet = manager.get_frame_packet()
            self.assertIsNotNone(packet)
            self.assertGreater(packet.captured_wall_time, 0)
            manager.stop(wait=True, timeout=1)
        self.assertEqual(manager.state, manager.STOPPED)
        self.assertTrue(fake.released)

    def test_camera_latest_snapshot_does_not_consume_preview_packet(self):
        fake = LiveCapture()
        with patch("cv2.VideoCapture", return_value=fake):
            manager = CameraManager()
            manager.start()
            deadline = time.monotonic() + 1
            while manager.state != manager.RUNNING and time.monotonic() < deadline:
                time.sleep(0.005)
            snapshot = manager.latest_frame_packet(copy_frame=True)
            preview_packet = manager.get_frame_packet()
            manager.stop(wait=True, timeout=1)
        self.assertIsNotNone(snapshot)
        self.assertIsNotNone(preview_packet)
        self.assertEqual(snapshot.sequence, preview_packet.sequence)
        self.assertIsNot(snapshot.frame, preview_packet.frame)
        self.assertTrue(snapshot.frame.flags.writeable)
        self.assertFalse(preview_packet.frame.flags.writeable)
        self.assertTrue(fake.released)

    def test_camera_repeated_start_stop_start_cycles_release_each_handle(self):
        captures = [LiveCapture() for _ in range(5)]
        manager = CameraManager()
        with patch("cv2.VideoCapture", side_effect=captures):
            for cycle in range(5):
                self.assertTrue(manager.start(), f"cycle {cycle}")
                deadline = time.monotonic() + 1
                while manager.state != manager.RUNNING and time.monotonic() < deadline:
                    time.sleep(0.005)
                self.assertEqual(manager.state, manager.RUNNING)
                manager.stop(wait=True, timeout=1)
                self.assertEqual(manager.state, manager.STOPPED)
                self.assertTrue(captures[cycle].released)

    def test_camera_start_during_stop_queues_single_restart(self):
        entered = threading.Event()
        unblock = threading.Event()
        first = None
        second = LiveCapture()

        class BlockedCapture(FakeCapture):
            def read(self):
                entered.set()
                unblock.wait(2)
                return False, None

        first = BlockedCapture()
        with patch("cv2.VideoCapture", side_effect=[first, second]):
            manager = CameraManager(max_retries=0)
            self.assertTrue(manager.start())
            self.assertTrue(entered.wait(1))
            manager.stop(wait=False)
            self.assertEqual(manager.state, manager.STOPPING)
            self.assertFalse(manager.start())
            pending_generation = manager.generation
            self.assertFalse(manager.start())
            self.assertEqual(manager.generation, pending_generation)
            self.assertEqual(len([t for t in threading.enumerate()
                                 if t.name == "SentinelScanCamera"]), 1)
            unblock.set()
            deadline = time.monotonic() + 1
            while manager.thread_alive and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertFalse(manager.thread_alive)
            self.assertTrue(manager.service_pending_start())
            deadline = time.monotonic() + 1
            while manager.state != manager.RUNNING and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertEqual(manager.state, manager.RUNNING)
            packet = manager.get_frame_packet()
            self.assertIsNotNone(packet)
            self.assertEqual(packet.generation, manager.generation)
            manager.stop(wait=True, timeout=1)
        self.assertTrue(first.released)
        self.assertTrue(second.released)

    def test_camera_open_failure_is_reported(self):
        fake = FakeCapture(opened=False)
        with patch("cv2.VideoCapture", return_value=fake):
            manager = CameraManager()
            manager.start()
            manager._thread.join(timeout=1)
        self.assertIn("unavailable", manager.error.lower())
        self.assertTrue(fake.released)

    def test_camera_is_not_running_until_a_frame_arrives(self):
        entered = threading.Event()
        release = threading.Event()

        class BlockedCapture(FakeCapture):
            def read(self):
                entered.set()
                release.wait(1)
                return False, None

        fake = BlockedCapture()
        with patch("cv2.VideoCapture", return_value=fake):
            manager = CameraManager(max_retries=0)
            manager.start()
            self.assertTrue(entered.wait(1))
            self.assertEqual(manager.state, manager.STARTING)
            release.set()
            manager._thread.join(timeout=1)

    def test_camera_start_during_recovery_does_not_enter_stopping(self):
        manager = CameraManager()
        manager.state = manager.RECOVERING
        manager.start()
        self.assertEqual(manager.state, manager.RECOVERING)
        self.assertIsNone(manager._thread)

    def test_camera_falls_back_to_next_available_backend(self):
        unavailable = FakeCapture(opened=False)
        available = LiveCapture()
        with patch("cv2.VideoCapture", side_effect=[unavailable, available]):
            manager = CameraManager()
            manager.start()
            limit = time.monotonic() + 1
            while manager.get_frame() is None and time.monotonic() < limit:
                time.sleep(0.005)
            manager.stop(wait=True, timeout=1)
        self.assertEqual(manager.status_snapshot()["backend"], "DSHOW")
        self.assertTrue(unavailable.released)
        self.assertTrue(available.released)


if __name__ == "__main__":
    unittest.main()
