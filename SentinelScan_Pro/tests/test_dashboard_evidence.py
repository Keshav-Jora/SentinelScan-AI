import sys
import tempfile
import time
import unittest
import queue
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))

import dashboard
from dashboard import SentinelScanApp


class DashboardEvidenceTests(unittest.TestCase):
    def test_silent_serial_port_is_closed_and_reported_for_manual_retry(self):
        app = SentinelScanApp.__new__(SentinelScanApp)
        app.serial = Mock()
        app.serial.is_connected = True
        app.serial.port = "COM11"
        app.telemetry = dashboard.TelemetryStatus()
        app.telemetry.connected()
        app._serial_connected_at = 10.0
        app.settings = {"serial_port": "AUTO"}
        app.hardware_connected = True
        app._refresh_status_ui = Mock()
        app._log = Mock()

        self.assertTrue(app._check_serial_telemetry_timeout(now=16.0))

        app.serial.disconnect.assert_called_once_with()
        self.assertEqual(app.telemetry.state(), dashboard.TelemetryStatus.ERROR)
        self.assertIsNone(app._serial_connected_at)
        self.assertFalse(app.hardware_connected)
        app._refresh_status_ui.assert_called_once_with()
        self.assertIn("No valid ANGLE:/DISTANCE:", app._log.call_args.args[1])

    def test_valid_sensor_message_prevents_silent_port_timeout(self):
        app = SentinelScanApp.__new__(SentinelScanApp)
        app.serial = Mock()
        app.serial.is_connected = True
        app.telemetry = dashboard.TelemetryStatus()
        app.telemetry.connected()
        app.telemetry.mark_valid("ANGLE", now=15.0)
        app._serial_connected_at = 10.0

        self.assertFalse(app._check_serial_telemetry_timeout(now=20.0))
        app.serial.disconnect.assert_not_called()

    def test_valid_firmware_telemetry_updates_dashboard_sensor_values(self):
        app = SentinelScanApp.__new__(SentinelScanApp)
        app.closing = False
        app.connect_results = queue.Queue()
        app.serial = Mock()
        app.serial.dropped_messages = 0
        app.serial.drain.return_value = ["SENTINELSCAN:READY", "ANGLE:95", "DISTANCE:127.4"]
        app.telemetry = dashboard.TelemetryStatus()
        app.telemetry.connected()
        app.hardware_event_tracker = dashboard.HardwareEventTracker()
        app._last_serial_drop_count = 0
        app._serial_connected_at = time.monotonic()
        app._update_reading = Mock()
        app._poll_sensor_vision_results = Mock()
        app._refresh_telemetry_state = Mock()
        app._check_serial_telemetry_timeout = Mock(return_value=False)
        app._log = Mock()
        app.after = Mock(return_value="next-poll")

        app._poll_serial()

        self.assertEqual(app._update_reading.call_args_list[0].kwargs, {"angle": 95})
        self.assertEqual(app._update_reading.call_args_list[1].kwargs,
                         {"distance": 127.4})
        self.assertEqual(app.telemetry.state(), dashboard.TelemetryStatus.RECEIVING)
        self.assertIsNone(app._serial_connected_at)
        app.after.assert_called_once_with(100, app._poll_serial)

    def test_distance_is_plotted_only_with_a_fresh_measured_servo_angle(self):
        app = SentinelScanApp.__new__(SentinelScanApp)
        app.angle = 90
        app.distance = None
        app.last_angle_at = None
        app.last_distance_at = None
        app.minimum_distance = None
        app.demo_active = False
        app.baseline_recording = False
        app.baseline = Mock()
        app.baseline.compare.return_value = False
        app.ultrasonic_streak = 0
        app.ultrasonic_change = None
        app.ultrasonic_change_time = None
        app.card_values = {"SCAN ANGLE": Mock(), "CURRENT DISTANCE": Mock()}
        app.card_subtitles = {"SCAN ANGLE": Mock(), "CURRENT DISTANCE": Mock()}
        app.radar = Mock()
        app.radar.add_measurement.return_value = True
        app.radar_readout = Mock()
        app._refresh_radar_direction = Mock()

        app._update_reading(angle=120)
        app._update_reading(distance=83.5)

        self.assertEqual(app.radar.set_angle.call_args.args[0], 120)
        self.assertEqual(app.radar.add_measurement.call_args.args[:2], (120, 83.5))
        self.assertIn("83.5 cm", app.radar_readout.configure.call_args.kwargs["text"])

        app.radar.reset_mock()
        app.last_angle_at = time.monotonic() - 2.0
        app._update_reading(distance=82.0)
        app.radar.add_measurement.assert_not_called()
        self.assertIn("waiting for fresh angle",
                      app.radar_readout.configure.call_args.kwargs["text"])

    def test_usb_reconnect_uses_bounded_backoff_and_can_be_cancelled(self):
        app = SentinelScanApp.__new__(SentinelScanApp)
        app.closing = False
        app._serial_reconnecting = True
        app._serial_reconnect_attempt = 0
        app._serial_reconnect_after_id = None
        app.after = Mock(return_value="retry-id")
        app.after_cancel = Mock()
        app._log = Mock()

        self.assertTrue(app._schedule_serial_reconnect())
        app.after.assert_called_once_with(1000, app._attempt_serial_reconnect)
        self.assertEqual(app._serial_reconnect_attempt, 1)

        app._cancel_serial_reconnect()
        app.after_cancel.assert_called_once_with("retry-id")
        self.assertFalse(app._serial_reconnecting)
        self.assertEqual(app._serial_reconnect_attempt, 0)

    def test_radar_controls_only_pause_display_and_clear_visual_trail(self):
        app = SentinelScanApp.__new__(SentinelScanApp)
        app.radar = Mock()
        app.radar.display_paused = False
        app.radar.set_display_paused.return_value = True
        app.radar_display_button = Mock()
        app.radar_display_status = Mock()

        app._toggle_radar_display()

        app.radar.set_display_paused.assert_called_once_with(True)
        app.radar_display_button.configure.assert_called_once_with(text="RESUME DISPLAY")
        self.assertEqual(app.radar_display_status.configure.call_args.kwargs["text"],
                         "PAUSED | INPUT LIVE")

        app._clear_radar_history()
        app.radar.clear_history.assert_called_once_with()

    def test_radar_direction_uses_recent_telemetry_and_hides_stale_direction(self):
        app = SentinelScanApp.__new__(SentinelScanApp)
        app.demo_active = False
        app.last_angle_at = time.monotonic()
        app.telemetry = SimpleNamespace(
            stale_after=1.0, state=Mock(return_value=dashboard.TelemetryStatus.RECEIVING)
        )
        app.radar = SimpleNamespace(scan_direction=-1)
        app.radar_direction_label = Mock()
        app._radar_direction_text = None

        app._refresh_radar_direction()
        self.assertEqual(app.radar_direction_label.configure.call_args.kwargs["text"],
                         "SWEEP: CCW")

        app.last_angle_at = time.monotonic() - 2.0
        app._refresh_radar_direction()
        self.assertEqual(app.radar_direction_label.configure.call_args.kwargs["text"],
                         "SWEEP: ?")

    def test_responsive_workspace_keeps_camera_primary(self):
        app = SentinelScanApp.__new__(SentinelScanApp)
        app.content = Mock()
        app.content.winfo_width.return_value = 900
        app.closing = False
        app.layout_after_id = None
        app._stacked_layout = None
        app.camera_box = Mock()
        app.radar_panel = Mock()
        app.intelligence = Mock()
        app.timeline = Mock()

        app._apply_responsive_layout()

        app.camera_box.grid_configure.assert_called_with(
            row=1, column=0, columnspan=2, padx=0
        )
        app.radar_panel.grid_configure.assert_called_with(
            row=2, column=0, columnspan=2, padx=0
        )
        app.content.winfo_width.return_value = 1200
        app._apply_responsive_layout()
        app.camera_box.grid_configure.assert_called_with(
            row=1, column=0, columnspan=1, padx=(0, 5)
        )
        app.radar_panel.grid_configure.assert_called_with(
            row=1, column=1, columnspan=1, padx=(5, 0)
        )

    def test_live_preview_image_updates_existing_scaled_photo_buffers(self):
        image = dashboard.Image.new("RGB", (8, 8), (30, 60, 90))
        photo = Mock()
        photo.width.return_value = 4
        photo.height.return_value = 4
        scaled_photo = Mock()
        scaled_photo.width.return_value = 4
        scaled_photo.height.return_value = 4
        live_image = dashboard._LivePreviewImage(light_image=image, dark_image=image, size=image.size)
        live_image._scaled_light_photo_images[(4, 4)] = photo
        live_image._scaled_dark_photo_images[(4, 4)] = scaled_photo
        replacement = dashboard.Image.new("RGB", (8, 8), (90, 60, 30))

        self.assertTrue(live_image.update_frame(replacement, 0.5, "light"))

        self.assertIs(live_image.cget("light_image"), replacement)
        self.assertIs(live_image.cget("dark_image"), replacement)
        photo.paste.assert_called_once()
        self.assertEqual(photo.paste.call_args.args[0].size, (4, 4))
        scaled_photo.paste.assert_not_called()
        self.assertEqual(live_image._scaled_light_photo_images, {(4, 4): photo})
        self.assertEqual(live_image._scaled_dark_photo_images, {})

    def test_live_preview_image_reports_cache_miss_for_safe_recreation(self):
        image = dashboard.Image.new("RGB", (8, 8), (30, 60, 90))
        live_image = dashboard._LivePreviewImage(
            light_image=image, dark_image=image, size=image.size
        )

        self.assertFalse(live_image.update_frame(image, 1.0, "light"))
        self.assertEqual(live_image._scaled_light_photo_images, {})
        self.assertEqual(live_image._scaled_dark_photo_images, {})

    def test_preview_geometry_tracks_camera_aspect_ratio_when_expanded(self):
        self.assertEqual(SentinelScanApp._preview_height_for_width(1200, 1280, 720), 675)
        self.assertEqual(SentinelScanApp._preview_height_for_width(900, 640, 480), 675)

    def test_preview_callback_uses_start_to_start_deadline(self):
        self.assertEqual(SentinelScanApp._camera_poll_delay(0), 50)
        self.assertEqual(SentinelScanApp._camera_poll_delay(15), 35)
        self.assertEqual(SentinelScanApp._camera_poll_delay(80), 10)
        self.assertEqual(SentinelScanApp._camera_poll_delay(15, active=False), 350)

    def test_preview_resize_keeps_the_current_frame_and_box_aspect(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        preview = SimpleNamespace(winfo_width=lambda: 1200, winfo_height=lambda: 360,
                                  configure=Mock())
        show = Mock()
        app = SimpleNamespace(
            closing=False, camera=SimpleNamespace(width=640, height=480, generation=1),
            camera_preview=preview, last_frame=frame, _last_vision_result=None,
            _preview_mode="Raw", _camera_expanded=False,
            _show_preview_frame=show,
            _render_selected_preview=Mock(),
            _preview_height_for_width=SentinelScanApp._preview_height_for_width,
            _preview_resize_after_id="resize-id",
        )
        app._render_selected_preview = lambda: SentinelScanApp._render_selected_preview(app)

        SentinelScanApp._resize_camera_preview(app)

        self.assertIsNone(app._preview_resize_after_id)
        preview.configure.assert_called_once_with(height=675)
        show.assert_called_once_with(frame, ())

    def test_preview_resize_events_coalesce_to_one_debounced_callback(self):
        schedule = Mock(return_value="resize-id")
        app = SimpleNamespace(
            closing=False, _camera_expanded=False, _preview_resize_after_id=None,
            _preview_resize_event_sizes={},
            _resize_camera_preview=Mock(), after=schedule,
        )

        SentinelScanApp._schedule_preview_resize(app)
        SentinelScanApp._schedule_preview_resize(app)

        schedule.assert_called_once_with(40, app._resize_camera_preview)
        self.assertEqual(app._preview_resize_after_id, "resize-id")

    def test_expanded_preview_configure_does_not_reschedule_its_own_resize(self):
        schedule = Mock(return_value="resize-id")
        preview = object()
        app = SimpleNamespace(
            closing=False, _camera_expanded=True, _preview_resize_after_id=None,
            _preview_resize_event_sizes={}, camera_preview=object(),
            _expanded_camera_preview=preview,
            _resize_camera_preview=Mock(), after=schedule,
        )
        preview_event = SimpleNamespace(widget=preview)
        content_widget = object()
        content_event = SimpleNamespace(widget=content_widget, width=900, height=700)

        SentinelScanApp._schedule_preview_resize(app, preview_event)
        self.assertIsNone(app._preview_resize_after_id)
        schedule.assert_not_called()

        SentinelScanApp._schedule_preview_resize(app, content_event)
        SentinelScanApp._schedule_preview_resize(app, content_event)
        schedule.assert_called_once_with(40, app._resize_camera_preview)

    def test_preview_fits_frame_with_aspect_ratio_and_preserves_source_pixels(self):
        source = np.zeros((720, 1280, 3), dtype=np.uint8)
        source[:, 640:] = 200
        original = source.copy()
        fitted = SentinelScanApp._fit_preview_frame(source, 640, 360)
        self.assertEqual(fitted.shape, (360, 640, 3))
        self.assertTrue(np.array_equal(source, original))

        smaller = np.zeros((240, 320, 3), dtype=np.uint8)
        original_shape = smaller.shape
        fitted_small = SentinelScanApp._fit_preview_frame(smaller, 640, 360)
        self.assertEqual(fitted_small.shape, (360, 480, 3))
        self.assertEqual(smaller.shape, original_shape)

    def test_live_overlay_boxes_scale_to_preview_coordinates_without_mutation(self):
        detections = ({
            "class": "bottle", "confidence": 0.82, "track_id": 7,
            "status": "tracked", "box_xywh": [320, 180, 160, 240],
        },)
        scaled = SentinelScanApp._scale_detections(detections, (720, 1280), (360, 640))
        self.assertEqual(scaled[0]["box_xywh"], (160, 90, 80, 120))
        self.assertEqual(detections[0]["box_xywh"], [320, 180, 160, 240])

        preview = np.zeros((360, 640, 3), dtype=np.uint8)
        dashboard.VisionWorker._draw_detections(preview, scaled)
        self.assertTrue(np.any(preview))

    def test_preview_renders_the_supplied_newest_frame_with_ai_annotations(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        photo = Mock()
        preview = SimpleNamespace(
            winfo_width=lambda: 656,
            winfo_height=lambda: 376,
            configure=Mock(),
        )
        app = SimpleNamespace(
            camera_preview=preview,
            _active_preview_widget=lambda: preview,
            _fit_preview_frame=SentinelScanApp._fit_preview_frame,
            _scale_detections=SentinelScanApp._scale_detections,
            _preview_photo=None,
            _preview_photo_size=None,
            _render_times=[],
        )
        detection = {"class": "person", "confidence": 0.8,
                     "track_id": 9, "status": "tracked",
                     "box_xywh": [100, 100, 200, 200]}
        with patch.object(dashboard, "_LivePreviewImage", return_value=photo), \
                patch.object(dashboard.VisionWorker, "_draw_detections",
                             wraps=dashboard.VisionWorker._draw_detections) as draw:
            SentinelScanApp._show_preview_frame(app, frame, (detection,))

        draw.assert_called_once()
        self.assertEqual(preview.configure.call_args.kwargs["text"], "")
        self.assertEqual(app._preview_photo_size, (640, 360))

    def test_annotated_view_renders_the_exact_inference_source_frame(self):
        inference_frame = np.full((360, 640, 3), 37, dtype=np.uint8)
        app = SimpleNamespace(
            camera=SimpleNamespace(generation=2, state="RUNNING", RUNNING="RUNNING"),
            _preview_mode="Annotated",
            _show_preview_frame=Mock(),
            preview_age_label=SimpleNamespace(configure=Mock()),
            _set_camera_visual=Mock(),
            camera_change_ratio=None,
            camera_change=None,
            camera_change_time=None,
            camera_streak=0,
            camera_visual_status="INSUFFICIENT VISUAL DATA",
            vision=SimpleNamespace(detector_state="READY · NANODET CPU"),
            vision_result_label=SimpleNamespace(configure=Mock()),
            _capture_time_text=SentinelScanApp._capture_time_text,
            _log_newly_tracked_detections=Mock(),
        )
        result = SimpleNamespace(
            generation=2, sequence=11, captured_at=time.monotonic(),
            annotated_frame=inference_frame, detections=(), error=None,
            brightness_mean=70.0, sharpness_variance=4.0,
            change_ratio=0.0, inference_ms=80.0, captured_wall_time=None,
            processed_at=time.monotonic(), processing_ms=80.0,
        )

        SentinelScanApp._apply_vision_result(app, result)

        app._show_preview_frame.assert_not_called()
        self.assertIs(app._last_vision_result, result)

    def test_annotated_preview_uses_latest_camera_frame_and_tracker_overlays(self):
        source = np.zeros((360, 640, 3), dtype=np.uint8)
        latest = np.ones_like(source)
        detections = ({
            "class": "bottle", "confidence": 0.82, "track_id": 3,
            "status": "tracked", "box_xywh": [50, 60, 80, 140],
        },)
        vision = SimpleNamespace(display_detections=Mock(return_value=detections))
        show = Mock()
        app = SimpleNamespace(
            _last_vision_result=None, _preview_mode="Annotated",
            camera=SimpleNamespace(generation=2), last_frame=latest,
            _last_camera_frame_captured_at=123.0, vision=vision,
            _update_annotated_summary=Mock(),
            _show_preview_frame=show,
        )

        SentinelScanApp._render_selected_preview(app)

        vision.display_detections.assert_called_once_with(123.0, 2)
        show.assert_called_once_with(latest, detections)

    def test_queued_vision_result_is_ignored_after_camera_stops(self):
        show = Mock()
        old_result = object()
        app = SimpleNamespace(
            camera=SimpleNamespace(generation=2, state="STOPPED", RUNNING="RUNNING"),
            _show_preview_frame=show,
            _last_vision_result=old_result,
        )
        result = SimpleNamespace(generation=2, captured_at=time.monotonic())

        SentinelScanApp._apply_vision_result(app, result)

        show.assert_not_called()
        self.assertIs(app._last_vision_result, old_result)

    def test_newly_tracked_ai_events_are_logged_once_per_track(self):
        logged = []
        app = SimpleNamespace(
            _logged_ai_tracks=set(),
            _log=lambda event, details: logged.append((event, details)),
        )
        first = {"class": "bottle", "confidence": 0.81, "track_id": 4,
                 "newly_tracked": True, "persistence": 3}
        second = {"class": "person", "confidence": 0.73, "track_id": 5,
                  "newly_tracked": True, "persistence": 3}

        for detections in ((first,), (first,), (second,)):
            SentinelScanApp._log_newly_tracked_detections(
                app, SimpleNamespace(detections=detections)
            )

        self.assertEqual([event for event, _ in logged], ["AI DETECTION", "AI DETECTION"])
        self.assertEqual(app._logged_ai_tracks, {4, 5})

    def test_repeated_raw_annotated_switches_use_the_same_preview_path(self):
        raw_frame = np.zeros((240, 320, 3), dtype=np.uint8)
        app = SimpleNamespace(
            _preview_mode="Raw", last_frame=raw_frame,
            vision=SimpleNamespace(display_detections=Mock(return_value=())),
            camera=SimpleNamespace(generation=1),
            _last_camera_frame_captured_at=99.0,
            _update_annotated_summary=Mock(),
            preview_age_label=SimpleNamespace(configure=Mock()),
            camera_preview=SimpleNamespace(configure=Mock()),
            _show_preview_frame=Mock(),
        )
        app._render_selected_preview = lambda: SentinelScanApp._render_selected_preview(app)

        for mode in ("Annotated", "Raw", "Annotated", "Raw", "Annotated"):
            SentinelScanApp._set_preview_mode(app, mode)

        self.assertEqual(
            [call.args[0] for call in app._show_preview_frame.call_args_list],
            [raw_frame, raw_frame, raw_frame, raw_frame, raw_frame],
        )

    def test_camera_stop_clears_old_frames_and_observation_status(self):
        preview = SimpleNamespace(configure=Mock())
        preview_age = SimpleNamespace(configure=Mock())
        ai_status = SimpleNamespace(configure=Mock())
        empty_image = object()
        app = SimpleNamespace(
            camera=SimpleNamespace(
                stop=Mock(), generation=8, state="STOPPED", STOPPING="STOPPING"
            ),
            vision=SimpleNamespace(set_generation=Mock()),
            _camera_generation_seen=7,
            _empty_camera_image=empty_image,
            last_frame=np.zeros((4, 4, 3), dtype=np.uint8),
            _last_vision_result=object(), _vision_result_stale=False,
            _preview_photo=object(), _preview_photo_size=(4, 4),
            _logged_ai_tracks={3}, preview_age_label=preview_age,
            vision_result_label=ai_status, camera_preview=preview,
            _preview_widgets=lambda: [preview],
            _set_preview_message=lambda text, image=None: (
                SentinelScanApp._set_preview_message(app, text, image)
            ),
            camera_change=True, camera_change_time=1.0, camera_streak=2,
            camera_visual_status="POSSIBLE VISUAL CHANGE",
            _set_camera_visual=Mock(), _refresh_status_ui=Mock(),
            _refresh_camera_buttons=Mock(), _refresh_fusion=Mock(),
        )
        app._clear_camera_observation = lambda status: SentinelScanApp._clear_camera_observation(
            app, status
        )

        SentinelScanApp._stop_camera(app)

        self.assertIsNone(app.last_frame)
        self.assertIsNone(app._last_vision_result)
        self.assertTrue(app._vision_result_stale)
        self.assertIsNone(app._preview_photo)
        self.assertEqual(app._logged_ai_tracks, set())
        self.assertEqual(ai_status.configure.call_args.kwargs["text"],
                         "AI observation cleared · camera stopped")
        self.assertEqual(preview.configure.call_args.kwargs["text"], "Releasing camera…")
        self.assertIs(preview.configure.call_args.kwargs["image"], empty_image)

    def test_expand_opens_only_preview_window_and_restore_reuses_camera_widget(self):
        camera_box = SimpleNamespace(grid_rowconfigure=Mock(return_value={"minsize": 0}))
        preview = SimpleNamespace(
            grid_info=Mock(return_value={"row": 1, "column": 0, "sticky": "ew",
                                         "padx": 10, "pady": (0, 4), "in": camera_box}),
            winfo_height=Mock(return_value=360), grid_remove=Mock(),
            configure=Mock(), grid=Mock(),
        )
        window = SimpleNamespace(
            title=Mock(), geometry=Mock(), minsize=Mock(), protocol=Mock(),
            bind=Mock(), destroy=Mock(),
        )
        expanded_preview = SimpleNamespace(pack=Mock(), bind=Mock(), configure=Mock())
        app = SimpleNamespace(
            _camera_expanded=False, _camera_preview_grid_options=None,
            _camera_preview_row_minsize=None, camera_box=camera_box,
            camera_preview=preview, _expanded_camera_window=None,
            _expanded_camera_preview=None, _preview_photo=object(),
            _preview_resize_event_sizes={},
            _preview_photo_size=(640, 360), last_frame=np.zeros((480, 640, 3)),
            _empty_camera_image=object(),
            _toggle_camera_expand=lambda: SentinelScanApp._toggle_camera_expand(app),
            expand_camera_button=SimpleNamespace(configure=Mock()),
            _preview_mode="Raw", _set_preview_mode=Mock(),
            _preview_widgets=lambda: [preview, expanded_preview],
            _set_preview_message=lambda text, image=None: SentinelScanApp._set_preview_message(
                app, text, image
            ),
            _render_selected_preview=Mock(), _schedule_preview_resize=Mock(),
        )

        with patch.object(dashboard.ctk, "CTkToplevel", return_value=window), \
                patch.object(dashboard.ctk, "CTkLabel", return_value=expanded_preview) as label:
            SentinelScanApp._toggle_camera_expand(app)

            self.assertTrue(app._camera_expanded)
            preview.grid_remove.assert_called_once()
            window.geometry.assert_called_once_with("1000x650")
            window.protocol.assert_called_once_with("WM_DELETE_WINDOW", app._toggle_camera_expand)
            expanded_preview.pack.assert_called_once_with(
                fill="both", expand=True, padx=8, pady=8
            )
            label.assert_called_once()
            self.assertIs(app._expanded_camera_preview, expanded_preview)
            self.assertEqual(app.expand_camera_button.configure.call_args.kwargs["text"],
                             "RESTORE")
            self.assertIsNone(app._preview_photo)
            app._render_selected_preview.assert_called_once()
            self.assertEqual(app._schedule_preview_resize.call_count, 1)

            SentinelScanApp._toggle_camera_expand(app)

        preview.grid.assert_called_once_with(
            row=1, column=0, sticky="ew", padx=10, pady=(0, 4)
        )
        window.destroy.assert_called_once()
        self.assertEqual(app.expand_camera_button.configure.call_args.kwargs["text"], "EXPAND")
        self.assertFalse(app._camera_expanded)
        app._set_preview_mode.assert_called_once_with("Raw")
        self.assertEqual(app._schedule_preview_resize.call_count, 2)

    def test_live_overlay_expires_by_age_and_camera_generation(self):
        detection = {"class": "person", "confidence": 0.7, "box_xywh": [1, 2, 3, 4]}
        result = SimpleNamespace(captured_at=10.0, generation=4, detections=(detection,))
        self.assertEqual(SentinelScanApp._fresh_overlay_detections(result, 4, 11.0), (detection,))
        self.assertEqual(SentinelScanApp._fresh_overlay_detections(result, 4, 11.6), ())
        self.assertEqual(SentinelScanApp._fresh_overlay_detections(result, 5, 10.1), ())

    def test_tracked_detection_updates_display_and_does_not_stop_or_save(self):
        camera = SimpleNamespace(generation=3, state="RUNNING", RUNNING="RUNNING", stop=Mock())
        logged = []
        label = SimpleNamespace(configure=Mock())
        app = SimpleNamespace(
            camera=camera,
            _last_vision_result=None,
            _vision_result_stale=False,
            _preview_mode="Raw",
            _frame_quality=None,
            camera_change_ratio=None,
            camera_streak=0,
            camera_change=None,
            camera_change_time=None,
            camera_visual_status="INSUFFICIENT VISUAL DATA",
            _set_camera_visual=Mock(),
            _capture_time_text=SentinelScanApp._capture_time_text,
            vision=SimpleNamespace(detector_state="READY · NANODET CPU"),
            _logged_ai_tracks=set(),
            _log=lambda event, details: logged.append((event, details)),
            vision_result_label=label,
        )
        app._log_newly_tracked_detections = lambda result: (
            SentinelScanApp._log_newly_tracked_detections(app, result)
        )
        detection = {
            "class": "person", "confidence": 0.74, "track_id": 12,
            "status": "tracked", "persistence": 3, "newly_tracked": True,
        }
        bottle_a = {"class": "bottle", "confidence": 0.71, "track_id": 13,
                    "status": "candidate", "newly_tracked": False}
        bottle_b = {"class": "bottle", "confidence": 0.68, "track_id": 14,
                    "status": "candidate", "newly_tracked": False}
        result = SimpleNamespace(
            captured_at=time.monotonic(), processed_at=time.monotonic(),
            generation=3, sequence=7, captured_wall_time=None,
            change_ratio=0.0, brightness_mean=None, sharpness_variance=None,
            inference_ms=42.0, processing_ms=42.0, error=None,
            detections=(detection, bottle_a, bottle_b), annotated_frame=None,
        )
        with patch.object(dashboard.cv2, "imwrite") as save_image:
            SentinelScanApp._apply_vision_result(app, result)

        self.assertEqual(camera.state, "RUNNING")
        camera.stop.assert_not_called()
        save_image.assert_not_called()
        self.assertEqual(app._logged_ai_tracks, {12})
        self.assertEqual(logged[0][0], "AI DETECTION")
        self.assertNotIn("image=", logged[0][1])
        self.assertIn("3 objects", label.configure.call_args.kwargs["text"])
        self.assertIn("person x1", label.configure.call_args.kwargs["text"])
        self.assertIn("bottle x2", label.configure.call_args.kwargs["text"])

    def test_fusion_event_logging_does_not_save_an_image(self):
        logged = []
        app = SimpleNamespace(
            baseline_recording=False,
            baseline=SimpleNamespace(values={}),
            baseline_status_label=SimpleNamespace(configure=Mock()),
            visual_status_label=SimpleNamespace(configure=Mock()),
            camera_change=None,
            ultrasonic_change=True,
            ultrasonic_change_time=time.monotonic(),
            camera_change_time=None,
            camera_visual_status="INSUFFICIENT VISUAL DATA",
            camera_change_ratio=None,
            fusion_label=SimpleNamespace(configure=Mock()),
            evidence_label=SimpleNamespace(configure=Mock()),
            fusion_event_gate=SimpleNamespace(should_emit=lambda _key, _now: True),
            angle=90,
            distance=25.0,
            _log=lambda event, details: logged.append((event, details)),
        )
        with patch.object(dashboard.cv2, "imwrite") as save_image:
            SentinelScanApp._refresh_fusion(app)

        save_image.assert_not_called()
        self.assertEqual(len(logged), 1)
        self.assertIn("ULTRASONIC-ONLY OBSERVATION", logged[0][0])
        self.assertNotIn("image=", logged[0][1])

    def test_sensor_event_result_is_logged_with_unconfirmed_association(self):
        from types import SimpleNamespace

        result = SimpleNamespace(
            event_id="event_abc123", status="VISUAL_IDENTIFICATION_UNCONFIRMED",
            details='{"visual_association":"VISUAL_IDENTIFICATION_UNCONFIRMED"}',
            error=None, capture_count=5, model="NanoDet-Plus 416",
            inference_ms=45.0, processing_ms=390.0, sharpness=22.5,
            detections=({"class": "bottle", "confidence": 0.8},),
            original_path="data/images/sensor_events/original.jpg",
            annotated_path="data/images/sensor_events/annotated.jpg",
        )
        app = SentinelScanApp.__new__(SentinelScanApp)
        app.sensor_event_vision = SimpleNamespace(
            status="VISUAL_IDENTIFICATION_UNCONFIRMED",
            drain_results=lambda: [result],
        )
        app._sensor_event_active_id = result.event_id
        app._sensor_event_status_seen = "ANALYZING SENSOR IMAGE"
        app.evidence_label = Mock()
        app._log = Mock()

        SentinelScanApp._poll_sensor_vision_results(app)

        self.assertEqual(app._log.call_args.args[0],
                         "VISUAL_IDENTIFICATION_UNCONFIRMED")
        self.assertEqual(app._log.call_args.kwargs["event_id"], result.event_id)
        self.assertEqual(app._log.call_args.kwargs["source"], "ultrasonic")
        self.assertIn("bottle 80%", app.evidence_label.configure.call_args.kwargs["text"])
        self.assertIsNone(app._sensor_event_active_id)

    def test_only_new_arduino_detection_transition_queues_sensor_capture(self):
        app = SentinelScanApp.__new__(SentinelScanApp)
        app.hardware_event_tracker = dashboard.HardwareEventTracker()
        app.detection_total = 0
        app.card_values = {"DETECTIONS": Mock()}
        app.radar = Mock()
        app.angle = 95
        app.distance = 21.5
        app._log = Mock()
        app.evidence_label = Mock()
        app.sensor_event_vision = Mock()
        app.sensor_event_vision.submit.return_value = True
        app._sensor_event_active_id = None
        app._sensor_event_status_seen = "WAITING FOR SENSOR"

        self.assertTrue(SentinelScanApp._handle_confirmed_hardware_detection(app))
        self.assertFalse(SentinelScanApp._handle_confirmed_hardware_detection(app))

        self.assertEqual(app.detection_total, 1)
        app.sensor_event_vision.submit.assert_called_once()
        app.radar.trigger_detection.assert_called_once_with()
        self.assertEqual(app._log.call_args.args[0], "OBJECT DETECTED")
        self.assertEqual(app._log.call_args.kwargs["source"], "ultrasonic")

    def test_event_history_detail_renders_original_and_annotated_images(self):
        import json

        with tempfile.TemporaryDirectory() as directory:
            original = Path(directory) / "original.jpg"
            annotated = Path(directory) / "annotated.jpg"
            frame = np.full((24, 32, 3), 60, dtype=np.uint8)
            cv2.imwrite(str(original), frame)
            cv2.rectangle(frame, (2, 2), (20, 18), (0, 255, 0), 2)
            cv2.imwrite(str(annotated), frame)
            app = SentinelScanApp.__new__(SentinelScanApp)
            window = SimpleNamespace()
            app._new_view = Mock(return_value=window)
            metadata = json.dumps({"original_image": str(original),
                                   "annotated_image": str(annotated)})
            with patch.object(dashboard.ctk, "CTkLabel", return_value=Mock()) as label, \
                 patch.object(dashboard.ctk, "CTkFrame", return_value=Mock()), \
                 patch.object(dashboard.ctk, "CTkImage", side_effect=lambda **_kwargs: object()) as photo:
                SentinelScanApp._show_event_detail(
                    app, ("2026-11-26 12:00:00", "VISUAL IDENTIFICATION_UNCONFIRMED", metadata)
                )

        self.assertEqual(photo.call_count, 2)
        self.assertEqual(label.call_count, 3)
        self.assertEqual(len(window._evidence_photos), 2)

    def test_manual_capture_saves_exactly_one_current_reference_image(self):
        frame = np.zeros((24, 32, 3), dtype=np.uint8)
        frame[:, 12:] = (10, 90, 220)
        captured = []
        app = SimpleNamespace(
            camera=SimpleNamespace(state="RUNNING", RUNNING="RUNNING"),
            last_frame=frame,
            vision=SimpleNamespace(set_reference=lambda image: captured.append(image.copy())),
            _last_camera_frame_captured_wall_time=time.time(),
            _reference_capture_executor=ThreadPoolExecutor(max_workers=1),
            _reference_capture_results=queue.Queue(maxsize=1),
            _reference_capture_pending=False,
            camera_streak=1,
            _set_camera_visual=Mock(),
            _log=Mock(),
            _refresh_fusion=Mock(),
            _refresh_camera_buttons=Mock(),
            _write_reference_image=SentinelScanApp._write_reference_image,
            _reference_capture_completed=lambda future, captured_at: (
                SentinelScanApp._reference_capture_completed(app, future, captured_at)
            ),
        )

        with tempfile.TemporaryDirectory() as directory:
            image_dir = Path(directory) / "images"
            reference_file = image_dir / "visual_reference.jpg"
            with patch.object(dashboard, "REFERENCE_IMAGE_FILE", reference_file):
                try:
                    SentinelScanApp._capture_reference(app)
                    app._reference_capture_future.result(timeout=3)
                    SentinelScanApp._poll_reference_capture_result(app)
                    saved = list(image_dir.glob("*.jpg"))
                    self.assertEqual(saved, [reference_file])
                    actual = cv2.imread(str(reference_file))
                finally:
                    app._reference_capture_executor.shutdown(wait=True)

        self.assertEqual(actual.shape, frame.shape)
        self.assertLess(float(np.mean(np.abs(actual.astype(np.int16) - frame.astype(np.int16)))), 8.0)
        self.assertEqual(len(captured), 1)
        self.assertTrue(np.array_equal(captured[0], frame))
        app._log.assert_called_once()
        self.assertFalse(app._reference_capture_pending)


if __name__ == "__main__":
    unittest.main()
