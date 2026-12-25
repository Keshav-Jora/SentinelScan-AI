"""SentinelScan desktop dashboard."""
import logging
import random
import queue
import json
import re
import threading
import time
from logging.handlers import RotatingFileHandler
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from uuid import uuid4

import customtkinter as ctk
import tkinter as tk
from tkinter import messagebox
from PIL import Image
import cv2

from config import (
    APP_NAME, APP_VERSION,
    DETECTION_DISTANCE_CM, RESET_DISTANCE_CM,
    REFERENCE_IMAGE_FILE, OBJECT_DETECTOR_MODEL, DATA_DIR,
    VISUAL_CHANGE_THRESHOLD,
    FUSION_WINDOW_SECONDS, EVENT_DEBOUNCE_SECONDS,
    WINDOW_WIDTH, WINDOW_HEIGHT, MIN_WIDTH, MIN_HEIGHT, COLORS,
    CAMERA_RENDER_FPS,
    VISION_RESULT_STALE_SECONDS, VISION_OVERLAY_MAX_AGE_SECONDS,
    SERIAL_TELEMETRY_TIMEOUT,
    SERIAL_RECONNECT_DELAYS_SECONDS, RADAR_ANGLE_DISTANCE_MAX_GAP_SECONDS,
)
from event_manager import EventManager
from radar import RadarDisplay
from serial_manager import SerialManager
from camera_manager import CameraManager
from vision_worker import VisionWorker
from sensor_logic import (UltrasonicBaseline, classify_fusion,
                          observations_within_window, parse_serial_message,
                          DemoDetectionTracker, HardwareEventTracker,
                          FusionEventGate)
from resource_monitor import ResourceMonitor
from settings_manager import RESOLUTIONS, SettingsStore
from telemetry_status import TelemetryStatus
from sensor_event_worker import SensorEventVisionWorker


ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


def _configure_logging():
    """Keep concise serial/radar diagnostics in the local data directory."""
    if logging.getLogger().handlers:
        return
    try:
        log_dir = DATA_DIR / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_dir / "sentinelscan.log", maxBytes=1_000_000,
            backupCount=2, encoding="utf-8",
        )
        handlers = [file_handler, logging.StreamHandler()]
    except OSError:
        handlers = [logging.StreamHandler()]
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(threadName)s %(message)s",
        handlers=handlers,
    )


class _LivePreviewImage(ctk.CTkImage):
    """Reuse scaled Tk photos so preview refreshes do not rebuild them per frame."""

    def update_frame(self, image, widget_scaling, appearance_mode):
        self._light_image = image
        self._dark_image = image
        active = (self._scaled_dark_photo_images if appearance_mode == "dark"
                  else self._scaled_light_photo_images)
        inactive = (self._scaled_light_photo_images if appearance_mode == "dark"
                    else self._scaled_dark_photo_images)
        scaled_size = self._get_scaled_size(widget_scaling)
        photo = active.get(scaled_size)
        if photo is None:
            active.clear()
            inactive.clear()
            return False
        target_size = (photo.width(), photo.height())
        scaled = image if image.size == target_size else image.resize(
            target_size, Image.Resampling.BILINEAR
        )
        photo.paste(scaled)
        # Keep only the live display cache. Old DPI sizes and the inactive
        # appearance will be recreated from the next frame if they are needed.
        active.clear()
        active[scaled_size] = photo
        inactive.clear()
        return True


class SentinelScanApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        # CTkLabel's image=None option does not clear its underlying Tk image.
        # Keep an empty image alive as a safe detach target during camera stop.
        empty_image = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
        self._empty_camera_image = ctk.CTkImage(
            light_image=empty_image, dark_image=empty_image, size=(1, 1)
        )
        self.title(f"{APP_NAME} | Monitoring Console")
        self.geometry(f"{WINDOW_WIDTH}x{WINDOW_HEIGHT}")
        self.minsize(MIN_WIDTH, MIN_HEIGHT)
        self.configure(fg_color=COLORS["background"])

        self.settings_store = SettingsStore()
        self.settings = self.settings_store.load()
        if self.settings_store.last_error:
            logging.error(self.settings_store.last_error)
        self.serial = SerialManager()
        self.connect_results = queue.Queue()
        self.events = EventManager()
        self.resource_monitor = ResourceMonitor()
        width, height = RESOLUTIONS[self.settings["camera_resolution"]]
        self.camera = CameraManager(
            camera_index=self.settings["camera_index"], width=width, height=height
        )
        self._reference_capture_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="SentinelScanReferenceWriter"
        )
        self._reference_capture_results = queue.Queue(maxsize=1)
        self._reference_capture_pending = False
        from config import (VISION_BALANCED_FPS, VISION_LOW_RESOURCE_FPS,
                            VISION_QUALITY_FPS)
        initial_fps = {
            "Low Resource": VISION_LOW_RESOURCE_FPS,
            "Light": VISION_LOW_RESOURCE_FPS,
            "Balanced": VISION_BALANCED_FPS,
            "Quality": VISION_QUALITY_FPS,
        }[self.settings["performance_mode"]]
        self.vision = VisionWorker(
            model_path=OBJECT_DETECTOR_MODEL, process_fps=initial_fps,
            nms_threshold=self.settings["nms_threshold"],
            allowed_classes=self.settings["allowed_classes"],
            min_box_area_ratio=self.settings["min_box_area_ratio"],
            class_confidence_thresholds=self.settings["class_confidence_thresholds"],
            include_annotated_frame=False,
        )
        self.vision.set_confidence(self.settings["confidence"])
        self.vision.set_performance_mode(self.settings["performance_mode"])
        self.sensor_event_vision = SensorEventVisionWorker(
            self.camera, self.vision
        )
        self.telemetry = TelemetryStatus()
        self._sensor_event_active_id = None
        self._sensor_event_status_seen = self.sensor_event_vision.status
        self.baseline = UltrasonicBaseline()
        self.reference_frame = cv2.imread(str(REFERENCE_IMAGE_FILE)) if REFERENCE_IMAGE_FILE.exists() else None
        self.vision.set_reference(self.reference_frame)
        self.last_frame = None
        self._last_camera_frame_captured_at = None
        self._last_camera_frame_captured_wall_time = None
        self.camera_change = None
        self.camera_change_time = None
        self.camera_visual_status = "INSUFFICIENT VISUAL DATA"
        self.camera_change_ratio = None
        self.ultrasonic_change = None
        self.ultrasonic_change_time = None
        self.camera_streak = 0
        self.ultrasonic_streak = 0
        self.fusion_event_gate = FusionEventGate(EVENT_DEBOUNCE_SECONDS)
        self.baseline_recording = False
        self._preview_photo = None
        self._preview_photo_size = None
        # Start in the newest-frame view so camera motion never waits on AI.
        # Annotated mode remains available for source-synchronized detections.
        self._preview_mode = "Raw"
        self._last_vision_result = None
        self._vision_result_stale = False
        self._frame_quality = None
        self._camera_sequence = 0
        self._camera_generation_seen = self.camera.generation
        self._render_times = []
        self._render_durations_ms = deque(maxlen=60)
        self._conversion_durations_ms = deque(maxlen=60)
        self._display_durations_ms = deque(maxlen=60)
        self._annotation_durations_ms = deque(maxlen=60)
        self._camera_callback_lags_ms = deque(maxlen=60)
        self._camera_callback_due_at = None
        self._preview_resize_after_id = None
        self._preview_resize_event_sizes = {}
        self._preview_source_shape = None
        self.demo_active = False
        self.connecting = False
        self._serial_connected_at = None
        self._serial_reconnecting = False
        self._serial_reconnect_attempt = 0
        self._serial_reconnect_after_id = None
        self.hardware_connected = False
        self.closing = False
        self.distance = None
        self.angle = 90
        self.last_distance_at = None
        self.last_angle_at = None
        self.detection_total = 0
        self.minimum_distance = None
        self.demo_detection = DemoDetectionTracker()
        self.hardware_event_tracker = HardwareEventTracker()
        self.demo_close_remaining = 0
        self.demo_angle = 20
        self.demo_direction = 1
        self.demo_after_id = None
        self.serial_after_id = None
        self.camera_after_id = None
        self.radar_after_id = None
        self.clock_after_id = None
        self.layout_after_id = None
        self._stacked_layout = None
        self._last_camera_state = self.camera.state
        self._camera_error_logged = None
        self._last_serial_drop_count = 0
        self._logged_ai_tracks = set()
        self._camera_expanded = False
        self._camera_preview_grid_options = None
        self._camera_preview_row_minsize = None
        self._expanded_camera_window = None
        self._expanded_camera_preview = None
        self._view_windows = set()
        self._active_section = "Overview"
        self._resource_history = deque(maxlen=120)
        self._resource_history_sample_at = 0.0
        self._camera_ui_metrics_refresh_at = 0.0
        self._preview_photo = None

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_sidebar()
        self._build_main()
        self.vision.start()
        self._load_event_timeline()
        self._log("SYSTEM", f"{APP_NAME} v{APP_VERSION} initialized")
        if self.settings_store.last_error:
            self._log("SETTINGS", self.settings_store.last_error)
        self._refresh_status_ui()
        self._refresh_clock()
        self.serial_after_id = self.after(100, self._poll_serial)
        self.camera_after_id = self.after(50, self._update_camera_ui)
        self.radar_after_id = self.after(50, self._animate_radar)
        self.protocol("WM_DELETE_WINDOW", self._close)

    def _build_sidebar(self):
        side = ctk.CTkFrame(self, width=190, corner_radius=0, fg_color=COLORS["sidebar"])
        side.grid(row=0, column=0, sticky="nsew")
        side.grid_propagate(False)
        brand = ctk.CTkFrame(side, fg_color="transparent")
        brand.pack(fill="x", padx=16, pady=(24, 24))
        ctk.CTkLabel(brand, text="SS", width=38, height=38, corner_radius=11,
                     fg_color=COLORS["green"], text_color=COLORS["background"],
                     font=("Segoe UI", 14, "bold")).pack(side="left")
        brand_copy = ctk.CTkFrame(brand, fg_color="transparent")
        brand_copy.pack(side="left", padx=(10, 0))
        ctk.CTkLabel(brand_copy, text="SENTINELSCAN", font=("Segoe UI", 13, "bold"),
                     text_color=COLORS["text"]).pack(anchor="w")
        ctk.CTkLabel(brand_copy, text="MONITORING CONSOLE", font=("Segoe UI", 8),
                     text_color=COLORS["muted"]).pack(anchor="w", pady=(2, 0))
        ctk.CTkLabel(side, text="WORKSPACE", font=("Segoe UI", 9, "bold"),
                     text_color=COLORS["muted"]).pack(anchor="w", padx=18, pady=(4, 8))
        self.nav_buttons = {}
        for label, icon, command in (
            ("Overview", "⌂", self._show_overview),
            ("Live Vision", "◉", self._focus_live_vision),
            ("Spatial Radar", "◎", self._focus_radar),
            ("Sensor Intelligence", "⌁", self._focus_sensor_intelligence),
            ("AI Diagnostics", "◇", self._show_ai_diagnostics),
            ("Event History", "≡", self._show_events),
            ("Analytics", "▥", self._show_analytics),
            ("Settings", "⚙", self._show_settings),
        ):
            button = ctk.CTkButton(
                side, text=f"{icon}    {label}", anchor="w", height=40,
                corner_radius=9, fg_color="transparent",
                hover_color=COLORS["panel_alt"], text_color=COLORS["muted"],
                border_width=0, border_color=COLORS["green"], command=command,
            )
            button.pack(fill="x", padx=10, pady=3)
            self.nav_buttons[label] = button
        self._set_active_nav("Overview")
        ctk.CTkFrame(side, height=1, fg_color=COLORS["border"]).pack(fill="x", padx=15, pady=16)
        ctk.CTkLabel(side, text="LOCAL SESSION", font=("Segoe UI", 9, "bold"),
                     text_color=COLORS["muted"]).pack(anchor="w", padx=18, pady=(0, 3))
        self.sidebar_status = ctk.CTkLabel(side, text="IDLE", text_color=COLORS["muted"],
                                           font=("Segoe UI", 10, "bold"))
        self.sidebar_status.pack(anchor="w", padx=18, pady=(0, 16), side="bottom")

    def _set_active_nav(self, section):
        self._active_section = section
        for label, button in getattr(self, "nav_buttons", {}).items():
            active = label == section
            button.configure(
                fg_color=COLORS["panel_alt"] if active else "transparent",
                text_color=COLORS["violet"] if active else COLORS["muted"],
                border_width=1 if active else 0,
            )

    def _build_main(self):
        main = ctk.CTkFrame(self, fg_color="transparent")
        main.grid(row=0, column=1, sticky="nsew", padx=(18, 20), pady=(12, 14))
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(1, weight=1)
        self.main = main

        header = ctk.CTkFrame(main, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        header.grid_columnconfigure(0, weight=1)
        title_box = ctk.CTkFrame(header, fg_color="transparent")
        title_box.grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(title_box, text="Spatial intelligence", font=("Segoe UI", 24, "bold"),
                     text_color=COLORS["text"]).pack(anchor="w")
        ctk.CTkLabel(title_box, text="Sensor telemetry · visual observation · local evidence",
                     font=("Segoe UI", 10), text_color=COLORS["muted"]).pack(anchor="w", pady=(2, 0))
        header_right = ctk.CTkFrame(header, fg_color="transparent")
        header_right.grid(row=0, column=1, sticky="e")
        self.clock = ctk.CTkLabel(header_right, text="", font=("Segoe UI", 10),
                                  text_color=COLORS["muted"])
        self.clock.pack(anchor="e", pady=(0, 5))
        badges = ctk.CTkFrame(header_right, fg_color="transparent")
        badges.pack(anchor="e")
        self.mode_badge = self._make_badge(badges, "IDLE", COLORS["muted"])
        self.arduino_badge = self._make_badge(badges, "PORT CLOSED", COLORS["muted"])
        self.telemetry_badge = self._make_badge(badges, "AWAITING TELEMETRY", COLORS["amber"])
        self.camera_badge = self._make_badge(badges, "CAMERA STOPPED", COLORS["muted"])
        self.ai_badge = self._make_badge(badges, "AI STARTING", COLORS["muted"])
        for index, badge in enumerate((self.mode_badge, self.arduino_badge,
                                       self.telemetry_badge, self.camera_badge, self.ai_badge)):
            badge.pack(side="left", padx=(0 if index == 0 else 4, 0))

        action_bar = ctk.CTkFrame(header, fg_color=COLORS["panel"], corner_radius=9,
                                  border_width=1, border_color=COLORS["border"])
        action_bar.grid(row=1, column=0, columnspan=2, sticky="e", pady=(8, 0))
        self.demo_button = ctk.CTkButton(
            action_bar, text="START DEMO", width=108, height=30, corner_radius=7,
            fg_color=COLORS["panel_alt"], hover_color=COLORS["border"],
            text_color=COLORS["amber"], command=self._toggle_demo,
        )
        self.demo_button.pack(side="left", padx=(7, 3), pady=5)
        self.connect_button = ctk.CTkButton(
            action_bar, text="CONNECT ARDUINO", width=138, height=30, corner_radius=7,
            fg_color=COLORS["blue"], hover_color=COLORS["cyan"],
            text_color=COLORS["background"], command=self._connect,
        )
        self.connect_button.pack(side="left", padx=3, pady=5)
        self.disconnect_button = ctk.CTkButton(
            action_bar, text="DISCONNECT", width=100, height=30, corner_radius=7,
            fg_color=COLORS["panel_alt"], hover_color=COLORS["border"],
            text_color=COLORS["text"], command=self._disconnect,
        )
        self.disconnect_button.pack(side="left", padx=(3, 7), pady=5)

        self.content = ctk.CTkScrollableFrame(
            main, fg_color="transparent", corner_radius=0,
            scrollbar_button_color=COLORS["border"],
            scrollbar_button_hover_color=COLORS["muted"],
        )
        self.content.grid(row=1, column=0, sticky="nsew")
        self.content.bind("<Configure>", self._schedule_preview_resize, add="+")
        # The live view is the primary workspace; sensor geometry remains
        # visible beside it at desktop widths and below it on narrow windows.
        self.content.grid_columnconfigure(0, weight=6, uniform="overview")
        self.content.grid_columnconfigure(1, weight=4, uniform="overview")

        cards = ctk.CTkFrame(self.content, fg_color="transparent")
        cards.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        for index in range(4):
            cards.grid_columnconfigure(index, weight=1, uniform="metrics")
        self.card_values = {}
        self.card_subtitles = {}
        card_specs = (
            ("CURRENT DISTANCE", "-- cm", COLORS["cyan"]),
            ("SCAN ANGLE", "--°", COLORS["text"]),
            ("DETECTIONS", "0", COLORS["amber"]),
            ("SYSTEM HEALTH", "IDLE", COLORS["muted"]),
        )
        for index, (name, initial, color) in enumerate(card_specs):
            card = ctk.CTkFrame(cards, fg_color=COLORS["panel"], corner_radius=10,
                                border_width=1, border_color=COLORS["border"])
            card.grid(row=0, column=index, sticky="ew", padx=(0 if index == 0 else 5, 5))
            ctk.CTkLabel(card, text=name, font=("Segoe UI", 9, "bold"),
                         text_color=COLORS["muted"]).pack(anchor="w", padx=13, pady=(9, 2))
            value = ctk.CTkLabel(card, text=initial, font=("Segoe UI", 19, "bold"), text_color=color)
            value.pack(anchor="w", padx=13, pady=(0, 0))
            subtitle = ctk.CTkLabel(card, text="Awaiting live data", font=("Segoe UI", 8),
                                    text_color=COLORS["muted"])
            subtitle.pack(anchor="w", padx=13, pady=(1, 8))
            self.card_values[name] = value
            self.card_subtitles[name] = subtitle

        self.radar_panel = ctk.CTkFrame(self.content, fg_color=COLORS["panel"], corner_radius=12,
                                        border_width=1, border_color=COLORS["border"])
        self.radar_panel.grid(row=1, column=1, sticky="nsew", padx=(5, 0), pady=4)
        self.radar_panel.grid_rowconfigure(1, weight=1)
        self.radar_panel.grid_columnconfigure(0, weight=1)
        radar_header = ctk.CTkFrame(self.radar_panel, fg_color="transparent")
        radar_header.grid(row=0, column=0, sticky="ew", padx=14, pady=(10, 1))
        ctk.CTkLabel(radar_header, text="SPATIAL RADAR", font=("Segoe UI", 11, "bold"),
                     text_color=COLORS["text"]).pack(side="left")
        self.radar_readout = ctk.CTkLabel(radar_header, text="WAITING FOR SENSOR",
                                          font=("Segoe UI", 8, "bold"), text_color=COLORS["muted"])
        self.radar_readout.pack(side="right")
        self.radar = RadarDisplay(self.radar_panel)
        self.radar.set_max_range(self.settings["radar_max_range_cm"])
        self.radar.widget.grid(row=1, column=0, sticky="nsew", padx=5, pady=(0, 2))
        radar_controls = ctk.CTkFrame(self.radar_panel, fg_color="transparent")
        radar_controls.grid(row=2, column=0, sticky="ew", padx=9, pady=(0, 3))
        self.radar_display_button = ctk.CTkButton(
            radar_controls, text="PAUSE DISPLAY", width=112, height=25,
            fg_color=COLORS["panel_alt"], hover_color=COLORS["border"],
            text_color=COLORS["text"], command=self._toggle_radar_display,
        )
        self.radar_display_button.pack(side="left", padx=(0, 4))
        self.radar_clear_button = ctk.CTkButton(
            radar_controls, text="CLEAR TRAIL", width=92, height=25,
            fg_color=COLORS["panel_alt"], hover_color=COLORS["border"],
            text_color=COLORS["text"], command=self._clear_radar_history,
        )
        self.radar_clear_button.pack(side="left", padx=4)
        self.radar_display_status = ctk.CTkLabel(
            radar_controls, text="LIVE", font=("Segoe UI", 8, "bold"),
            text_color=COLORS["muted"],
        )
        self.radar_display_status.pack(side="left", padx=5)
        self.radar_direction_label = ctk.CTkLabel(
            radar_controls, text="SWEEP: ?", font=("Segoe UI", 8, "bold"),
            text_color=COLORS["cyan"],
        )
        self.radar_direction_label.pack(side="right", padx=3)
        self._radar_direction_text = None
        ctk.CTkLabel(self.radar_panel, text="Cyan: hardware · amber: demo · fading trail: 5 s · measured range/servo angle only",
                     font=("Segoe UI", 8), text_color=COLORS["muted"]).grid(
                         row=3, column=0, sticky="w", padx=14, pady=(0, 8))

        self.camera_box = ctk.CTkFrame(self.content, fg_color=COLORS["panel"], corner_radius=12,
                                       border_width=1, border_color=COLORS["border"])
        self.camera_box.grid(row=1, column=0, sticky="nsew", padx=(0, 5), pady=4)
        self.camera_box.grid_columnconfigure(0, weight=1)
        camera_header = ctk.CTkFrame(self.camera_box, fg_color="transparent")
        self.camera_header = camera_header
        camera_header.grid(row=0, column=0, sticky="ew", padx=12, pady=(9, 4))
        camera_header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(camera_header, text="LIVE CAMERA EVIDENCE", font=("Segoe UI", 11, "bold"),
                     text_color=COLORS["text"]).pack(side="left")
        self.camera_state_label = ctk.CTkLabel(camera_header, text="STOPPED",
                                               font=("Segoe UI", 8, "bold"), text_color=COLORS["muted"])
        self.camera_state_label.pack(side="right")
        self.expand_camera_button = ctk.CTkButton(
            camera_header, text="EXPAND", width=72, height=25, corner_radius=7,
            fg_color=COLORS["panel_alt"], hover_color=COLORS["border"],
            text_color=COLORS["text"], command=self._toggle_camera_expand,
        )
        self.expand_camera_button.pack(side="right", padx=(0, 8))
        self.camera_preview = ctk.CTkLabel(
            self.camera_box, text="Camera stopped", width=640, height=360,
            fg_color=COLORS["radar_bg"], text_color=COLORS["muted"], corner_radius=8,
            font=("Segoe UI", 10),
        )
        self.camera_preview.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 4))
        self.camera_preview.bind("<Configure>", self._schedule_preview_resize, add="+")
        preview_tools = ctk.CTkFrame(self.camera_box, fg_color="transparent")
        preview_tools.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 3))
        preview_tools.grid_columnconfigure(0, weight=1)
        self.preview_mode_button = ctk.CTkSegmentedButton(
            preview_tools, values=["Annotated", "Raw"], command=self._set_preview_mode,
            selected_color=COLORS["blue"], selected_hover_color=COLORS["blue"],
            unselected_color=COLORS["panel_alt"], unselected_hover_color=COLORS["border"],
            text_color=COLORS["text"], height=26,
        )
        self.preview_mode_button.set("Raw")
        self.preview_mode_button.pack(side="left")
        self.preview_age_label = ctk.CTkLabel(
            preview_tools, text="LIVE CAMERA PREVIEW", font=("Segoe UI", 8, "bold"),
            text_color=COLORS["muted"],
        )
        self.preview_age_label.pack(side="right")
        self.camera_visual_label = ctk.CTkLabel(
            self.camera_box, text="INSUFFICIENT VISUAL DATA", font=("Segoe UI", 8, "bold"),
            text_color=COLORS["muted"], anchor="w",
        )
        self.camera_visual_label.grid(row=3, column=0, sticky="ew", padx=12, pady=(1, 3))
        self.vision_result_label = ctk.CTkLabel(
            self.camera_box, text="Object detector starting…", font=("Segoe UI", 8),
            text_color=COLORS["muted"], anchor="w",
        )
        self.vision_result_label.grid(row=4, column=0, sticky="ew", padx=12, pady=(0, 2))
        self.camera_diagnostics_label = ctk.CTkLabel(
            self.camera_box, text="Camera diagnostics: waiting", font=("Segoe UI", 8),
            text_color=COLORS["muted"], anchor="w", justify="left", wraplength=760,
        )
        self.camera_diagnostics_label.grid(row=5, column=0, sticky="ew", padx=12, pady=(0, 2))
        camera_controls = ctk.CTkFrame(self.camera_box, fg_color="transparent")
        self.camera_controls = camera_controls
        camera_controls.grid(row=6, column=0, sticky="ew", padx=7, pady=(3, 10))
        for index in range(3):
            camera_controls.grid_columnconfigure(index, weight=1, uniform="camera-controls")
        self.camera_start_button = self._make_action_button(
            camera_controls, "START", self._start_camera
        )
        self.camera_start_button.grid(row=0, column=0, sticky="ew", padx=2)
        self.camera_stop_button = self._make_action_button(
            camera_controls, "STOP", self._stop_camera, quiet=True
        )
        self.camera_stop_button.grid(row=0, column=1, sticky="ew", padx=2)
        self.reference_button = self._make_action_button(
            camera_controls, "CAPTURE REF", self._capture_reference, quiet=True
        )
        self.reference_button.grid(row=0, column=2, sticky="ew", padx=2)

        self.intelligence = ctk.CTkFrame(self.content, fg_color=COLORS["panel"], corner_radius=12,
                                         border_width=1, border_color=COLORS["border"])
        self.intelligence.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(8, 4))
        intel_box = ctk.CTkFrame(self.intelligence, fg_color="transparent")
        intel_box.pack(fill="x", padx=4, pady=4)
        self.sensor_box = intel_box
        ctk.CTkLabel(intel_box, text="SENSOR INTELLIGENCE", font=("Segoe UI", 10, "bold"),
                     text_color=COLORS["text"]).pack(anchor="w", padx=12, pady=(9, 5))
        self.baseline_status_label = self._make_intel_row(intel_box, "ULTRASONIC BASELINE", "NOT CREATED")
        self.visual_status_label = self._make_intel_row(intel_box, "VISUAL CHANGE", "INSUFFICIENT DATA")
        self.fusion_label = self._make_intel_row(intel_box, "FUSION RESULT", "INSUFFICIENT EVIDENCE")
        self.evidence_label = ctk.CTkLabel(
            intel_box, text="Waiting for recent sensor evidence.", font=("Segoe UI", 8),
            text_color=COLORS["muted"], anchor="w", justify="left", wraplength=360,
        )
        self.evidence_label.pack(fill="x", padx=12, pady=(5, 7))
        baseline_controls = ctk.CTkFrame(intel_box, fg_color="transparent")
        baseline_controls.pack(fill="x", padx=8, pady=(0, 8))
        baseline_controls.grid_columnconfigure((0, 1), weight=1, uniform="baseline-controls")
        self.baseline_button = self._make_action_button(
            baseline_controls, "CREATE BASELINE", self._toggle_baseline
        )
        self.baseline_button.grid(row=0, column=0, sticky="ew", padx=2)
        self.baseline_reset_button = self._make_action_button(
            baseline_controls, "RESET BASELINE", self._reset_baseline, quiet=True
        )
        self.baseline_reset_button.grid(row=0, column=1, sticky="ew", padx=2)

        self.timeline = ctk.CTkFrame(self.content, fg_color=COLORS["panel"], corner_radius=12,
                                border_width=1, border_color=COLORS["border"])
        self.timeline.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(8, 12))
        ctk.CTkLabel(self.timeline, text="RECENT EVENT TIMELINE", font=("Segoe UI", 10, "bold"),
                     text_color=COLORS["text"]).pack(side="left", padx=12, pady=(9, 4))
        timeline_controls = ctk.CTkFrame(self.timeline, fg_color="transparent")
        timeline_controls.pack(side="right", padx=8, pady=(5, 2))
        ctk.CTkButton(timeline_controls, text="CLEAR VIEW", width=82, height=24,
                      fg_color=COLORS["panel_alt"], hover_color=COLORS["border"],
                      command=self._clear_event_view).pack(side="left", padx=2)
        ctk.CTkButton(timeline_controls, text="EVENT HISTORY", width=100, height=24,
                      fg_color=COLORS["panel_alt"], hover_color=COLORS["border"],
                      command=self._show_events).pack(side="left", padx=2)
        ctk.CTkLabel(self.timeline, text="TIME          CATEGORY / SOURCE       EVIDENCE",
                     font=("Consolas", 8, "bold"), text_color=COLORS["muted"],
                     anchor="w").pack(fill="x", padx=12, pady=(0, 2))
        self.event_box = ctk.CTkTextbox(
            self.timeline, height=118, font=("Consolas", 9), fg_color=COLORS["background"],
            text_color=COLORS["text"], border_width=0, wrap="word",
        )
        self.event_box.pack(fill="x", padx=9, pady=(0, 9))
        self.event_box.configure(state="disabled")
        self.content.bind("<Configure>", self._on_content_resize)
        self.bind_all("<MouseWheel>", self._scroll_main_content, add="+")
        self.bind_all("<Button-4>", self._scroll_main_content, add="+")
        self.bind_all("<Button-5>", self._scroll_main_content, add="+")

    def _scroll_main_content(self, event):
        """Route wheel input over the dashboard content to its outer scroll area."""
        try:
            x, y = self.winfo_pointerxy()
            left = self.content.winfo_rootx()
            top = self.content.winfo_rooty()
            if not (left <= x < left + self.content.winfo_width()
                    and top <= y < top + self.content.winfo_height()):
                return
            canvas = getattr(self.content, "_parent_canvas", None)
            if canvas is None:
                return
            if getattr(event, "num", None) == 4:
                units = -3
            elif getattr(event, "num", None) == 5:
                units = 3
            else:
                delta = getattr(event, "delta", 0)
                units = -int(delta / 120) if delta else 0
                if units == 0 and delta:
                    units = -1 if delta > 0 else 1
            if units:
                canvas.yview_scroll(units, "units")
                return "break"
        except tk.TclError:
            return

    def _on_content_resize(self, _event=None):
        if self.layout_after_id is None and not self.closing:
            self.layout_after_id = self.after(100, self._apply_responsive_layout)

    def _apply_responsive_layout(self):
        self.layout_after_id = None
        if self.closing:
            return
        stacked = self.content.winfo_width() < 1000
        if stacked == self._stacked_layout:
            return
        self._stacked_layout = stacked
        if stacked:
            self.camera_box.grid_configure(row=1, column=0, columnspan=2, padx=0)
            self.radar_panel.grid_configure(row=2, column=0, columnspan=2, padx=0)
            self.intelligence.grid_configure(row=3, column=0, columnspan=2, padx=0)
            self.timeline.grid_configure(row=4, column=0, columnspan=2)
        else:
            self.camera_box.grid_configure(row=1, column=0, columnspan=1, padx=(0, 5))
            self.radar_panel.grid_configure(row=1, column=1, columnspan=1, padx=(5, 0))
            self.intelligence.grid_configure(row=2, column=0, columnspan=2, padx=0)
            self.timeline.grid_configure(row=3, column=0, columnspan=2)

    def _make_badge(self, parent, text, color):
        return ctk.CTkLabel(
            parent, text=text, height=23, corner_radius=6, fg_color=COLORS["panel"],
            text_color=color, font=("Segoe UI", 8, "bold"), padx=8,
        )

    def _make_action_button(self, parent, text, command, quiet=False):
        return ctk.CTkButton(
            parent, text=text, height=28, corner_radius=7, font=("Segoe UI", 8, "bold"),
            fg_color=COLORS["panel_alt"] if quiet else COLORS["blue"],
            hover_color=COLORS["border"] if quiet else COLORS["cyan"],
            text_color=COLORS["text"] if quiet else COLORS["background"], command=command,
        )

    def _make_intel_row(self, parent, title, initial):
        row = ctk.CTkFrame(parent, fg_color=COLORS["panel_alt"], corner_radius=7)
        row.pack(fill="x", padx=9, pady=2)
        ctk.CTkLabel(row, text=title, font=("Segoe UI", 8, "bold"),
                     text_color=COLORS["muted"]).pack(side="left", padx=8, pady=6)
        value = ctk.CTkLabel(row, text=initial, font=("Segoe UI", 8, "bold"),
                             text_color=COLORS["text"], wraplength=180, justify="right")
        value.pack(side="right", padx=8, pady=6)
        return value
    def _log(self, event, details="", event_id=None, source=None):
        try:
            if event_id is None and source is None:
                timestamp, name, detail = self.events.add(event, details)
            else:
                timestamp, name, detail = self.events.add(
                    event, details, source=source, correlation_id=event_id
                )
        except OSError as exc:
            logging.exception("Could not append event history")
            timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
            name, detail = event, f"{details} [history write failed: {exc}]"
        if hasattr(self, "event_box"):
            self.event_box.configure(state="normal")
            self.event_box.insert("1.0", self._format_event_row(timestamp, name, detail) + "\n")
            self.event_box.see("1.0")
            self.event_box.configure(state="disabled")

    def _format_event_row(self, timestamp, event, details):
        source = "SYSTEM"
        upper = event.upper()
        if any(term in upper for term in ("BOTH SOURCES", "CORRELATED", "COINCIDENCE",
                                          "OBSERVATIONS", "SENSOR DISAGREEMENT")):
            source = "FUSED"
        elif "DEMO" in upper:
            source = "DEMO"
        elif "CAMERA" in upper or "VISUAL" in upper:
            source = "CAMERA"
        elif any(term in upper for term in ("ULTRASONIC", "PROXIMITY", "OBJECT DETECTED",
                                            "AREA CLEAR", "BASELINE")):
            source = "ULTRASONIC"
        elif any(term in upper for term in ("ARDUINO", "SERIAL", "CONNECTION")):
            source = "ARDUINO"
        evidence = " ".join(str(details).split())
        return f"{timestamp[-8:]:<8}  {event[:22]:<22} {source:<11} {evidence[:92]}"

    def _load_event_timeline(self):
        try:
            for timestamp, event, details in self.events.read_recent(8, latest_first=True):
                self.event_box.configure(state="normal")
                self.event_box.insert("end", self._format_event_row(timestamp, event, details) + "\n")
                self.event_box.configure(state="disabled")
        except OSError:
            logging.exception("Could not load recent event history")

    def _refresh_status_ui(self):
        telemetry_state = self.telemetry.state()
        if self.demo_active:
            mode, mode_color, health = "DEMO MODE", COLORS["amber"], "DEMO ACTIVE"
        elif self.connecting:
            mode, mode_color, health = "CONNECTING", COLORS["amber"], "OPENING PORT"
        elif self.hardware_connected:
            mode, mode_color, health = "HARDWARE MODE", COLORS["green"], "ONLINE"
        elif telemetry_state == TelemetryStatus.AWAITING:
            mode, mode_color, health = "AWAITING DATA", COLORS["amber"], "AWAITING TELEMETRY"
        elif telemetry_state == TelemetryStatus.STALE:
            mode, mode_color, health = "TELEMETRY STALE", COLORS["amber"], "TELEMETRY STALE"
        elif telemetry_state == TelemetryStatus.ERROR:
            mode, mode_color, health = "SERIAL ERROR", COLORS["red"], "SERIAL ERROR"
        else:
            mode, mode_color, health = "IDLE", COLORS["muted"], "OFFLINE"
        self.mode_badge.configure(text=mode, text_color=mode_color)
        if telemetry_state == TelemetryStatus.CONNECTING:
            port_text, port_color = "OPENING SERIAL PORT", COLORS["amber"]
        elif telemetry_state == TelemetryStatus.ERROR:
            port_text, port_color = "SERIAL PORT ERROR", COLORS["red"]
        elif self.serial.is_connected:
            port_text = f"PORT CLAIMED · {self.serial.port or self.settings['serial_port']}"
            port_color = COLORS["green"] if telemetry_state == TelemetryStatus.RECEIVING else COLORS["amber"]
        else:
            port_text, port_color = "PORT CLOSED", COLORS["muted"]
        self.arduino_badge.configure(text=port_text, text_color=port_color)
        telemetry_labels = {
            TelemetryStatus.DISCONNECTED: ("DISCONNECTED", COLORS["muted"]),
            TelemetryStatus.CONNECTING: ("CONNECTING", COLORS["amber"]),
            TelemetryStatus.AWAITING: ("AWAITING TELEMETRY", COLORS["amber"]),
            TelemetryStatus.RECEIVING: ("RECEIVING TELEMETRY", COLORS["green"]),
            TelemetryStatus.STALE: ("STALE TELEMETRY", COLORS["amber"]),
            TelemetryStatus.ERROR: ("SERIAL ERROR", COLORS["red"]),
        }
        telemetry_text, telemetry_color = telemetry_labels[telemetry_state]
        self.telemetry_badge.configure(text=telemetry_text, text_color=telemetry_color)
        camera_states = {
            self.camera.STOPPED: ("CAMERA STOPPED", COLORS["muted"]),
            self.camera.STARTING: ("CAMERA STARTING", COLORS["amber"]),
            self.camera.RUNNING: ("CAMERA RUNNING", COLORS["green"]),
            self.camera.RECOVERING: ("CAMERA RECOVERING", COLORS["amber"]),
            self.camera.STOPPING: ("CAMERA STOPPING", COLORS["amber"]),
            self.camera.ERROR: ("CAMERA ERROR", COLORS["red"]),
        }
        camera_text, camera_color = camera_states.get(
            self.camera.state, ("CAMERA UNKNOWN", COLORS["red"])
        )
        self.camera_badge.configure(text=camera_text, text_color=camera_color)
        self.camera_state_label.configure(text=camera_text, text_color=camera_color)
        detector_state = self.vision.detector_state.upper()
        if detector_state.startswith("READY"):
            ai_text, ai_color = "AI READY · CPU", COLORS["green"]
        elif detector_state in ("NOT CONFIGURED", "DISABLED"):
            ai_text, ai_color = "AI IDLE", COLORS["muted"]
        elif detector_state in ("UNAVAILABLE", "DEGRADED", "MODEL MISSING"):
            ai_text, ai_color = f"AI {detector_state}", COLORS["red"]
        else:
            ai_text, ai_color = f"AI {detector_state}", COLORS["amber"]
        self.ai_badge.configure(text=ai_text, text_color=ai_color)
        self._refresh_camera_buttons()
        if self.serial.dropped_messages:
            health = f"SERIAL DEGRADED · {self.serial.dropped_messages} LINES DROPPED"
            health_color = COLORS["amber"]
        else:
            health_color = COLORS["green"] if self.hardware_connected else mode_color
        self.card_values["SYSTEM HEALTH"].configure(text=health, text_color=health_color)
        self.sidebar_status.configure(text=mode, text_color=mode_color)
        if telemetry_state == TelemetryStatus.STALE and self.serial.is_connected:
            self.connect_button.configure(text="RECONNECT ARDUINO", state="normal")
        elif self._serial_reconnecting and not self.connecting:
            self.connect_button.configure(text="RETRYING ARDUINO…", state="disabled")
        elif self.connecting:
            self.connect_button.configure(text="CONNECTING…", state="disabled")
        elif self.serial.is_connected:
            button_text = ("WAITING FOR DATA" if telemetry_state == TelemetryStatus.AWAITING
                           else "ARDUINO CONNECTED")
            self.connect_button.configure(text=button_text, state="disabled")
        else:
            self.connect_button.configure(text="CONNECT ARDUINO", state="normal")

    def _clear_event_view(self):
        self.event_box.configure(state="normal")
        self.event_box.delete("1.0", "end")
        self.event_box.configure(state="disabled")
        self._log("VIEW", "Event display cleared; CSV history retained")

    def _connect(self):
        self._connect_serial(reconnect=False)

    def _connect_serial(self, reconnect=False):
        if self.connecting:
            return
        if not reconnect:
            self._cancel_serial_reconnect()
        if self.serial.is_connected:
            if self.telemetry.state() != TelemetryStatus.STALE:
                return
            self.serial.disconnect()
            self.telemetry.disconnect()
            self.hardware_connected = False
            self._serial_connected_at = None
            self._log("CONNECTION", "Stale telemetry; releasing the old port before reconnecting")
        if self.demo_active:
            self._stop_demo()
        self._abort_baseline_recording("Arduino reconnect started")
        self.connecting = True
        if reconnect:
            self._serial_reconnecting = True
        self.telemetry.begin_connect()
        self._refresh_status_ui()
        self.connect_button.configure(state="disabled")
        self.disconnect_button.configure(state="disabled")
        self.demo_button.configure(state="disabled")
        threading.Thread(target=self._connect_worker, daemon=True).start()

    def _connect_worker(self):
        if self.closing:
            return
        ok, message = self.serial.connect(
            self.settings["serial_port"], self.settings["baud_rate"]
        )
        self.connect_results.put((ok, message))

    def _connect_complete(self, ok, message):
        if self.closing:
            self.serial.disconnect()
            return
        self.connecting = False
        self.connect_button.configure(state="normal")
        self.disconnect_button.configure(state="normal")
        self.demo_button.configure(state="normal")
        if ok:
            self._serial_reconnecting = False
            self._serial_reconnect_attempt = 0
            self.hardware_event_tracker.reset()
            self.hardware_connected = False
            self.telemetry.connected()
            self._serial_connected_at = time.monotonic()
            self._refresh_status_ui()
            self._log("CONNECTION", f"{message} SentinelScan now owns this port; waiting for valid sensor telemetry.")
            logging.info("Serial connection open: %s at %s baud",
                         self.serial.port, self.settings["baud_rate"])
        else:
            self.hardware_connected = False
            self._serial_connected_at = None
            self.telemetry.set_error(message)
            self._refresh_status_ui()
            self._log("CONNECTION FAILED", message)
            logging.error("Serial connection failed: %s", message)
            if self._serial_reconnecting:
                if "multiple serial devices" in message.casefold():
                    self._serial_reconnecting = False
                    self._log("SERIAL RECONNECT PAUSED", message)
                else:
                    self._schedule_serial_reconnect()
                return
            messagebox.showerror(
                "Arduino connection failed",
                f"{message}\n\nCheck the selected Arduino port and baud rate. "
                "Only one application can own the port; close Arduino IDE Serial Monitor "
                "or another SentinelScan instance, then retry."
            )

    def _disconnect(self):
        self._cancel_serial_reconnect()
        self.serial.disconnect()
        self.telemetry.disconnect()
        self._serial_connected_at = None
        self.hardware_event_tracker.reset()
        self.hardware_connected = False
        self.connecting = False
        self._abort_baseline_recording("Arduino disconnected")
        self.ultrasonic_change = None
        self.ultrasonic_change_time = None
        self.ultrasonic_streak = 0
        self._refresh_status_ui()
        self._log("CONNECTION", "Arduino disconnected")

    def _schedule_serial_reconnect(self):
        """Retry port discovery after an established reader reports USB loss."""
        if (self.closing or not self._serial_reconnecting
                or self._serial_reconnect_after_id is not None):
            return False
        delays = SERIAL_RECONNECT_DELAYS_SECONDS
        delay = delays[min(self._serial_reconnect_attempt, len(delays) - 1)]
        self._serial_reconnect_attempt += 1
        self._serial_reconnect_after_id = self.after(
            round(delay * 1000), self._attempt_serial_reconnect
        )
        self._log("SERIAL RECONNECT", f"Retrying port discovery in {delay:g} seconds")
        logging.warning("Scheduling serial reconnect attempt %d in %.1f seconds",
                        self._serial_reconnect_attempt, delay)
        return True

    def _attempt_serial_reconnect(self):
        self._serial_reconnect_after_id = None
        if self.closing or not self._serial_reconnecting:
            return
        self._log("SERIAL RECONNECT", "Checking for the Arduino serial device")
        self._connect_serial(reconnect=True)

    def _cancel_serial_reconnect(self):
        self._serial_reconnecting = False
        self._serial_reconnect_attempt = 0
        if self._serial_reconnect_after_id is not None:
            try:
                self.after_cancel(self._serial_reconnect_after_id)
            except tk.TclError:
                logging.debug("Serial reconnect timer already cancelled")
            self._serial_reconnect_after_id = None

    def _poll_serial(self):
        if self.closing:
            return
        try:
            result = self.connect_results.get_nowait()
            self._connect_complete(*result)
        except queue.Empty:
            pass
        if self.serial.dropped_messages > self._last_serial_drop_count:
            newly_dropped = self.serial.dropped_messages - self._last_serial_drop_count
            self._last_serial_drop_count = self.serial.dropped_messages
            self._log("SERIAL BUFFER", f"Dropped {newly_dropped} buffered lines to keep the serial reader responsive")
            self._refresh_status_ui()
        for message in self.serial.drain():
            if message.startswith("__CONNECTION_ERROR__:"):
                self.hardware_event_tracker.reset()
                self.hardware_connected = False
                self.telemetry.set_error(message.partition(":")[2])
                self._serial_connected_at = None
                self.connecting = False
                self._serial_reconnecting = True
                self._abort_baseline_recording("Arduino connection lost")
                self.ultrasonic_change = None
                self.ultrasonic_change_time = None
                self.ultrasonic_streak = 0
                self._refresh_status_ui()
                self._log("SERIAL ERROR", message.partition(":")[2])
                self._schedule_serial_reconnect()
                continue
            parsed = parse_serial_message(message)
            if message.startswith(("DISTANCE:", "ANGLE:")):
                if parsed is None:
                    self._log("INVALID DATA", message)
                    logging.warning("Invalid Arduino telemetry: %s", message)
                elif parsed[0] == "DISTANCE":
                    self.telemetry.mark_valid("DISTANCE")
                    self._serial_connected_at = None
                    logging.info("SERIAL PARSED DISTANCE %.1f cm", parsed[1])
                    self._update_reading(distance=parsed[1])
                else:
                    self.telemetry.mark_valid("ANGLE")
                    self._serial_connected_at = None
                    logging.info("SERIAL PARSED ANGLE %d degrees", parsed[1])
                    self._update_reading(angle=parsed[1])
            elif message == "EVENT:DETECTED":
                self._handle_confirmed_hardware_detection()
            elif message == "SYSTEM:RESET":
                if self.hardware_event_tracker.process(message) == "RESET":
                    self._log("AREA CLEAR", "Arduino reported the configured reset hysteresis")
            elif message == "SENTINELSCAN:READY":
                self._log("ARDUINO", "Firmware ready")
            elif message.startswith("SIMULATION:") or message.startswith("COUNTDOWN:"):
                self._log("DEMO EVENT", message)
            elif message != "SENTINELSCAN:READY":
                logging.debug("Unrecognized serial line: %s", message)
        self._check_serial_telemetry_timeout()
        self._poll_sensor_vision_results()
        self._refresh_telemetry_state()
        self.serial_after_id = self.after(100, self._poll_serial)

    def _check_serial_telemetry_timeout(self, now=None):
        """Close a silent port so the UI cannot call an open handle a connection."""
        if (self._serial_connected_at is None
                or self.telemetry.state(now=now) != TelemetryStatus.AWAITING):
            return False
        current = time.monotonic() if now is None else float(now)
        if current - self._serial_connected_at < SERIAL_TELEMETRY_TIMEOUT:
            return False
        port = self.serial.port or self.settings["serial_port"]
        error = (
            f"No valid ANGLE:/DISTANCE: telemetry received on {port} within "
            f"{SERIAL_TELEMETRY_TIMEOUT:.0f} seconds. The port was released. "
            "Check firmware output and baud rate (Arduino firmware uses 9600 baud), "
            "then reconnect."
        )
        if self.serial.is_connected:
            self.serial.disconnect()
        self.telemetry.set_error(error)
        self._serial_connected_at = None
        self.hardware_connected = False
        self._refresh_status_ui()
        self._log("SERIAL ERROR", error)
        return True

    def _handle_confirmed_hardware_detection(self):
        """Queue one visual burst only for Arduino's confirmed transition."""
        if self.hardware_event_tracker.process("EVENT:DETECTED") != "DETECTED":
            return False
        self.detection_total += 1
        self.card_values["DETECTIONS"].configure(text=str(self.detection_total))
        self.radar.trigger_detection()
        event_id = uuid4().hex
        event_wall_time = time.time()
        details = (
            "Arduino confirmed three consecutive close readings; "
            f"event_id={event_id}; sensor_angle_deg={self.angle}; "
            f"ultrasonic_distance_cm={self.distance}"
        )
        self._log("OBJECT DETECTED", details, event_id=event_id,
                  source="ultrasonic")
        if hasattr(self, "evidence_label"):
            self.evidence_label.configure(
                text=(f"Sensor event {event_id[:8]} · capturing a short camera burst · "
                      "visual association uncalibrated"),
                text_color=COLORS["amber"],
            )
        if not self.sensor_event_vision.submit(
                event_id, angle=self.angle, distance_cm=self.distance,
                sensor_event_at=time.monotonic(),
                sensor_wall_time=event_wall_time):
            self._sensor_event_active_id = None
            self._log(
                "SENSOR VISION QUEUE FULL",
                f"No event image was captured; event_id={event_id}",
                event_id=event_id, source="ultrasonic",
            )
        else:
            self._sensor_event_active_id = event_id
            self._sensor_event_status_seen = self.sensor_event_vision.status
        return True

    def _poll_sensor_vision_results(self):
        if not hasattr(self, "sensor_event_vision"):
            return
        current_status = self.sensor_event_vision.status
        if (self._sensor_event_active_id is not None
                and current_status != self._sensor_event_status_seen
                and hasattr(self, "evidence_label")):
            self._sensor_event_status_seen = current_status
            self.evidence_label.configure(
                text=(f"Sensor event {self._sensor_event_active_id[:8]} · {current_status} · "
                      "visual association uncalibrated"),
                text_color=COLORS["amber"],
            )
        for result in self.sensor_event_vision.drain_results():
            event_name = ("SENSOR VISION ERROR" if result.error and result.capture_count == 0
                          else result.status)
            details = result.details
            try:
                detail_data = json.loads(details)
            except (TypeError, json.JSONDecodeError):
                detail_data = None
            if isinstance(detail_data, dict):
                if result.error:
                    detail_data["error"] = result.error
                if result.model:
                    detail_data["model"] = result.model
                if result.inference_ms is not None:
                    detail_data["inference_ms"] = result.inference_ms
                if result.processing_ms is not None:
                    detail_data["processing_ms"] = result.processing_ms
                if result.capture_count:
                    detail_data["capture_count"] = result.capture_count
                if result.sharpness is not None:
                    detail_data["selected_frame_sharpness"] = result.sharpness
                details = json.dumps(detail_data, ensure_ascii=False,
                                     separators=(",", ":"))
            elif result.error:
                details += f"; error={result.error}"
            self._log(event_name, details, event_id=result.event_id,
                      source="ultrasonic")
            if hasattr(self, "evidence_label"):
                labels = ", ".join(
                    f"{item['class']} {float(item['confidence']):.0%}"
                    for item in result.detections
                ) or "no model detections above configured thresholds"
                image = result.original_path or "no usable image saved"
                self.evidence_label.configure(
                    text=(f"{result.status} · {labels} · event {result.event_id[:8]} · {image}"),
                    text_color=COLORS["amber"] if result.error else COLORS["text"],
                )
            if result.event_id == self._sensor_event_active_id:
                self._sensor_event_active_id = None

    def _refresh_telemetry_state(self):
        current_state = self.telemetry.state()
        self.hardware_connected = current_state == TelemetryStatus.RECEIVING
        if hasattr(self, "telemetry_badge"):
            self._refresh_status_ui()
        now = time.monotonic()
        if self.demo_active:
            for key in ("CURRENT DISTANCE", "SCAN ANGLE"):
                self.card_subtitles[key].configure(
                    text="SIMULATED DATA · NOT HARDWARE", text_color=COLORS["amber"]
                )
            self._refresh_radar_direction()
            return
        for key, stamp in (("CURRENT DISTANCE", self.last_distance_at),
                           ("SCAN ANGLE", self.last_angle_at)):
            if stamp is None:
                continue
            age = max(0.0, now - stamp)
            if age > self.telemetry.stale_after:
                label = "RANGE STALE" if key == "CURRENT DISTANCE" else "ANGLE STALE"
                self.card_subtitles[key].configure(
                    text=f"{label} · last update {age:.1f}s ago", text_color=COLORS["amber"]
                )
        if (not self.demo_active and self.last_distance_at is not None
                and now - self.last_distance_at > self.telemetry.stale_after):
            self.radar_readout.configure(text="STALE · LAST SENSOR READING")
        self._refresh_radar_direction()

    def _update_reading(self, distance=None, angle=None, simulated=False):
        now = time.monotonic()
        if angle is not None:
            self.angle = max(0, min(180, int(angle)))
            self.last_angle_at = now
            self.card_values["SCAN ANGLE"].configure(text=f"{self.angle}°")
            self.card_subtitles["SCAN ANGLE"].configure(
                text=("SIMULATED SERVO POSITION" if simulated else
                      f"UPDATED {datetime.now().astimezone().strftime('%H:%M:%S')}"),
                text_color=COLORS["amber"] if simulated else COLORS["muted"],
            )
            self.radar.set_angle(self.angle)
            logging.info("RADAR SERVO ANGLE angle=%d degrees source=%s",
                         self.angle, "DEMO" if simulated else "SENSOR")
            self._refresh_radar_direction()
        if distance is not None:
            self.distance = float(distance)
            self.last_distance_at = now
            self.card_values["CURRENT DISTANCE"].configure(text=f"{self.distance:.1f} cm")
            self.card_subtitles["CURRENT DISTANCE"].configure(
                text=("SIMULATED RANGE · NOT HARDWARE" if simulated else
                      f"VALID RANGE · {datetime.now().astimezone().strftime('%H:%M:%S')}"),
                text_color=COLORS["amber"] if simulated else COLORS["muted"],
            )
            if self.minimum_distance is None or self.distance < self.minimum_distance:
                self.minimum_distance = self.distance
            if simulated:
                demo_event = self.demo_detection.process(self.distance)
                if demo_event == "DETECTED":
                    self.detection_total += 1
                    self.card_values["DETECTIONS"].configure(text=str(self.detection_total))
                    self.radar.trigger_detection(simulated=True)
                    self._log(
                        "DEMO DETECTED",
                        f"Simulated range confirmed below {DETECTION_DISTANCE_CM:.0f} cm "
                        "for three consecutive readings",
                    )
                elif demo_event == "RESET":
                    self._log(
                        "DEMO AREA CLEAR",
                        f"Simulated range reached {RESET_DISTANCE_CM:.0f} cm reset threshold",
                    )
            if not simulated:
                if self.baseline_recording:
                    self.baseline.add(self.angle, self.distance)
                else:
                    changed = self.baseline.compare(self.angle, self.distance)
                    self.ultrasonic_streak = self.ultrasonic_streak + 1 if changed else 0
                    self.ultrasonic_change = (
                        True if self.ultrasonic_streak >= 2 else None
                    ) if changed else changed
                    self.ultrasonic_change_time = (
                        time.monotonic() if self.ultrasonic_change is not None else None
                    )
            angle_fresh = (
                self.last_angle_at is not None
                and now - self.last_angle_at <= RADAR_ANGLE_DISTANCE_MAX_GAP_SECONDS
            )
            plotted = False
            if simulated or angle_fresh:
                plotted = self.radar.add_measurement(
                    self.angle, self.distance, simulated=simulated, timestamp=now
                )
                if plotted:
                    logging.info("RADAR UPDATE source=%s angle=%d distance=%.1f cm",
                                 "DEMO" if simulated else "SENSOR",
                                 self.angle, self.distance)
                else:
                    logging.warning("RADAR rejected measurement angle=%s distance=%s",
                                    self.angle, self.distance)
            else:
                angle_age = (now - self.last_angle_at
                             if self.last_angle_at is not None else float("inf"))
                logging.warning(
                    "RADAR skipped distance %.1f cm: no fresh servo angle (age %.2f s)",
                    self.distance, angle_age,
                )
            source = "DEMO" if simulated else "SENSOR"
            stamp = datetime.now().astimezone().strftime("%H:%M:%S")
            self.radar_readout.configure(
                text=f"{source} · {self.distance:.1f} cm · {self.angle}° · {stamp}"
            )
            if not plotted:
                if not simulated and not angle_fresh:
                    self.radar_readout.configure(
                        text=f"{source} · {self.distance:.1f} cm · waiting for fresh angle"
                    )
                else:
                    self.radar_readout.configure(text=f"{source} · radar rejected reading")

    def _toggle_demo(self):
        if self.demo_active:
            self._stop_demo()
        else:
            self._cancel_serial_reconnect()
            self.serial.disconnect()
            self.telemetry.disconnect()
            self.hardware_event_tracker.reset()
            self.hardware_connected = False
            if self.baseline_recording:
                self.baseline_recording = False
                self.baseline_button.configure(text="Create Baseline")
                self._log("BASELINE", "Recording cancelled because demo mode started; simulated values are excluded.")
            self.ultrasonic_change = None
            self.ultrasonic_change_time = None
            self.ultrasonic_streak = 0
            self.demo_detection.reset()
            self.demo_close_remaining = 0
            self.demo_active = True
            self.demo_button.configure(text="STOP DEMO", fg_color=COLORS["amber"])
            self._refresh_status_ui()
            self._log("DEMO", "Simulated sensor feed started")
            self._demo_tick()

    def _demo_tick(self):
        if not self.demo_active or self.closing:
            return
        self.demo_angle += 5 * self.demo_direction
        if self.demo_angle >= 160:
            self.demo_angle, self.demo_direction = 160, -1
        elif self.demo_angle <= 20:
            self.demo_angle, self.demo_direction = 20, 1
        # Occasional three-reading clusters demonstrate the same confirmation
        # rule as the firmware. The demo remains explicitly simulated.
        if self.demo_detection.alert_active:
            distance = random.uniform(RESET_DISTANCE_CM, RESET_DISTANCE_CM + 50)
        elif self.demo_close_remaining:
            distance = random.uniform(12, DETECTION_DISTANCE_CM - 1)
            self.demo_close_remaining -= 1
        elif random.random() < 0.12:
            distance = random.uniform(12, DETECTION_DISTANCE_CM - 1)
            self.demo_close_remaining = 2
        else:
            distance = random.uniform(38, 180)
        self._update_reading(distance=distance, angle=self.demo_angle, simulated=True)
        self.demo_after_id = self.after(250, self._demo_tick)

    def _stop_demo(self):
        self.demo_active = False
        self.demo_close_remaining = 0
        if self.demo_after_id is not None:
            try:
                self.after_cancel(self.demo_after_id)
            except tk.TclError:
                logging.exception("Could not cancel demo callback")
            self.demo_after_id = None
        self.demo_button.configure(text="START DEMO", fg_color=COLORS["panel_alt"])
        self._refresh_status_ui()
        self._log("DEMO", "Simulated sensor feed stopped")

    def _refresh_clock(self):
        if self.closing:
            return
        self.clock.configure(text=datetime.now().astimezone().strftime("%d %b %Y  |  %H:%M:%S"))
        self.clock_after_id = self.after(500, self._refresh_clock)

    def _show_overview(self):
        self._set_active_nav("Overview")
        canvas = getattr(self.content, "_parent_canvas", None)
        if canvas is not None:
            canvas.yview_moveto(0)

    def _focus_section(self, widget, name):
        nav = {"Live vision": "Live Vision", "Spatial radar": "Spatial Radar",
               "Sensor intelligence": "Sensor Intelligence"}.get(name, name)
        self._set_active_nav(nav)
        self._log("NAVIGATION", f"{name} selected")
        self.update_idletasks()
        canvas = getattr(self.content, "_parent_canvas", None)
        if canvas is not None:
            content_height = max(1, self.content._parent_frame.winfo_height())
            canvas.yview_moveto(max(0.0, min(1.0, widget.winfo_y() / content_height)))

    def _focus_live_vision(self):
        self._focus_section(self.camera_preview.master, "Live vision")

    def _focus_radar(self):
        self._focus_section(self.radar_panel, "Spatial radar")

    def _focus_sensor_intelligence(self):
        self._focus_section(self.intelligence, "Sensor intelligence")

    def _show_analytics(self):
        self._set_active_nav("Analytics")
        try:
            records = self.events.read_recent(5000, latest_first=False)
        except OSError as exc:
            messagebox.showerror("Analytics unavailable", str(exc))
            return
        counts = Counter(event for _, event, _ in records)
        distances = []
        for _, _, detail in records:
            match = re.search(r"(?:^|[;, ]+)distance_cm=([0-9]+(?:\.[0-9]+)?)", detail)
            if match:
                value = float(match.group(1))
                if 0 <= value <= 1000:
                    distances.append(value)
        window = self._new_view("SentinelScan - Recorded analytics", "SAVED CSV EVENTS · CURRENT SESSION RESOURCE SAMPLES")
        body = ctk.CTkScrollableFrame(window, fg_color=COLORS["background"])
        body.pack(fill="both", expand=True, padx=14, pady=(0, 14))
        summary = ctk.CTkFrame(body, fg_color="transparent")
        summary.pack(fill="x", pady=8)
        metrics = (("LATEST CSV EVENTS", len(records)),
                   ("DETECTION EVENTS", sum(v for k, v in counts.items() if "DETECT" in k.upper())),
                   ("DISTANCE SAMPLES", len(distances)),
                   ("MIN DISTANCE", f"{min(distances):.1f} cm" if distances else "Unavailable"))
        for title, value in metrics:
            card = ctk.CTkFrame(summary, fg_color=COLORS["panel"], corner_radius=9)
            card.pack(side="left", fill="x", expand=True, padx=4)
            ctk.CTkLabel(card, text=title, text_color=COLORS["muted"], font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=10, pady=(9, 2))
            ctk.CTkLabel(card, text=str(value), text_color=COLORS["text"], font=("Segoe UI", 16, "bold")).pack(anchor="w", padx=10, pady=(0, 9))
        ctk.CTkLabel(body, text="Recorded event counts", text_color=COLORS["text"], font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=6, pady=(10, 4))
        if not records:
            ctk.CTkLabel(body, text="No recorded events yet. Analytics use saved CSV history only.", text_color=COLORS["muted"]).pack(anchor="w", padx=8, pady=12)
        for event, count in counts.most_common(30):
            row = ctk.CTkFrame(body, fg_color=COLORS["panel"], corner_radius=7)
            row.pack(fill="x", padx=4, pady=2)
            ctk.CTkLabel(row, text=event, anchor="w", text_color=COLORS["text"]).pack(side="left", fill="x", expand=True, padx=10, pady=7)
            ctk.CTkLabel(row, text=str(count), text_color=COLORS["cyan"], font=("Segoe UI", 10, "bold")).pack(side="right", padx=10)
        history = list(self._resource_history)
        if history:
            try:
                from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
                from matplotlib.figure import Figure
                figure = Figure(figsize=(7.0, 2.8), dpi=90, facecolor=COLORS["background"])
                cpu_axis, memory_axis = figure.subplots(2, 1, sharex=True)
                x_values = list(range(len(history)))
                for axis in (cpu_axis, memory_axis):
                    axis.set_facecolor(COLORS["panel"])
                    axis.tick_params(colors=COLORS["muted"], labelsize=7)
                    for spine in axis.spines.values():
                        spine.set_color(COLORS["border"])
                    axis.grid(color=COLORS["radar_grid"], alpha=0.7)
                cpu_axis.plot(x_values, [sample["cpu"] for sample in history], color=COLORS["cyan"], linewidth=1.5)
                cpu_axis.set_ylabel("CPU % / core", color=COLORS["muted"], fontsize=8)
                memory_axis.plot(x_values, [sample["memory"] for sample in history], color=COLORS["green"], linewidth=1.5)
                memory_axis.set_ylabel("RAM MB", color=COLORS["muted"], fontsize=8)
                memory_axis.set_xlabel("Recent one-second samples", color=COLORS["muted"], fontsize=8)
                figure.tight_layout(pad=1.3)
                chart = FigureCanvasTkAgg(figure, master=body)
                chart.draw()
                chart.get_tk_widget().pack(fill="x", padx=4, pady=(12, 8))
                window._analytics_canvas = chart
            except (ImportError, RuntimeError, ValueError):
                logging.exception("Could not render analytics resource chart")
        else:
            ctk.CTkLabel(body, text="No Windows resource samples have been recorded in this session yet.", text_color=COLORS["muted"]).pack(anchor="w", padx=8, pady=8)

    def _show_events(self):
        self._set_active_nav("Event History")
        window = ctk.CTkToplevel(self)
        self._register_view_window(window)
        window.title("SentinelScan · Event history")
        window.geometry("760x450")
        window.minsize(620, 400)
        window.transient(self)
        window.grid_columnconfigure(0, weight=1)
        window.grid_rowconfigure(2, weight=1)
        ctk.CTkLabel(window, text="EVENT HISTORY · LATEST 200", anchor="w",
                     font=("Segoe UI", 14, "bold"), text_color=COLORS["text"]).grid(
                         row=0, column=0, sticky="ew", padx=16, pady=(14, 8))
        controls = ctk.CTkFrame(window, fg_color="transparent")
        controls.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 8))
        controls.grid_columnconfigure(0, weight=1)
        search = ctk.CTkEntry(controls, placeholder_text="Search saved event history")
        search.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        source_filter = ctk.CTkOptionMenu(controls, values=["All sources", "DEMO", "CAMERA", "ULTRASONIC", "FUSION", "SERIAL", "SYSTEM"])
        source_filter.grid(row=0, column=1, padx=4)
        sorter = ctk.CTkOptionMenu(controls, values=["Newest first", "Oldest first"])
        sorter.grid(row=0, column=2, padx=4)
        try:
            records = self.events.read_recent(5000, latest_first=True)
        except OSError as exc:
            records = []
            messagebox.showerror("Event history unavailable", str(exc), parent=window)
        rows = ctk.CTkScrollableFrame(window, fg_color=COLORS["background"])
        rows.grid(row=2, column=0, sticky="nsew", padx=12, pady=(0, 12))
        rows.grid_columnconfigure(0, weight=1)
        def render(*_):
            for child in rows.winfo_children():
                child.destroy()
            query, selected_source = search.get().strip().casefold(), source_filter.get()
            ordered = records if sorter.get() == "Newest first" else list(reversed(records))
            matching = [record for record in ordered
                        if (selected_source == "All sources" or self._event_source(record[1]) == selected_source)
                        and (not query or query in " ".join(map(str, record)).casefold())]
            limit = min(500, int(self.settings["event_page_limit"]))
            for row, (timestamp, event, details) in enumerate(matching[:limit]):
                card = ctk.CTkFrame(rows, fg_color=COLORS["panel"] if row % 2 == 0 else COLORS["panel_alt"], corner_radius=7)
                card.grid(row=row, column=0, sticky="ew", padx=3, pady=2)
                card.grid_columnconfigure(0, weight=1)
                ctk.CTkLabel(card, text=f"{timestamp} · {event} · {self._event_source(event)}", anchor="w", text_color=COLORS["text"], font=("Segoe UI", 9, "bold")).grid(row=0, column=0, sticky="ew", padx=8, pady=(6, 2))
                ctk.CTkLabel(card, text=str(details), anchor="w", justify="left", wraplength=610, text_color=COLORS["muted"], font=("Segoe UI", 8)).grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 5))
                ctk.CTkButton(card, text="DETAILS / EVIDENCE", width=132, height=24, command=lambda rec=(timestamp, event, details): self._show_event_detail(rec)).grid(row=0, column=1, rowspan=2, padx=8)
            if not matching:
                ctk.CTkLabel(rows, text="No matching events in saved CSV history.", text_color=COLORS["muted"]).grid(row=0, column=0, sticky="w", padx=8, pady=12)
        search.bind("<KeyRelease>", render)
        source_filter.configure(command=render)
        sorter.configure(command=render)
        render()

    @staticmethod
    def _event_source(event):
        upper = str(event).upper()
        if "DEMO" in upper:
            return "DEMO"
        if any(term in upper for term in ("BOTH SOURCES", "CORRELATED", "COINCIDENCE",
                                          "OBSERVATIONS", "SENSOR DISAGREEMENT")):
            return "FUSION"
        if "CAMERA" in upper or "VISUAL" in upper or "AI DETECTION" in upper:
            return "CAMERA"
        if any(term in upper for term in ("ULTRASONIC", "PROXIMITY", "OBJECT DETECTED",
                                          "AREA CLEAR", "BASELINE")):
            return "ULTRASONIC"
        if any(term in upper for term in ("ARDUINO", "SERIAL", "CONNECTION")):
            return "SERIAL"
        return "SYSTEM"

    def _show_settings(self):
        self._set_active_nav("Settings")
        window = self._new_view("SentinelScan - Settings", "SETTINGS · LOCAL DEVICE CONFIGURATION")
        body = ctk.CTkScrollableFrame(window, fg_color=COLORS["background"])
        body.pack(fill="both", expand=True, padx=16, pady=(0, 10))
        fields = {}
        def field(label, key):
            row = ctk.CTkFrame(body, fg_color=COLORS["panel"], corner_radius=7)
            row.pack(fill="x", padx=4, pady=3)
            ctk.CTkLabel(row, text=label, width=270, anchor="w", text_color=COLORS["muted"]).pack(side="left", padx=10, pady=7)
            entry = ctk.CTkEntry(row, width=200)
            entry.insert(0, str(self.settings[key]))
            entry.pack(side="right", padx=10, pady=5)
            fields[key] = entry
        for label, key in (("Baud rate", "baud_rate"),
                           ("Camera index (restart required)", "camera_index"), ("Confidence threshold", "confidence"),
                           ("NMS threshold", "nms_threshold"), ("Minimum box area ratio", "min_box_area_ratio"),
                           ("Radar maximum range (cm)", "radar_max_range_cm"), ("Event history display limit", "event_page_limit")):
            field(label, key)
        ctk.CTkLabel(body, text="Arduino serial port (AUTO selects the only detected device)",
                     anchor="w", text_color=COLORS["muted"]).pack(fill="x", padx=12, pady=(8, 2))
        port_row = ctk.CTkFrame(body, fg_color="transparent")
        port_row.pack(fill="x", padx=8, pady=(0, 6))
        serial_port = ctk.CTkOptionMenu(port_row, values=["AUTO"])
        serial_port.pack(side="left", padx=(4, 6))
        ports_status = ctk.CTkLabel(body, text="", anchor="w",
                                    text_color=COLORS["muted"])
        ports_status.pack(fill="x", padx=12, pady=(0, 4))

        def refresh_serial_ports():
            detected = [item[0] for item in SerialManager.discover_ports()]
            choices = ["AUTO", *detected]
            saved_port = str(self.settings.get("serial_port", "AUTO")).upper()
            if saved_port not in choices:
                choices.append(saved_port)
            current_choice = serial_port.get()
            serial_port.configure(values=choices)
            serial_port.set(current_choice if current_choice in choices else
                            saved_port if saved_port in choices else "AUTO")
            ports_status.configure(text=(
                f"Detected serial ports: {', '.join(detected)}" if detected
                else "No serial ports detected. Connect the board, then scan again."
            ), text_color=COLORS["muted"] if detected else COLORS["amber"])

        ctk.CTkButton(port_row, text="SCAN PORTS", width=105,
                      command=refresh_serial_ports,
                      fg_color=COLORS["panel_alt"],
                      hover_color=COLORS["border"]).pack(side="left")
        refresh_serial_ports()
        ctk.CTkLabel(body, text="Camera resolution", anchor="w", text_color=COLORS["muted"]).pack(fill="x", padx=12, pady=(8, 2))
        resolution = ctk.CTkOptionMenu(body, values=list(RESOLUTIONS))
        resolution.set(self.settings["camera_resolution"])
        resolution.pack(anchor="w", padx=12, pady=(0, 6))
        ctk.CTkLabel(body, text="Allowed COCO classes (comma separated; blank means all)", anchor="w", text_color=COLORS["muted"]).pack(fill="x", padx=12, pady=(8, 2))
        classes = ctk.CTkEntry(body, placeholder_text="person, car")
        classes.insert(0, ", ".join(self.settings["allowed_classes"]))
        classes.pack(fill="x", padx=12, pady=(0, 6))
        ctk.CTkLabel(body, text="Inference performance profile", anchor="w", text_color=COLORS["muted"]).pack(fill="x", padx=12, pady=(8, 2))
        ctk.CTkLabel(body, text="Per-class confidence floors (class:score, comma separated)", anchor="w", text_color=COLORS["muted"]).pack(fill="x", padx=12, pady=(8, 2))
        class_thresholds = ctk.CTkEntry(body, placeholder_text="person:0.55, car:0.45")
        class_thresholds.insert(0, ", ".join(
            f"{name}:{value:.2f}"
            for name, value in self.settings["class_confidence_thresholds"].items()
        ))
        class_thresholds.pack(fill="x", padx=12, pady=(0, 6))
        ctk.CTkLabel(body, text="Inference performance profile", anchor="w", text_color=COLORS["muted"]).pack(fill="x", padx=12, pady=(8, 2))
        mode = ctk.CTkOptionMenu(body, values=["Low Resource", "Balanced", "Quality"])
        mode.set(self.settings["performance_mode"])
        mode.pack(anchor="w", padx=12, pady=(0, 10))
        status = ctk.CTkLabel(window, text="Local settings. Camera changes take effect after restart.", anchor="w", text_color=COLORS["muted"])
        status.pack(fill="x", padx=18, pady=4)
        def save():
            values = dict(self.settings)
            values.update({key: widget.get().strip() for key, widget in fields.items()})
            values.update(serial_port=serial_port.get(),
                          camera_resolution=resolution.get(), performance_mode=mode.get(),
                          allowed_classes=classes.get(),
                          class_confidence_thresholds=class_thresholds.get())
            try:
                valid = self.settings_store.save(values)
            except (ValueError, OSError) as exc:
                messagebox.showerror("Invalid settings", str(exc), parent=window)
                return
            self.settings = valid
            self.vision.set_confidence(valid["confidence"])
            self.vision.set_detection_options(
                nms_threshold=valid["nms_threshold"],
                allowed_classes=valid["allowed_classes"],
                min_box_area_ratio=valid["min_box_area_ratio"],
                class_confidence_thresholds=valid["class_confidence_thresholds"],
            )
            self.vision.set_performance_mode(valid["performance_mode"])
            self.radar.set_max_range(valid["radar_max_range_cm"])
            status.configure(text="Saved. Serial changes apply on the next connect; camera changes after restart.", text_color=COLORS["green"])
            self._log("SETTINGS", "Validated local settings saved")
            self._refresh_status_ui()
        ctk.CTkButton(window, text="SAVE SETTINGS", command=save, fg_color=COLORS["blue"], text_color=COLORS["background"]).pack(anchor="e", padx=18, pady=(4, 14))

    def _new_view(self, title, subtitle):
        window = ctk.CTkToplevel(self)
        self._register_view_window(window)
        window.title(title)
        window.geometry("760x600")
        window.minsize(600, 420)
        window.configure(fg_color=COLORS["background"])
        window.transient(self)
        ctk.CTkLabel(window, text=subtitle, anchor="w", font=("Segoe UI", 13, "bold"), text_color=COLORS["text"]).pack(fill="x", padx=16, pady=14)
        return window

    def _register_view_window(self, window):
        self._view_windows.add(window)
        window.bind(
            "<Destroy>",
            lambda event, target=window: self._view_windows.discard(target)
            if event.widget is target else None,
            add="+",
        )

    def _show_ai_diagnostics(self):
        self._set_active_nav("AI Diagnostics")
        window = self._new_view("SentinelScan - AI diagnostics", "AI DIAGNOSTICS · CURRENT SESSION")
        metrics = self.vision.metrics_snapshot()
        camera = self.camera.status_snapshot()
        resource = self.resource_monitor.sample()
        stage_text = (
            f"Stages avg (ms): prep {metrics['preprocessing_ms'] or 0:.1f} · "
            f"ONNX {metrics['onnx_ms'] or 0:.1f} · "
            f"decode/NMS {metrics['postprocessing_ms'] or 0:.1f} / "
            f"{metrics['nms_ms'] or 0:.2f} · filter {metrics['filtering_ms'] or 0:.2f} · "
            f"track {metrics['tracking_ms'] or 0:.2f}"
        )
        result_age = (
            f"{metrics['median_result_age_ms']:.0f}/{metrics['p95_result_age_ms']:.0f} ms median/p95"
            if metrics["median_result_age_ms"] is not None else "pending"
        )
        details = (f"Detector: {self.vision.detector_state}\nModel: {OBJECT_DETECTOR_MODEL}\n"
                   f"Ultrasonic event vision: {self.sensor_event_vision.status}\n"
                   f"Profile: {metrics['performance_mode']} · target {metrics['target_inference_fps']:.1f} FPS\n"
                   f"Inference: {metrics['inference_fps']:.2f} FPS · average {metrics['average_inference_ms'] or 0:.1f} ms · p95 {metrics['p95_inference_ms'] or 0:.1f} ms\n"
                   f"{stage_text}\nResult age: {result_age}\n"
                   f"Model load: {metrics['model_load_ms'] or 0:.1f} ms\nCamera: {self.camera.state} · {camera['actual_resolution']} · {camera['observed_fps']:.1f} capture FPS\n"
                   f"Process CPU: {resource.get('cpu_process_one_core_percent') or 0:.1f}% of one core · RAM {resource.get('process_rss_mb') or 0:.0f} MB\n"
                   f"Queue replacements: {metrics['queue_replacements']} · scheduled skips: {metrics['scheduled_skips']} · result replacements: {metrics['display_replacements']}\n"
                   f"Last detector error: {self.vision.last_error or 'None'}")
        ctk.CTkLabel(window, text=details, justify="left", anchor="nw", text_color=COLORS["text"], font=("Consolas", 10)).pack(fill="both", expand=True, padx=20, pady=10)

    def _show_event_detail(self, record):
        timestamp, event, details = record
        window = self._new_view("SentinelScan - Event detail", f"{timestamp} · {event}")
        ctk.CTkLabel(window, text=details, justify="left", anchor="nw", wraplength=700, text_color=COLORS["text"]).pack(fill="x", padx=18, pady=10)
        evidence_paths = []
        try:
            metadata = json.loads(details)
            if isinstance(metadata, dict):
                evidence_paths = [metadata.get("original_image"),
                                  metadata.get("annotated_image")]
            else:
                evidence_paths = []
        except (TypeError, json.JSONDecodeError):
            match = re.search(r"(?:^|[;, ]+)image=(.+?)(?:;|$)", details)
            evidence_paths = [match.group(1).strip() if match else ""]
        from pathlib import Path
        existing_paths = [Path(path) for path in evidence_paths
                          if path and str(path).lower() != "unavailable"
                          and Path(path).is_file()]
        if existing_paths:
            image_row = ctk.CTkFrame(window, fg_color="transparent")
            image_row.pack(fill="both", expand=True, padx=12, pady=10)
            window._evidence_photos = []
            for path in existing_paths:
                try:
                    with Image.open(path) as source:
                        image = source.convert("RGB")
                    image.thumbnail((350, 320))
                    photo = ctk.CTkImage(light_image=image, dark_image=image,
                                         size=image.size)
                    window._evidence_photos.append(photo)
                    label = ctk.CTkLabel(image_row, image=photo, text=path.name,
                                         compound="top")
                    label.pack(side="left", fill="both", expand=True, padx=5)
                except (OSError, ValueError) as exc:
                    ctk.CTkLabel(image_row, text=f"Evidence could not be opened: {exc}",
                                 text_color=COLORS["red"]).pack(side="left", padx=5)
        else:
            ctk.CTkLabel(window, text="No saved image evidence is attached to this event.", text_color=COLORS["muted"]).pack(padx=18, pady=10)

    def _toggle_camera_expand(self):
        """Show the same camera feed in a preview-only window, without a new loop."""
        if not self._camera_expanded:
            try:
                self._camera_preview_grid_options = {
                    key: value for key, value in self.camera_preview.grid_info().items()
                    if key != "in"
                }
                row_options = self.camera_box.grid_rowconfigure(1)
                self._camera_preview_row_minsize = int(row_options.get("minsize", 0))
                self.camera_box.grid_rowconfigure(
                    1, minsize=max(self._camera_preview_row_minsize,
                                   self.camera_preview.winfo_height())
                )
                self.camera_preview.grid_remove()
                self.camera_preview.configure(image=self._empty_camera_image, text="")
                self._preview_photo = None
                self._preview_photo_size = None
                window = ctk.CTkToplevel(self)
                self._expanded_camera_window = window
                window.title(f"{APP_NAME} | Live Camera")
                window.geometry("1000x650")
                window.minsize(480, 320)
                window.protocol("WM_DELETE_WINDOW", self._toggle_camera_expand)
                window.bind("<Configure>", self._schedule_preview_resize, add="+")
                preview = ctk.CTkLabel(
                    window, text="Waiting for camera frame",
                    fg_color=COLORS["radar_bg"], text_color=COLORS["muted"],
                    corner_radius=8, font=("Segoe UI", 11),
                )
                preview.pack(fill="both", expand=True, padx=8, pady=8)
                preview.bind("<Configure>", self._schedule_preview_resize, add="+")
                self._expanded_camera_preview = preview
                self._camera_expanded = True
            except (tk.TclError, ValueError):
                self._camera_expanded = False
                if self._expanded_camera_window is not None:
                    try:
                        self._expanded_camera_window.destroy()
                    except tk.TclError:
                        pass
                self._expanded_camera_window = None
                self._expanded_camera_preview = None
                self.camera_box.grid_rowconfigure(
                    1, minsize=self._camera_preview_row_minsize or 0
                )
                self.camera_preview.grid(**(self._camera_preview_grid_options or {}))
                logging.exception("Could not expand the camera preview")
                return
            self.expand_camera_button.configure(text="RESTORE")
            self._preview_photo = None
            self._preview_photo_size = None
            self._render_selected_preview()
            self._schedule_preview_resize()
            return

        try:
            window = self._expanded_camera_window
            preview = self._expanded_camera_preview
            self._camera_expanded = False
            self._expanded_camera_window = None
            self._expanded_camera_preview = None
            for widget in (window, preview):
                if widget is not None:
                    self._preview_resize_event_sizes.pop(id(widget), None)
            self._set_preview_message("", image=self._empty_camera_image)
            if window is not None:
                window.destroy()
            self.camera_box.grid_rowconfigure(
                1, minsize=self._camera_preview_row_minsize or 0
            )
            self.camera_preview.grid(**(self._camera_preview_grid_options or {}))
        except tk.TclError:
            logging.exception("Could not restore the camera preview")
            return
        self._camera_preview_grid_options = None
        self._camera_preview_row_minsize = None
        self.expand_camera_button.configure(text="EXPAND")
        self._preview_photo = None
        self._preview_photo_size = None
        if self.last_frame is None:
            self._set_preview_message("Camera stopped", image=self._empty_camera_image)
        else:
            self._set_preview_mode(self._preview_mode)
        self._schedule_preview_resize()

    def _active_preview_widget(self):
        return getattr(self, "_expanded_camera_preview", None) or self.camera_preview

    def _preview_widgets(self):
        widgets = [self.camera_preview]
        expanded = getattr(self, "_expanded_camera_preview", None)
        if expanded is not None:
            widgets.append(expanded)
        return widgets

    def _set_preview_message(self, text, image=None):
        image = self._empty_camera_image if image is None else image
        for widget in self._preview_widgets():
            widget.configure(image=image, text=text)

    def _schedule_preview_resize(self, _event=None):
        """Debounce geometry changes and keep the preview box at source AR."""
        if _event is not None:
            widget = getattr(_event, "widget", None)
            dimensions = (getattr(_event, "width", None),
                          getattr(_event, "height", None))
            if not hasattr(self, "_preview_resize_event_sizes"):
                self._preview_resize_event_sizes = {}
            last_dimensions = self._preview_resize_event_sizes.get(id(widget))
            if dimensions == last_dimensions:
                return
            self._preview_resize_event_sizes[id(widget)] = dimensions
        # A preview label resize is handled by the camera timer; only window
        # geometry events should trigger a resize while the preview is expanded.
        if (getattr(self, "_camera_expanded", False) and _event is not None
                and getattr(_event, "widget", None) is self._expanded_camera_preview):
            return
        if self.closing or self._preview_resize_after_id is not None:
            return
        # A short timer coalesces Configure bursts without allowing a chain of
        # idle callbacks to starve camera/render timers while geometry settles.
        self._preview_resize_after_id = self.after(40, self._resize_camera_preview)

    def _resize_camera_preview(self):
        self._preview_resize_after_id = None
        if self.closing:
            return
        if self._camera_expanded:
            preview = self._active_preview_widget()
            if preview.winfo_width() < 160:
                return
            self._render_selected_preview()
            return
        width = self.camera_preview.winfo_width()
        if width < 160:
            return
        frame = self.last_frame
        if frame is not None:
            source_height, source_width = frame.shape[:2]
        else:
            source_width, source_height = self.camera.width, self.camera.height
        target_height = self._preview_height_for_width(
            width, source_width, source_height
        )
        if abs(self.camera_preview.winfo_height() - target_height) > 1:
            self.camera_preview.configure(height=target_height)

        # Resizing the window must also rescale the currently selected view;
        # Annotated mode keeps its source frame and Raw keeps its latest packet.
        self._render_selected_preview()

    def _render_selected_preview(self):
        if self.last_frame is None:
            return
        captured_at = getattr(self, "_last_camera_frame_captured_at", None)
        timestamp = captured_at if captured_at is not None else time.monotonic()
        overlays = ()
        if self._preview_mode == "Annotated":
            overlays = self.vision.display_detections(timestamp, self.camera.generation)
            self._update_annotated_summary(overlays)
        self._show_preview_frame(self.last_frame, overlays)

    @staticmethod
    def _preview_height_for_width(width, source_width, source_height):
        if source_width <= 0 or source_height <= 0:
            return 1
        return max(1, round(float(width) * source_height / source_width))

    @staticmethod
    def _camera_poll_delay(callback_elapsed_ms, active=True):
        """Schedule start-to-start at target FPS without adding work time twice."""
        if not active:
            return 350
        return max(10, round(1000.0 / CAMERA_RENDER_FPS - max(0.0, callback_elapsed_ms)))

    def _start_camera(self):
        started = self.camera.start()
        generation = self.camera.generation
        if generation != self._camera_generation_seen:
            self.vision.set_generation(generation)
            self._camera_generation_seen = generation
            self._clear_camera_observation("AI waiting for a fresh camera frame")
        if not started and self.camera.state == self.camera.STOPPING:
            self._set_preview_message("Restart queued · waiting for camera release")
        self._refresh_status_ui()
        self._refresh_camera_buttons()
        if self.camera.state == self.camera.ERROR and self.camera.error:
            self.camera_visual_status = "INSUFFICIENT VISUAL DATA"
            self._set_camera_visual(self.camera_visual_status)

    def _stop_camera(self):
        self.camera.stop(wait=False)
        self.vision.set_generation(self.camera.generation)
        self._camera_generation_seen = self.camera.generation
        self._clear_camera_observation("AI observation cleared · camera stopped")
        self.camera_change = None
        self.camera_change_time = None
        self.camera_streak = 0
        self._set_preview_message("Releasing camera…", image=self._empty_camera_image)
        self.camera_visual_status = "INSUFFICIENT VISUAL DATA"
        self._set_camera_visual(self.camera_visual_status)
        self._refresh_status_ui()
        self._refresh_camera_buttons()
        self._refresh_fusion()

    def _clear_camera_observation(self, status_text):
        """Drop every UI reference to frames and detections from the prior session."""
        # Detach Tk's image handle before releasing the Python CTkImage owner.
        self._set_preview_message("Camera stopped", image=self._empty_camera_image)
        self.last_frame = None
        self._last_camera_frame_captured_at = None
        self._last_camera_frame_captured_wall_time = None
        self._preview_source_shape = None
        self._last_vision_result = None
        self._vision_result_stale = True
        self._last_overlay_summary = None
        self._preview_photo = None
        self._preview_photo_size = None
        self._logged_ai_tracks.clear()
        self.preview_age_label.configure(text="WAITING FOR A LIVE CAMERA FRAME")
        self.vision_result_label.configure(text=status_text, text_color=COLORS["muted"])

    def _refresh_camera_buttons(self):
        state = self.camera.state
        active = state in (self.camera.STARTING, self.camera.RUNNING, self.camera.RECOVERING)
        self.camera_start_button.configure(state="disabled" if active else "normal")
        self.camera_stop_button.configure(state="normal" if active else "disabled")
        can_capture = state == self.camera.RUNNING and not self._reference_capture_pending
        self.reference_button.configure(state="normal" if can_capture else "disabled")

    @staticmethod
    def _write_reference_image(path, frame):
        from pathlib import Path

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), frame):
            raise OSError("OpenCV could not write the reference image")
        return str(path)

    def _reference_capture_completed(self, future, source_captured_at):
        try:
            path = future.result()
            result = (True, path, source_captured_at, None)
        except Exception as exc:
            result = (False, str(REFERENCE_IMAGE_FILE), source_captured_at, str(exc))
        try:
            self._reference_capture_results.put_nowait(result)
        except queue.Full:
            logging.error("Reference capture result queue unexpectedly full")

    def _poll_reference_capture_result(self):
        try:
            saved, path, source_captured_at, error = self._reference_capture_results.get_nowait()
        except queue.Empty:
            return
        self._reference_capture_pending = False
        self._refresh_camera_buttons()
        if saved:
            self._log(
                "CAMERA REFERENCE",
                f"Original camera frame saved: {path}; source_captured_at={source_captured_at:.3f}",
            )
        else:
            details = f"Original frame save failed: {error}"
            self._log("CAMERA REFERENCE ERROR", details)
            label = getattr(self, "vision_result_label", None)
            if label is not None:
                label.configure(text=details, text_color=COLORS["red"])

    def _capture_reference(self):
        if self.camera.state != self.camera.RUNNING or self.last_frame is None:
            messagebox.showinfo("Capture reference", "Start the camera and wait for a live frame first.")
            return
        if self._reference_capture_pending:
            return
        source_captured_at = (self._last_camera_frame_captured_wall_time
                              if self._last_camera_frame_captured_wall_time is not None
                              else time.time())
        try:
            frame = self.last_frame
            future = self._reference_capture_executor.submit(
                self._write_reference_image, REFERENCE_IMAGE_FILE, frame
            )
            self._reference_capture_pending = True
            self._reference_capture_future = future
            future.add_done_callback(
                lambda completed: self._reference_capture_completed(
                    completed, source_captured_at
                )
            )
            self.reference_frame = frame
            self.vision.set_reference(self.reference_frame)
            self.camera_streak = 0
            self.camera_change = False
            self.camera_change_time = time.monotonic()
            self.camera_change_ratio = 0.0
            self.camera_visual_status = "NO VISUAL CHANGE"
            self._set_camera_visual(self.camera_visual_status)
            self._refresh_camera_buttons()
            self._refresh_fusion()
        except (OSError, cv2.error, RuntimeError) as exc:
            self._reference_capture_pending = False
            self._refresh_camera_buttons()
            logging.exception("Could not save camera reference")
            messagebox.showerror("Reference image failed", str(exc))

    def _set_camera_visual(self, status):
        colors = {
            "NO VISUAL CHANGE": COLORS["green"],
            "POSSIBLE VISUAL CHANGE": COLORS["amber"],
            "VERIFYING POSSIBLE CHANGE": COLORS["amber"],
            "INSUFFICIENT VISUAL DATA": COLORS["muted"],
        }
        self.camera_visual_label.configure(text=status, text_color=colors.get(status, COLORS["red"]))

    def _set_preview_mode(self, mode):
        self._preview_mode = mode if mode in ("Annotated", "Raw") else "Annotated"
        if self.last_frame is not None:
            self._render_selected_preview()
        else:
            self.preview_age_label.configure(text="WAITING FOR A LIVE CAMERA FRAME")
            self._set_preview_message("Waiting for camera")

    def _update_annotated_summary(self, overlays):
        """Describe only boxes currently drawn; predictions remain explicit."""
        if overlays:
            counts = Counter(str(item.get("class", "unknown")) for item in overlays)
            summary = " | ".join(f"{name} x{count}" for name, count in counts.items())
            predicted_count = sum(bool(item.get("predicted")) for item in overlays)
            qualifier = f" · {predicted_count} predicted" if predicted_count else ""
            text = f"LIVE AI OVERLAY · {len(overlays)} objects · {summary}{qualifier}"
            color = COLORS["blue"]
        else:
            text = "LIVE CAMERA · no active detection overlays"
            color = COLORS["muted"]
        if getattr(self, "_last_overlay_summary", None) != text:
            self._last_overlay_summary = text
            self.vision_result_label.configure(text=text, text_color=color)

    def _show_preview_frame(self, frame, detections=()):
        if frame is None:
            return
        started = time.perf_counter()
        try:
            preview = self._active_preview_widget()
            preview_width = max(160, preview.winfo_width() - 16)
            preview_height = max(100, preview.winfo_height() - 10)
            fitted = self._fit_preview_frame(frame, preview_width, preview_height)
            annotation_started = time.perf_counter()
            if detections:
                fitted = fitted.copy()
                scaled = self._scale_detections(
                    detections, frame.shape[:2], fitted.shape[:2]
                )
                VisionWorker._draw_detections(fitted, scaled)
            annotation_durations = getattr(self, "_annotation_durations_ms", None)
            if annotation_durations is not None:
                annotation_durations.append(
                    (time.perf_counter() - annotation_started) * 1000.0
                )
            conversion_started = time.perf_counter()
            rgb = cv2.cvtColor(fitted, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            conversion_durations = getattr(self, "_conversion_durations_ms", None)
            if conversion_durations is not None:
                conversion_durations.append(
                    (time.perf_counter() - conversion_started) * 1000.0
                )
            display_started = time.perf_counter()
            if self._preview_photo is None or self._preview_photo_size != image.size:
                preview_photo = _LivePreviewImage(
                    light_image=image, dark_image=image, size=image.size
                )
                # Keep the displayed PhotoImage alive until Tk switches to the
                # replacement image.
                preview.configure(image=preview_photo, text="")
                self._preview_photo = preview_photo
                self._preview_photo_size = image.size
            else:
                appearance_mode = ctk.get_appearance_mode().lower()
                widget_scaling = preview._get_widget_scaling()
                updated = self._preview_photo.update_frame(
                    image, widget_scaling, appearance_mode
                )
                if not updated:
                    preview_photo = _LivePreviewImage(
                        light_image=image, dark_image=image, size=image.size
                    )
                    preview.configure(image=preview_photo, text="")
                    self._preview_photo = preview_photo
            display_durations = getattr(self, "_display_durations_ms", None)
            if display_durations is not None:
                display_durations.append(
                    (time.perf_counter() - display_started) * 1000.0
                )
            self._render_times.append(time.monotonic())
            self._render_times = [stamp for stamp in self._render_times
                                  if time.monotonic() - stamp <= 2.0]
        except (cv2.error, OSError, ValueError) as exc:
            logging.exception("Camera preview rendering failed")
            self._set_preview_message(f"Preview error: {exc}")
        finally:
            durations = getattr(self, "_render_durations_ms", None)
            if durations is not None:
                durations.append((time.perf_counter() - started) * 1000.0)

    @staticmethod
    def _fit_preview_frame(frame, target_width, target_height):
        """Fit one frame to its display box while preserving its aspect ratio."""
        height, width = frame.shape[:2]
        scale = min(float(target_width) / width, float(target_height) / height)
        resized_width = max(1, int(round(width * scale)))
        resized_height = max(1, int(round(height * scale)))
        if (resized_width, resized_height) == (width, height):
            return frame
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        return cv2.resize(
            frame, (resized_width, resized_height), interpolation=interpolation
        )

    @staticmethod
    def _scale_detections(detections, source_shape, target_shape):
        """Scale observation boxes to a resized live preview without mutating them."""
        source_height, source_width = source_shape
        target_height, target_width = target_shape
        if source_width <= 0 or source_height <= 0:
            return ()
        scale_x = target_width / source_width
        scale_y = target_height / source_height
        scaled = []
        for detection in detections:
            try:
                x, y, width, height = map(float, detection["box_xywh"])
                item = dict(detection)
                item["box_xywh"] = (
                    x * scale_x, y * scale_y, width * scale_x, height * scale_y
                )
                scaled.append(item)
            except (KeyError, TypeError, ValueError):
                continue
        return tuple(scaled)

    @staticmethod
    def _fresh_overlay_detections(result, generation, now):
        """Return actual observations only while their age and camera generation are valid."""
        if result is None or result.generation != generation:
            return ()
        if max(0.0, float(now) - result.captured_at) > VISION_OVERLAY_MAX_AGE_SECONDS:
            return ()
        return result.detections

    def _update_camera_ui(self):
        callback_started = time.monotonic()
        self.camera_after_id = None
        if self.closing:
            return
        if self._camera_callback_due_at is not None:
            self._camera_callback_lags_ms.append(
                max(0.0, callback_started - self._camera_callback_due_at) * 1000.0
            )
            self._camera_callback_due_at = None
        self.camera.service_pending_start()
        generation = self.camera.generation
        if generation != self._camera_generation_seen:
            self._camera_generation_seen = generation
            self.vision.set_generation(generation)
            self._last_vision_result = None
            self._vision_result_stale = False
            self._logged_ai_tracks.clear()
            self.last_frame = None
            self._last_camera_frame_captured_at = None
            self._last_camera_frame_captured_wall_time = None
            self._preview_source_shape = None
        state = self.camera.state
        packet = self.camera.get_frame_packet()
        now = time.monotonic()
        if (self._last_vision_result is not None
                and now - self._last_vision_result.captured_at > VISION_OVERLAY_MAX_AGE_SECONDS):
            self._last_vision_result = None
            self._vision_result_stale = True
            self.vision_result_label.configure(
                text="AI RESULT STALE · waiting for a fresh frame", text_color=COLORS["amber"]
            )
            if self._preview_mode == "Annotated":
                if packet is not None:
                    self._show_preview_frame(packet.frame)
                elif self.last_frame is not None:
                    self._show_preview_frame(self.last_frame)
                self.preview_age_label.configure(text="LIVE FRAME · AI RESULT STALE")
        if packet is not None and state == self.camera.RUNNING:
            frame = packet.frame
            self.last_frame = frame
            self._last_camera_frame_captured_at = packet.captured_at
            self._last_camera_frame_captured_wall_time = packet.captured_wall_time
            if self._preview_source_shape != frame.shape[:2]:
                self._preview_source_shape = frame.shape[:2]
                self._schedule_preview_resize()
            self.vision.submit(frame, captured_at=packet.captured_at,
                               sequence=packet.sequence, generation=packet.generation,
                               captured_wall_time=packet.captured_wall_time)
            if self._preview_mode == "Raw":
                self._show_preview_frame(frame)
                frame_age_ms = max(0.0, time.monotonic() - packet.captured_at) * 1000.0
                self.preview_age_label.configure(
                    text=f"LIVE CAMERA FRAME Â· {frame_age_ms:.0f} ms old"
                )
            else:
                # Always render the newest packet. Predictions are computed
                # only from real detector observations and are display-only.
                overlays = self.vision.display_detections(
                    packet.captured_at, packet.generation
                )
                self._show_preview_frame(frame, overlays)
                self._update_annotated_summary(overlays)
                frame_age_ms = max(0.0, time.monotonic() - packet.captured_at) * 1000.0
                if overlays:
                    observation_age_ms = max(
                        float(item.get("observation_age_seconds", 0.0)) * 1000.0
                        for item in overlays
                    )
                    overlay_status = "predicted" if any(
                        item.get("predicted") for item in overlays
                    ) else "observed"
                    self.preview_age_label.configure(
                        text=(f"LIVE ANNOTATED · frame {frame_age_ms:.0f} ms · "
                              f"{overlay_status} overlay {observation_age_ms:.0f} ms")
                    )
                else:
                    self.preview_age_label.configure(
                        text=f"LIVE ANNOTATED · frame {frame_age_ms:.0f} ms · no active overlays"
                    )
        vision_result = self.vision.get_result()
        if vision_result is not None:
            if (vision_result.generation == self.camera.generation and
                    (self._last_vision_result is None or
                     vision_result.sequence >= self._last_vision_result.sequence)):
                self._apply_vision_result(vision_result)
        elif state == self.camera.STARTING:
            self._set_preview_message("Opening camera…")
            self.camera_visual_status = "INSUFFICIENT VISUAL DATA"
            self._set_camera_visual(self.camera_visual_status)
        elif state == self.camera.RUNNING:
            if self.last_frame is None:
                self._set_preview_message("Waiting for first frame…")
            self.camera_visual_status = "INSUFFICIENT VISUAL DATA" if self.reference_frame is None else self.camera_visual_status
            self._set_camera_visual(self.camera_visual_status)
        elif state == self.camera.RECOVERING:
            self._clear_camera_observation("AI waiting for camera reconnection")
            self._set_preview_message("Reconnecting camera…")
        elif state == self.camera.STOPPING:
            self._set_preview_message("Releasing camera…")
        elif state == self.camera.ERROR:
            self._clear_camera_observation("AI unavailable · camera error")
            self._set_preview_message("Camera unavailable")
            self.camera_visual_status = "INSUFFICIENT VISUAL DATA"
            self.camera_change = None
            self.camera_change_time = None
            self.last_frame = None
            self._set_camera_visual(self.camera_visual_status)
            if self._camera_error_logged != self.camera.error:
                self._log("CAMERA ERROR", self.camera.error or "Unknown camera error")
                self._camera_error_logged = self.camera.error
        else:
            self._set_preview_message("Camera stopped")
            self.camera_visual_status = "INSUFFICIENT VISUAL DATA"
            self.camera_change = None
            self.camera_change_time = None
            self._set_camera_visual(self.camera_visual_status)
        self._poll_reference_capture_result()
        if state != self._last_camera_state:
            self._last_camera_state = state
            self._refresh_status_ui()
        if now - self._camera_ui_metrics_refresh_at >= 0.25:
            self._camera_ui_metrics_refresh_at = now
            self._refresh_camera_diagnostics()
            self._refresh_fusion()
            self._refresh_camera_buttons()
        active = state in (
            self.camera.STARTING, self.camera.RUNNING, self.camera.RECOVERING,
            self.camera.STOPPING,
        )
        delay = self._camera_poll_delay(
            (time.monotonic() - callback_started) * 1000.0, active
        )
        self._camera_callback_due_at = time.monotonic() + delay / 1000.0
        self.camera_after_id = self.after(delay, self._update_camera_ui)

    def _apply_vision_result(self, result):
        if (result.generation != self.camera.generation
                or self.camera.state != self.camera.RUNNING):
            return
        source_age = max(0.0, time.monotonic() - result.captured_at)
        if source_age > VISION_RESULT_STALE_SECONDS:
            self._vision_result_stale = True
            self.vision_result_label.configure(
                text="AI RESULT STALE · discarded", text_color=COLORS["amber"]
            )
            if self._preview_mode == "Annotated" and self.last_frame is not None:
                self._show_preview_frame(self.last_frame)
                self.preview_age_label.configure(text="LIVE FRAME · AI RESULT STALE")
            return
        self._last_vision_result = result
        self._vision_result_stale = False
        if result.brightness_mean is not None and result.sharpness_variance is not None:
            self._frame_quality = (result.brightness_mean, result.sharpness_variance)
        # Annotated mode displays the worker's exact inference source frame;
        # Raw mode continues to render newest camera packets in the UI loop.
        if result.error:
            self.camera_change = None
            self.camera_change_time = None
            self.camera_change_ratio = None
            self.camera_streak = 0
            self.camera_visual_status = "INSUFFICIENT VISUAL DATA"
            self._set_camera_visual(self.camera_visual_status)
        else:
            ratio = result.change_ratio
            self.camera_change_ratio = ratio
            if ratio is None:
                self.camera_change = None
                self.camera_change_time = None
                self.camera_streak = 0
                self.camera_visual_status = "INSUFFICIENT VISUAL DATA"
            else:
                raw_change = ratio >= VISUAL_CHANGE_THRESHOLD
                self.camera_streak = self.camera_streak + 1 if raw_change else 0
                self.camera_change = self.camera_streak >= 2 if raw_change else False
                self.camera_change_time = result.captured_at
                if self.camera_change:
                    self.camera_visual_status = "POSSIBLE VISUAL CHANGE"
                elif raw_change:
                    self.camera_visual_status = "VERIFYING POSSIBLE CHANGE"
                else:
                    self.camera_visual_status = "NO VISUAL CHANGE"
            self._set_camera_visual(self.camera_visual_status)
        detector_state = self.vision.detector_state
        inference_ms = result.inference_ms
        if result.detections:
            class_counts = Counter(str(item["class"]) for item in result.detections)
            summary = " | ".join(
                f"{name} x{count}" for name, count in class_counts.items()
            )
            latency = f"{inference_ms:.0f} ms" if inference_ms is not None else "latency unavailable"
            detector_text = (
                f"AI CPU · {len(result.detections)} objects · {summary} · "
                f"captured {self._capture_time_text(result)} · source age {source_age * 1000:.0f} ms · "
                f"inference {latency}"
            )
            detector_color = COLORS["blue"]
            self._log_newly_tracked_detections(result)
        elif detector_state.startswith("READY"):
            latency = f"{inference_ms:.0f} ms" if inference_ms is not None else "latency unavailable"
            detector_text = (
                f"AI CPU · no objects above threshold · captured {self._capture_time_text(result)} · "
                f"source age {source_age * 1000:.0f} ms · inference {latency}"
            )
            detector_color = COLORS["muted"]
        elif detector_state == "MODEL MISSING":
            detector_text = "AI unavailable · model file missing"
            detector_color = COLORS["muted"]
        elif detector_state == "UNAVAILABLE":
            detector_text = f"AI unavailable · {self.vision.last_error or 'runtime error'}"
            detector_color = COLORS["red"]
        else:
            detector_text = f"AI · {detector_state.lower()}"
            detector_color = COLORS["muted"]
        if result.error:
            detector_text = f"INFERENCE ERROR · {result.error}"
            detector_color = COLORS["red"]
        self.vision_result_label.configure(text=detector_text, text_color=detector_color)

    @staticmethod
    def _capture_time_text(result):
        if result.captured_wall_time is None:
            return "time unavailable"
        return datetime.fromtimestamp(result.captured_wall_time).astimezone().strftime("%H:%M:%S.%f")[:-3]

    def _log_newly_tracked_detections(self, result):
        """Log persistent model tracks without claiming semantic confirmation."""
        newly_tracked = [
            item for item in result.detections
            if item.get("newly_tracked")
            and item.get("track_id") not in self._logged_ai_tracks
        ]
        if not newly_tracked:
            return

        for item in newly_tracked:
            track_id = item.get("track_id")
            self._logged_ai_tracks.add(track_id)
            self._log(
                "AI DETECTION",
                f"class={item['class']}; confidence={item['confidence']:.3f}; "
                f"persistence={item.get('persistence', 2)}; track={track_id}; "
                "image capture is manual only",
            )

    def _refresh_camera_diagnostics(self):
        metrics = self.camera.status_snapshot()
        resource_metrics = self.resource_monitor.sample()
        self.vision.set_resource_snapshot(resource_metrics)
        sample_now = time.monotonic()
        if sample_now - self._resource_history_sample_at >= 1.0:
            self._resource_history_sample_at = sample_now
            cpu_sample = resource_metrics.get("cpu_process_one_core_percent")
            memory_sample = resource_metrics.get("process_rss_mb")
            if cpu_sample is not None and memory_sample is not None:
                self._resource_history.append({"cpu": float(cpu_sample), "memory": float(memory_sample)})
        if self.camera.state in (self.camera.STOPPED, self.camera.ERROR):
            model_state = self.vision.detector_state
            if model_state == "MODEL MISSING":
                state_text, state_color = self.vision.last_error or "MODEL MISSING", COLORS["red"]
            elif model_state == "UNAVAILABLE":
                state_text, state_color = f"MODEL INCOMPATIBLE / UNAVAILABLE · {self.vision.last_error or 'see diagnostics'}", COLORS["red"]
            elif model_state.startswith("READY"):
                state_text, state_color = "MODEL VALIDATED · start camera to analyze", COLORS["green"]
            else:
                state_text, state_color = "AI disabled" if model_state == "DISABLED" else "AI model validation pending", COLORS["muted"]
            self.vision_result_label.configure(text=state_text, text_color=state_color)
        backend = metrics["backend"]
        resolution = metrics["actual_resolution"]
        fps = metrics["observed_fps"]
        vision_metrics = self.vision.metrics_snapshot()
        fps_text = f"{fps:.1f} fps" if fps > 0 else "fps pending"
        ui_fps = (
            (len(self._render_times) - 1) / (self._render_times[-1] - self._render_times[0])
            if len(self._render_times) >= 2 and self._render_times[-1] > self._render_times[0]
            else 0.0
        )
        average = vision_metrics["average_inference_ms"]
        p95 = vision_metrics["p95_inference_ms"]
        latency_text = f"{average:.0f}/{p95:.0f} ms avg/p95" if average is not None else "latency pending"
        result_age_stats = (
            f"{vision_metrics['median_result_age_ms']:.0f}/{vision_metrics['p95_result_age_ms']:.0f} ms median/p95"
            if vision_metrics["median_result_age_ms"] is not None else "result age pending"
        )
        render_samples = sorted(self._render_durations_ms)
        render_avg = sum(render_samples) / len(render_samples) if render_samples else 0.0
        render_p95 = (render_samples[min(len(render_samples) - 1,
                                         int(0.95 * (len(render_samples) - 1)))]
                      if render_samples else 0.0)
        conversion_avg = (sum(self._conversion_durations_ms) /
                          len(self._conversion_durations_ms)
                          if self._conversion_durations_ms else 0.0)
        display_avg = (sum(self._display_durations_ms) /
                       len(self._display_durations_ms)
                       if self._display_durations_ms else 0.0)
        annotation_avg = (sum(self._annotation_durations_ms) /
                          len(self._annotation_durations_ms)
                          if self._annotation_durations_ms else 0.0)
        callback_lag = self._camera_callback_lags_ms[-1] if self._camera_callback_lags_ms else 0.0
        cpu = resource_metrics.get("cpu_process_one_core_percent")
        rss = resource_metrics.get("process_rss_mb")
        free = resource_metrics.get("available_memory_gib")
        resource_text = (f"CPU {cpu:.0f}%/core · RAM {rss:.0f} MB · free {free:.1f} GB"
                         if cpu is not None and rss is not None and free is not None
                         else "resource metrics initializing")
        throttle_reason = vision_metrics["throttle_reason"]
        warning = (f" · THROTTLED: {throttle_reason}" if throttle_reason
                   else " · PERFORMANCE THROTTLED" if vision_metrics["performance_warning"] else "")
        result_age = (
            f"{max(0.0, time.monotonic() - self._last_vision_result.captured_at) * 1000:.0f} ms"
            if self._last_vision_result is not None else "STALE" if self._vision_result_stale else "n/a"
        )
        live_frame_age = (
            f"{max(0.0, time.monotonic() - self._last_camera_frame_captured_at) * 1000:.0f} ms"
            if self._last_camera_frame_captured_at is not None else "n/a"
        )
        if self._frame_quality is None:
            quality_text = " · frame quality pending"
        else:
            brightness, sharpness = self._frame_quality
            flags = []
            if brightness < 35:
                flags.append("low light")
            elif brightness > 220:
                flags.append("bright highlights")
            if sharpness < 15:
                flags.append("soft / low detail")
            quality_text = (f" · luminance {brightness:.0f}/255 · sharpness {sharpness:.0f}"
                            + (f" · CHECK {' / '.join(flags)}" if flags else ""))
        text = (f"CAM {backend} · {resolution} · capture {fps_text} · read {metrics['read_latency_ms']:.1f} ms\n"
                f"Read failures {metrics['read_failures']} · capture replacements {metrics['dropped_frames']} · "
                f"AI {vision_metrics['inference_fps']:.1f}/{vision_metrics['target_inference_fps']:.1f} fps · "
                f"{latency_text} · end-to-end {result_age_stats} · UI {ui_fps:.1f} fps · "
                f"live frame age {live_frame_age} · AI source display age {result_age} · "
                f"skips {vision_metrics['scheduled_skips']} · result replacements {vision_metrics['display_replacements']} · "
                f"stale input drops {vision_metrics['stale_frames_dropped']} · retry {metrics['retry_count']}\n"
                f"{resource_text}{warning}{quality_text}")
        extra = (f"render {render_avg:.1f}/{render_p95:.1f} ms avg/p95 "
                 f"(annotate {annotation_avg:.1f}, convert {conversion_avg:.1f}, widget {display_avg:.1f} ms) Â· "
                 f"callback lag {callback_lag:.1f} ms Â· camera worker {int(self.camera.thread_alive)} Â· "
                 f"preview callbacks {int(not self.closing)} Â· queues cam/AI "
                 f"{self.camera.frames.qsize()}/1, {self.vision._frames.qsize()}/1")
        self.camera_diagnostics_label.configure(text=f"{text}\n{extra}")
    def _toggle_baseline(self):
        if not self.baseline_recording:
            if not self.hardware_connected:
                messagebox.showinfo("Create baseline", "Connect the Arduino first; demo readings are not used for a real baseline.")
                return
            self.baseline.samples.clear()
            self.baseline_recording = True
            self.baseline_button.configure(text="Save Baseline")
            self._log("BASELINE", "Recording valid distance samples by servo angle; allow a full scan to repeat several times.")
            return
        self.baseline_recording = False
        self.baseline_button.configure(text="Create Baseline")
        try:
            saved_angles = self.baseline.save()
            self._log("BASELINE", f"Saved {saved_angles} angle bins with at least 3 samples each to {self.baseline.path}")
            if not saved_angles:
                messagebox.showwarning("Baseline incomplete", "No angle had enough valid samples. Run another full scan and try again.")
        except OSError as exc:
            logging.exception("Could not save ultrasonic baseline")
            messagebox.showerror("Baseline save failed", str(exc))

    def _abort_baseline_recording(self, reason):
        if self.baseline_recording:
            self.baseline_recording = False
            self.baseline_button.configure(text="Create Baseline")
            self._log("BASELINE", f"Recording stopped: {reason}; unsaved samples were not saved.")

    def _reset_baseline(self):
        self.baseline_recording = False
        self.baseline.samples.clear()
        self.baseline.values.clear()
        self.baseline_button.configure(text="Create Baseline")
        try:
            self.baseline.path.unlink(missing_ok=True)
            self.ultrasonic_change = None
            self.ultrasonic_change_time = None
            self.ultrasonic_streak = 0
            self._refresh_fusion()
            self._log("BASELINE", "Ultrasonic baseline reset by user")
        except OSError as exc:
            logging.exception("Could not reset ultrasonic baseline")
            messagebox.showerror("Baseline reset failed", str(exc))

    def _animate_radar(self):
        self.radar_after_id = None
        if self.closing:
            return
        active = self.radar.animate()
        self.radar_after_id = self.after(50 if active else 200, self._animate_radar)

    def _toggle_radar_display(self):
        """Pause only radar painting; sensor polling and logging remain active."""
        paused = not self.radar.display_paused
        if not self.radar.set_display_paused(paused):
            return
        self.radar_display_button.configure(
            text="RESUME DISPLAY" if paused else "PAUSE DISPLAY"
        )
        self.radar_display_status.configure(
            text="PAUSED | INPUT LIVE" if paused else "LIVE",
            text_color=COLORS["amber"] if paused else COLORS["muted"],
        )

    def _clear_radar_history(self):
        """Clear the radar's visual trail without changing event or sensor data."""
        self.radar.clear_history()

    def _refresh_radar_direction(self):
        if not hasattr(self, "radar_direction_label"):
            return
        if self.demo_active:
            prefix = "DEMO SWEEP"
            available = self.last_angle_at is not None
        else:
            prefix = "SWEEP"
            available = (
                self.telemetry.state() == TelemetryStatus.RECEIVING
                and self.last_angle_at is not None
                and time.monotonic() - self.last_angle_at <= self.telemetry.stale_after
            )
        direction = self.radar.scan_direction if available else 0
        direction_label = "CW" if direction > 0 else "CCW" if direction < 0 else "?"
        label = f"{prefix}: {direction_label}"
        if label != self._radar_direction_text:
            self.radar_direction_label.configure(text=label)
            self._radar_direction_text = label

    def _refresh_fusion(self):
        if not hasattr(self, "fusion_label"):
            return
        if self.baseline_recording:
            baseline_text, baseline_color = "RECORDING", COLORS["amber"]
        elif self.baseline.values:
            baseline_text = f"SAVED · {len(self.baseline.values)} ANGLES"
            baseline_color = COLORS["green"]
        else:
            baseline_text, baseline_color = "NOT CREATED", COLORS["muted"]
        self.baseline_status_label.configure(text=baseline_text, text_color=baseline_color)
        if self.camera_change is True:
            visual_color = COLORS["amber"]
        elif self.camera_change is False:
            visual_color = COLORS["green"]
        else:
            visual_color = COLORS["muted"]
        self.visual_status_label.configure(
            text=self.camera_visual_status,
            text_color=visual_color,
        )

        now = time.monotonic()
        ultrasonic = self.ultrasonic_change
        camera = self.camera_change
        coincident = observations_within_window(
            self.ultrasonic_change_time, self.camera_change_time, FUSION_WINDOW_SECONDS
        )
        both_positive_out_of_window = ultrasonic is True and camera is True and not coincident
        if (self.ultrasonic_change_time is None or
                now - self.ultrasonic_change_time > FUSION_WINDOW_SECONDS):
            ultrasonic = None
        if self.camera_change_time is None or now - self.camera_change_time > FUSION_WINDOW_SECONDS:
            camera = None
        if both_positive_out_of_window:
            ultrasonic = camera = True
        outcome = classify_fusion(ultrasonic, camera, observations_coincident=coincident,
                                  association_verified=False)
        outcome_color = (
            COLORS["amber"] if outcome in ("TEMPORAL COINCIDENCE · UNVERIFIED", "SENSOR DISAGREEMENT") else
            COLORS["blue"] if outcome == "CORRELATED OBSERVATIONS" else
            COLORS["green"] if outcome == "NO CHANGE OBSERVED" else COLORS["muted"]
        )
        self.fusion_label.configure(text=outcome, text_color=outcome_color)
        ultra_detail = "no recent baseline comparison" if ultrasonic is None else (
            f"{'change' if ultrasonic else 'no change'} at {self.angle}°"
            + (f", {self.distance:.1f} cm" if self.distance is not None else "")
        )
        if self.camera_change_ratio is None:
            camera_detail = self.camera_visual_status.lower()
        else:
            camera_detail = f"{self.camera_visual_status.lower()} ({self.camera_change_ratio * 100:.1f}% changed pixels)"
        self.evidence_label.configure(
            text=f"Ultrasonic: {ultra_detail}. Camera: {camera_detail}.",
        )
        if outcome in ("NO CHANGE OBSERVED", "INSUFFICIENT EVIDENCE"):
            self.fusion_event_gate.should_emit(None, now)
            return
        if not self.fusion_event_gate.should_emit(outcome, now):
            return
        ultrasonic_age = (f"{max(0.0, now - self.ultrasonic_change_time):.3f}s"
                          if self.ultrasonic_change_time is not None else "unavailable")
        camera_age = (f"{max(0.0, now - self.camera_change_time):.3f}s"
                      if self.camera_change_time is not None else "unavailable")
        details = (f"relationship={outcome}; object_identity=not_established; "
                   f"ultrasonic_age={ultrasonic_age}; camera_age={camera_age}; "
                   f"coincident={coincident}; "
                   f"ultrasonic_change={ultrasonic}; camera_change={camera}; "
                   f"angle={self.angle}; distance_cm={self.distance}")
        self._log(outcome, details)

    def _close(self):
        if self.closing:
            return
        self.closing = True
        self.demo_active = False
        if self._expanded_camera_window is not None:
            try:
                self._expanded_camera_window.destroy()
            except tk.TclError:
                logging.exception("Could not close expanded camera window")
            self._expanded_camera_window = None
            self._expanded_camera_preview = None
        for window in tuple(self._view_windows):
            try:
                window.destroy()
            except tk.TclError:
                logging.exception("Could not close dashboard child window")
        self._view_windows.clear()
        for callback_id in (
            self.serial_after_id, self.camera_after_id, self.radar_after_id,
            self.clock_after_id, self.demo_after_id, self.layout_after_id,
            self._preview_resize_after_id, self._serial_reconnect_after_id,
        ):
            if callback_id is not None:
                try:
                    self.after_cancel(callback_id)
                except tk.TclError:
                    logging.exception("Could not cancel pending UI callback")
        # CustomTkinter and child windows register their own deferred DPI and
        # titlebar callbacks. Cancel interpreter-wide timers before destroying
        # the root so none can fire against a closed Tcl application.
        try:
            for callback_id in self.tk.call("after", "info"):
                self.tk.call("after", "cancel", callback_id)
        except tk.TclError:
            logging.debug("Tk timer queue was already shutting down")
        self.camera.stop(wait=True, timeout=2.0)
        self.vision.stop(timeout=2.0)
        if not self.sensor_event_vision.stop(timeout=2.0):
            logging.error("Sensor event vision worker did not stop before shutdown timeout.")
        if self.camera.state == self.camera.STOPPING:
            logging.error("Camera thread did not stop before the shutdown timeout.")
        self.serial.shutdown()
        self._reference_capture_executor.shutdown(wait=True, cancel_futures=True)
        self.destroy()


if __name__ == "__main__":
    _configure_logging()
    app = SentinelScanApp()
    app.mainloop()
