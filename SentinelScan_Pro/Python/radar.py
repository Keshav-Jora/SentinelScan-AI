"""Persistent Matplotlib radar artists for a responsive Tk dashboard."""
import math
import time
from collections import deque

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from config import COLORS, DETECTION_DISTANCE_CM, MAX_VALID_DISTANCE_CM


class RadarDisplay:
    TRAIL_SECONDS = 5.0
    MAX_TRAIL_POINTS = 64
    SWEEP_SECONDS = 0.14
    DETECTION_PULSE_SECONDS = 1.25
    MEASUREMENT_STALE_SECONDS = 1.5

    def __init__(self, parent):
        self.figure = Figure(figsize=(7.0, 4.4), dpi=90, facecolor=COLORS["panel"])
        self.axes = self.figure.add_subplot(111, projection="polar")
        self.canvas = FigureCanvasTkAgg(self.figure, master=parent)
        self.widget = self.canvas.get_tk_widget()
        self.angle_deg = 90.0
        self.scan_direction = 0
        self._has_angle_observation = False
        self.max_range_cm = float(MAX_VALID_DISTANCE_CM)
        self.display_angle = 90.0
        self.distance_cm = None
        self.last_measurement_at = None
        self._history = deque(maxlen=self.MAX_TRAIL_POINTS)
        self._tween_start = 90.0
        self._tween_target = 90.0
        self._tween_started = 0.0
        self._detection_started = None
        self._detection_simulated = False
        self._last_drawn = 0.0
        self._dirty = True
        self._pulse_active = False
        self.display_paused = False
        self._configure_axes()
        self._create_artists()
        self.canvas.draw_idle()

    def _configure_axes(self):
        ax = self.axes
        ax.set_facecolor(COLORS["radar_bg"])
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_thetamin(0)
        ax.set_thetamax(180)
        ax.set_ylim(0, self.max_range_cm)
        ax.set_yticks(np.linspace(self.max_range_cm / 4, self.max_range_cm, 4))
        ax.set_yticklabels([f"{value:.0f}" for value in np.linspace(
            self.max_range_cm / 4, self.max_range_cm, 4
        )], color=COLORS["muted"], fontsize=8)
        angles = (0, 30, 60, 90, 120, 150, 180)
        ax.set_xticks([math.radians(value) for value in angles])
        ax.set_xticklabels([f"{value}\N{DEGREE SIGN}" for value in angles],
                           color=COLORS["muted"], fontsize=8)
        ax.grid(color=COLORS["radar_grid"], linewidth=0.8, alpha=0.9)
        ax.spines["polar"].set_color(COLORS["border"])
        ax.tick_params(axis="y", pad=1)
        self.figure.subplots_adjust(left=0.04, right=0.96, top=0.95, bottom=0.08)

    def _create_artists(self):
        self.sweep_line, = self.axes.plot(
            [math.radians(self.display_angle)] * 2,
            [0, self.max_range_cm], color=COLORS["cyan"], linewidth=1.8, alpha=0.92, zorder=2
        )
        self.history_artist = self.axes.scatter(
            [], [], s=28, c=[], edgecolors="none", zorder=3
        )
        self.current_artist = self.axes.scatter(
            [], [], s=[68], c=[COLORS["cyan"]], edgecolors=[COLORS["text"]],
            linewidths=0.75, zorder=5
        )
        self.no_data_label = self.axes.text(
            0.5, 0.07, "WAITING FOR VALID SENSOR DATA", transform=self.axes.transAxes,
            ha="center", va="center", color=COLORS["muted"], fontsize=8
        )

    def set_angle(self, angle: float, timestamp=None):
        if angle is None:
            return
        value = float(angle)
        if not math.isfinite(value) or not 0 <= value <= 180:
            return
        now = time.monotonic() if timestamp is None else float(timestamp)
        delta = value - self.angle_deg
        if self._has_angle_observation and abs(delta) >= 0.1:
            self.scan_direction = 1 if delta > 0 else -1
        self._has_angle_observation = True
        if abs(value - self._tween_target) < 0.1:
            self.angle_deg = value
            return
        self._tween_start = self._interpolated_angle(now)
        self._tween_target = value
        self._tween_started = now
        self.angle_deg = value
        self._dirty = True

    def set_display_paused(self, paused):
        """Freeze only the visualization; telemetry collection continues."""
        paused = bool(paused)
        if paused == self.display_paused:
            return False
        self.display_paused = paused
        if not paused:
            self._dirty = True
        return True

    def clear_history(self):
        """Clear plotted measurements without affecting sensor or event history."""
        self._history.clear()
        self.distance_cm = None
        self.last_measurement_at = None
        self.history_artist.set_offsets(np.empty((0, 2)))
        self.history_artist.set_facecolors([])
        self.current_artist.set_offsets(np.empty((0, 2)))
        self.no_data_label.set_text("WAITING FOR VALID SENSOR DATA")
        self.no_data_label.set_visible(True)
        self.canvas.draw_idle()
        self._dirty = True
        return True

    def add_measurement(self, angle, distance, simulated=False, timestamp=None):
        try:
            theta = float(angle)
            radius = float(distance)
        except (TypeError, ValueError):
            return False
        if (not math.isfinite(theta) or not math.isfinite(radius)
                or not 0 <= theta <= 180 or not 0 < radius <= self.max_range_cm):
            return False
        stamp = time.monotonic() if timestamp is None else float(timestamp)
        if not math.isfinite(stamp):
            return False
        # The Matplotlib axes are polar: angle is servo degrees clockwise from
        # north and radius is the measured centimetre distance. Keep that
        # measured pair intact instead of converting to x/y and back, which
        # introduced avoidable floating-point angle drift near 0/180 degrees.
        self.set_angle(theta, stamp)
        self.distance_cm = radius
        self.last_measurement_at = stamp
        self._history.append((theta, radius, stamp, bool(simulated)))
        self._dirty = True
        return True

    @staticmethod
    def measurement_to_xy(angle_deg, distance_cm, max_range_cm=MAX_VALID_DISTANCE_CM):
        """Map a valid servo reading to normalized clockwise-from-north coordinates."""
        angle = float(angle_deg)
        distance = float(distance_cm)
        maximum = float(max_range_cm)
        if (not all(math.isfinite(value) for value in (angle, distance, maximum))
                or not 0 <= angle <= 180 or not 0 <= distance <= maximum or maximum <= 0):
            raise ValueError("Radar measurement is outside the configured range")
        radians = math.radians(angle)
        return (distance * math.sin(radians) / maximum,
                distance * math.cos(radians) / maximum)

    def set_max_range(self, maximum):
        maximum = float(maximum)
        if not math.isfinite(maximum) or not 50 <= maximum <= MAX_VALID_DISTANCE_CM:
            raise ValueError(f"Radar maximum range must be 50–{MAX_VALID_DISTANCE_CM:.0f} cm")
        self.max_range_cm = maximum
        self.axes.set_ylim(0, maximum)
        ticks = np.linspace(maximum / 4, maximum, 4)
        self.axes.set_yticks(ticks)
        self.axes.set_yticklabels([f"{value:.0f}" for value in ticks],
                                  color=COLORS["muted"], fontsize=8)
        self.sweep_line.set_data([math.radians(self.display_angle)] * 2, [0, maximum])
        self._history = deque((point for point in self._history if point[1] <= maximum),
                              maxlen=self.MAX_TRAIL_POINTS)
        if self.distance_cm is not None and self.distance_cm > maximum:
            self.distance_cm = None
            self.last_measurement_at = None
        self._dirty = True

    def update(self, angle: float | None = None, distance: float | None = None):
        if angle is not None:
            self.set_angle(angle)
        if distance is not None:
            self.add_measurement(self.angle_deg, distance)

    def trigger_detection(self, timestamp=None, simulated=False):
        self._detection_started = time.monotonic() if timestamp is None else float(timestamp)
        self._detection_simulated = bool(simulated)
        self._dirty = True

    @staticmethod
    def marker_color(distance_cm, simulated=False, confirmed=False, stale=False):
        if simulated:
            return COLORS["amber"]
        if stale:
            return COLORS["muted"]
        if confirmed:
            return COLORS["red"]
        return COLORS["yellow"] if float(distance_cm) < DETECTION_DISTANCE_CM else COLORS["cyan"]

    @classmethod
    def measurement_is_stale(cls, measured_at, now, simulated=False):
        return not simulated and float(now) - float(measured_at) > cls.MEASUREMENT_STALE_SECONDS

    def _interpolated_angle(self, now):
        if self._tween_started <= 0:
            return self._tween_target
        fraction = min(1.0, max(0.0, (now - self._tween_started) / self.SWEEP_SECONDS))
        eased = fraction * fraction * (3.0 - 2.0 * fraction)
        return self._tween_start + (self._tween_target - self._tween_start) * eased

    def animate(self, timestamp=None):
        if self.display_paused:
            return False
        now = time.monotonic() if timestamp is None else float(timestamp)
        self.display_angle = self._interpolated_angle(now)
        fresh = [point for point in self._history if now - point[2] <= self.TRAIL_SECONDS]
        history_expired = len(fresh) != len(self._history)
        self._history = deque(fresh, maxlen=self.MAX_TRAIL_POINTS)
        transition_active = (
            now - self._tween_started < self.SWEEP_SECONDS
            and abs(self._tween_target - self._tween_start) >= 0.1
        )
        pulse_elapsed = None if self._detection_started is None else now - self._detection_started
        pulse_active = pulse_elapsed is not None and 0 <= pulse_elapsed < self.DETECTION_PULSE_SECONDS
        if pulse_active != self._pulse_active:
            self._dirty = True
        self._pulse_active = pulse_active
        fade_tick = bool(fresh) and now - self._last_drawn >= 0.1
        if not (self._dirty or transition_active or history_expired or pulse_active or fade_tick):
            return False

        theta = math.radians(self.display_angle)
        self.sweep_line.set_data([theta, theta], [0, self.max_range_cm])
        if fresh:
            offsets = np.array(
                [(math.radians(angle), distance) for angle, distance, _stamp, _demo in fresh],
                dtype=float,
            )
            colors = []
            for _angle, _distance, stamp, simulated in fresh:
                age_ratio = max(0.0, min(1.0, (now - stamp) / self.TRAIL_SECONDS))
                color = COLORS["amber"] if simulated else COLORS["cyan"]
                red, green, blue = self._rgb(color)
                colors.append((red, green, blue, max(0.08, 0.78 * (1.0 - age_ratio))))
            self.history_artist.set_offsets(offsets)
            self.history_artist.set_facecolors(colors)
            last_angle, last_distance, latest_stamp, simulated = fresh[-1]
            self.current_artist.set_offsets([[math.radians(last_angle), last_distance]])
            stale = self.measurement_is_stale(latest_stamp, now, simulated=simulated)
            confirmed = pulse_active and not self._detection_simulated
            self.current_artist.set_facecolors([
                self.marker_color(last_distance, simulated=simulated,
                                  confirmed=confirmed, stale=stale)
            ])
            if stale:
                self.no_data_label.set_text("LATEST READING STALE · SEE TIMESTAMP")
                self.no_data_label.set_visible(True)
            else:
                self.no_data_label.set_visible(False)
        else:
            self.history_artist.set_offsets(np.empty((0, 2)))
            self.history_artist.set_facecolors([])
            self.current_artist.set_offsets(np.empty((0, 2)))
            self.no_data_label.set_visible(True)

        if pulse_active:
            phase = pulse_elapsed / self.DETECTION_PULSE_SECONDS
            self.current_artist.set_sizes([68 + 28 * (0.5 + 0.5 * math.sin(phase * math.pi * 4))])
            self.current_artist.set_edgecolors([
                COLORS["amber"] if self._detection_simulated else COLORS["red"]
            ])
        else:
            self.current_artist.set_sizes([68])
            self.current_artist.set_edgecolors([COLORS["text"]])
        self.canvas.draw_idle()
        self._dirty = False
        self._last_drawn = now
        return transition_active or bool(fresh) or pulse_active

    @staticmethod
    def _rgb(hex_color):
        value = hex_color.lstrip("#")
        return tuple(int(value[index:index + 2], 16) / 255 for index in (0, 2, 4))
