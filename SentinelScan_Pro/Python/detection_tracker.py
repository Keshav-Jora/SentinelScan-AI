"""Small IoU tracker for detector persistence; no external tracking framework."""
import math


def box_iou(first, second):
    ax, ay, aw, ah = (float(value) for value in first)
    bx, by, bw, bh = (float(value) for value in second)
    if not all(math.isfinite(value) for value in (ax, ay, aw, ah, bx, by, bw, bh)):
        return 0.0
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    union = max(0.0, aw * ah) + max(0.0, bw * bh) - intersection
    return intersection / union if union > 0 else 0.0


class DetectionTracker:
    """Track same-class detections with a light constant-velocity IoU prediction."""

    def __init__(self, iou_threshold=0.3, max_age_seconds=2.0, min_hits=3,
                 max_missed_frames=2):
        self.iou_threshold = float(iou_threshold)
        self.max_age_seconds = float(max_age_seconds)
        self.min_hits = max(2, int(min_hits))
        self.max_missed_frames = max(0, int(max_missed_frames))
        self._tracks = {}
        self._next_id = 1

    def reset(self):
        self._tracks.clear()

    @staticmethod
    def _predicted_box(track, now):
        """Predict a short-horizon center for association and display overlays."""
        x, y, width, height = track["box"]
        elapsed = max(0.0, min(float(now) - track["last_seen"], track["max_prediction_age"]))
        velocity_x, velocity_y = track.get("velocity", (0.0, 0.0))
        center_x = x + width * 0.5 + velocity_x * elapsed
        center_y = y + height * 0.5 + velocity_y * elapsed
        return center_x - width * 0.5, center_y - height * 0.5, width, height

    def update(self, detections, timestamp, minimum_confidence=0.0,
               class_confidence_thresholds=None):
        now = float(timestamp)
        thresholds = class_confidence_thresholds or {}
        live = {
            track_id: track for track_id, track in self._tracks.items()
            if now - track["last_seen"] <= self.max_age_seconds
            and track["missed"] <= self.max_missed_frames
        }
        unmatched = set(live)
        candidates = [dict(detection) for detection in detections]

        # Resolve competing associations globally, strongest match first.
        # Per-detection greedy matching can consume a track that is the only
        # good match for a later detection, causing avoidable ID swaps.
        associations = []
        for detection_index, candidate in enumerate(candidates):
            for track_id, track in live.items():
                if track["class"] != candidate.get("class"):
                    continue
                predicted = self._predicted_box(track, now)
                candidate_box = candidate.get("box_xywh", ())
                overlap = box_iou(predicted, candidate_box)
                px, py, pw, ph = predicted
                cx, cy, cw, ch = candidate_box
                center_distance = math.hypot(
                    (px + pw * 0.5) - (cx + cw * 0.5),
                    (py + ph * 0.5) - (cy + ch * 0.5),
                )
                max_distance = max(1.0, 0.75 * math.hypot(pw, ph))
                if overlap >= self.iou_threshold:
                    association_score = 1.0 + overlap
                elif center_distance <= max_distance:
                    # A person can move farther than one box width between
                    # CPU inference updates. Center gating preserves identity
                    # without adding a separate tracking system.
                    association_score = 0.5 * (1.0 - center_distance / max_distance)
                else:
                    continue
                associations.append((association_score, -track_id, -detection_index,
                                     track_id, detection_index))
        associations.sort(reverse=True)
        matched_tracks = {}
        matched_detections = set()
        for _overlap, _track_order, _detection_order, track_id, detection_index in associations:
            if track_id in unmatched and detection_index not in matched_detections:
                unmatched.remove(track_id)
                matched_tracks[detection_index] = track_id
                matched_detections.add(detection_index)

        output = []
        for detection_index, candidate in enumerate(candidates):
            best_id = matched_tracks.get(detection_index)
            if best_id is None:
                # Lower-confidence hysteresis candidates may continue an
                # existing identity, but cannot create a new visible track.
                floor = float(thresholds.get(
                    candidate.get("class"), minimum_confidence
                ))
                if float(candidate.get("confidence", 0.0)) < floor:
                    continue
                best_id = self._next_id
                self._next_id += 1
                hits = 1
                newly_tracked = False
                velocity = (0.0, 0.0)
            else:
                # Keep the identity through a short detector miss, but a
                # missed inference breaks the consecutive-confirmation streak.
                previous = live[best_id]
                hits = 1 if previous["missed"] else previous["hits"] + 1
                newly_tracked = hits == self.min_hits
                previous_x, previous_y, previous_w, previous_h = previous["box"]
                candidate_x, candidate_y, candidate_w, candidate_h = candidate["box_xywh"]
                elapsed = now - previous["last_seen"]
                old_vx, old_vy = previous.get("velocity", (0.0, 0.0))
                old_center = (previous_x + previous_w * 0.5,
                              previous_y + previous_h * 0.5)
                new_center = (candidate_x + candidate_w * 0.5,
                              candidate_y + candidate_h * 0.5)
                diagonal = max(1.0, math.hypot(previous_w, previous_h))
                size_change_ratio = max(
                    abs(candidate_w - previous_w) / max(1.0, previous_w),
                    abs(candidate_h - previous_h) / max(1.0, previous_h),
                )
                motion_ratio = math.hypot(
                    new_center[0] - old_center[0],
                    new_center[1] - old_center[1],
                ) / diagonal
                # Suppress small detector jitter while increasing the update
                # weight for genuine movement to avoid a visibly lagging box.
                alpha = (1.0 if previous["missed"] else
                         0.55 + min(0.30, max(motion_ratio,
                                               size_change_ratio) * 0.5))
                smoothed_box = tuple(
                    old + alpha * (new - old)
                    for old, new in zip(
                        (previous_x, previous_y, previous_w, previous_h),
                        (candidate_x, candidate_y, candidate_w, candidate_h),
                    )
                )
                if elapsed > 1e-6:
                    observed_vx = ((candidate_x + candidate_w * 0.5)
                                   - (previous_x + previous_w * 0.5)) / elapsed
                    observed_vy = ((candidate_y + candidate_h * 0.5)
                                   - (previous_y + previous_h * 0.5)) / elapsed
                    velocity = (0.5 * old_vx + 0.5 * observed_vx,
                                0.5 * old_vy + 0.5 * observed_vy)
                else:
                    velocity = (old_vx, old_vy)
                candidate["box_xywh"] = smoothed_box
            self._tracks[best_id] = {
                "class": candidate.get("class"),
                "confidence": float(candidate.get("confidence", 0.0)),
                "box": tuple(candidate.get("box_xywh", ())),
                "hits": hits,
                "missed": 0,
                "last_seen": now,
                "velocity": velocity,
                "max_prediction_age": self.max_age_seconds,
            }
            candidate["track_id"] = best_id
            candidate["persistence"] = hits
            # Persistence confirms track continuity, not the model's semantic
            # class prediction. Keep that distinction visible in the UI.
            candidate["status"] = "tracked" if hits >= self.min_hits else "candidate"
            candidate["newly_tracked"] = newly_tracked
            output.append(candidate)
        for track_id in unmatched:
            track = self._tracks.get(track_id)
            if track is not None:
                track["missed"] += 1
        expired = [
            track_id for track_id, track in self._tracks.items()
            if (now - track["last_seen"] > self.max_age_seconds
                or track["missed"] > self.max_missed_frames)
        ]
        for track_id in expired:
            self._tracks.pop(track_id, None)
        return tuple(output)

    def overlay_predictions(self, timestamp, max_age_seconds=0.65,
                            candidate_max_age_seconds=0.15,
                            max_missed_frames=1):
        """Return short-lived, explicitly predicted boxes for display only.

        Predictions reuse a real detector observation and track velocity. They
        are never fed back into association, event counting, or confirmation.
        A confirmed track may bridge one detector miss; unconfirmed candidates
        expire sooner and missed tracks are never presented as observations.
        """
        now = float(timestamp)
        max_age = max(0.0, float(max_age_seconds))
        candidate_max_age = max(0.0, min(max_age, float(candidate_max_age_seconds)))
        overlays = []
        for track_id, track in self._tracks.items():
            age = now - track["last_seen"]
            track_max_age = max_age if track["hits"] >= self.min_hits else candidate_max_age
            if (age < 0.0 or age > track_max_age
                    or track["missed"] > max_missed_frames):
                continue
            item = {
                "class": track["class"],
                "confidence": track["confidence"],
                "box_xywh": self._predicted_box(track, now),
                "track_id": track_id,
                "persistence": track["hits"],
                "status": "tracked" if track["hits"] >= self.min_hits else "candidate",
                "predicted": age > 1e-6 or track["missed"] > 0,
                "observation_age_seconds": age,
                "missed_frames": track["missed"],
            }
            overlays.append(item)
        return tuple(overlays)
