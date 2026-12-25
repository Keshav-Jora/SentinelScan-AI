"""Evaluation helpers for manually labelled SentinelScan image manifests."""
import math
from collections import defaultdict


def box_iou_xyxy(first, second):
    """Intersection over union for [left, top, right, bottom] boxes."""
    try:
        ax1, ay1, ax2, ay2 = map(float, first)
        bx1, by1, bx2, by2 = map(float, second)
    except (TypeError, ValueError):
        return 0.0
    if not all(math.isfinite(value) for value in (ax1, ay1, ax2, ay2, bx1, by1, bx2, by2)):
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def _confidence_histogram(values):
    bounds = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    histogram = {f"{left:.1f}-{right:.1f}": 0
                 for left, right in zip(bounds, bounds[1:])}
    for value in values:
        index = min(4, int(float(value) * 5))
        key = f"{bounds[index]:.1f}-{bounds[index + 1]:.1f}"
        histogram[key] += 1
    return histogram


def evaluate_labeled_records(records, confidence_threshold=0.4,
                             class_thresholds=None, iou_threshold=0.5):
    """Score detector outputs against every labeled image, including empty scenes.

    Each record contains ``image``, ``ground_truth`` entries with ``class`` and
    ``box_xyxy``, and ``predictions`` entries with ``class``, ``confidence``,
    and ``box_xywh``. Matching is class-aware, score-ordered, and one-to-one.
    """
    confidence_threshold = float(confidence_threshold)
    iou_threshold = float(iou_threshold)
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("Confidence threshold must be between 0 and 1")
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("IoU threshold must be between 0 and 1")
    floors = {str(name): float(value) for name, value in (class_thresholds or {}).items()}
    if any(not 0.0 <= value <= 1.0 for value in floors.values()):
        raise ValueError("Per-class confidence thresholds must be between 0 and 1")

    counts = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0,
                                  "tp_confidence": [], "fp_confidence": []})
    errors = []
    total_images = 0
    for record in records:
        total_images += 1
        image_name = str(record.get("image", f"image-{total_images}"))
        truth = list(record.get("ground_truth", ()))
        truth_by_class = defaultdict(list)
        for item in truth:
            truth_by_class[str(item["class"])].append(item["box_xyxy"])
        matched = {name: set() for name in truth_by_class}

        predictions = []
        for source in record.get("predictions", ()):
            name = str(source["class"])
            confidence = float(source["confidence"])
            floor = max(confidence_threshold, floors.get(name, confidence_threshold))
            if math.isfinite(confidence) and confidence >= floor:
                x, y, width, height = map(float, source["box_xywh"])
                predictions.append((name, confidence, [x, y, x + width, y + height]))
        predictions.sort(key=lambda item: item[1], reverse=True)

        for name, confidence, predicted_box in predictions:
            candidates = truth_by_class.get(name, ())
            best_index, best_iou = None, iou_threshold
            for index, truth_box in enumerate(candidates):
                if index in matched.setdefault(name, set()):
                    continue
                overlap = box_iou_xyxy(predicted_box, truth_box)
                if overlap >= best_iou:
                    best_index, best_iou = index, overlap
            if best_index is None:
                counts[name]["fp"] += 1
                counts[name]["fp_confidence"].append(confidence)
                errors.append({"image": image_name, "type": "false_positive",
                               "class": name, "confidence": confidence,
                               "box_xyxy": predicted_box})
            else:
                matched[name].add(best_index)
                counts[name]["tp"] += 1
                counts[name]["tp_confidence"].append(confidence)

        for name, boxes in truth_by_class.items():
            for index, box in enumerate(boxes):
                if index not in matched[name]:
                    counts[name]["fn"] += 1
                    errors.append({"image": image_name, "type": "false_negative",
                                   "class": name, "box_xyxy": list(box)})

    per_class = {}
    for name in sorted(counts):
        row = counts[name]
        tp, fp, fn = row["tp"], row["fp"], row["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1,
            "mean_tp_confidence": (sum(row["tp_confidence"]) / len(row["tp_confidence"])
                                   if row["tp_confidence"] else None),
            "mean_fp_confidence": (sum(row["fp_confidence"]) / len(row["fp_confidence"])
                                   if row["fp_confidence"] else None),
            "tp_confidence_histogram": _confidence_histogram(row["tp_confidence"]),
            "fp_confidence_histogram": _confidence_histogram(row["fp_confidence"]),
        }
    tp = sum(item["tp"] for item in per_class.values())
    fp = sum(item["fp"] for item in per_class.values())
    fn = sum(item["fn"] for item in per_class.values())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "image_count": total_images,
        "iou_threshold": iou_threshold,
        "confidence_threshold": confidence_threshold,
        "class_confidence_thresholds": floors,
        "overall": {"tp": tp, "fp": fp, "fn": fn,
                    "precision": precision, "recall": recall, "f1": f1},
        "per_class": per_class,
        "errors": errors,
    }
