"""Run a detector against a complete, manually labelled local image manifest."""
import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import cv2
import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "Python"))

from config import DETECTOR_CONFIDENCE, DETECTOR_NMS_THRESHOLD  # noqa: E402
from object_detector import NanoDetOnnxDetector, YoloXOnnxDetector  # noqa: E402
from settings_manager import default_settings  # noqa: E402
from vision_evaluation import evaluate_labeled_records  # noqa: E402


def _class_floors(entries):
    floors = dict(default_settings()["class_confidence_thresholds"])
    for entry in entries:
        name, separator, raw_value = entry.partition("=")
        if not separator or not name.strip():
            raise argparse.ArgumentTypeError("Use CLASS=CONFIDENCE, for example person=0.60")
        try:
            value = float(raw_value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Invalid confidence for {name}") from exc
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise argparse.ArgumentTypeError("Class confidence must be between 0 and 1")
        floors[name.strip()] = value
    return floors


def _read_manifest(path):
    manifest_path = Path(path).resolve()
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    images = document.get("images") if isinstance(document, dict) else None
    if not isinstance(images, list) or not images:
        raise ValueError("Manifest must contain a non-empty 'images' list")
    records = []
    for index, item in enumerate(images):
        if not isinstance(item, dict) or not isinstance(item.get("file"), str):
            raise ValueError(f"Image entry {index} must have a string 'file' path")
        annotations = item.get("annotations")
        if not isinstance(annotations, list):
            raise ValueError(f"Image entry {index} must have an 'annotations' list (use [] for empty scenes)")
        image_path = (manifest_path.parent / item["file"]).resolve()
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise ValueError(f"Could not read image {image_path}")
        ground_truth = []
        for annotation in annotations:
            if not isinstance(annotation, dict) or not str(annotation.get("class", "")).strip():
                raise ValueError(f"Invalid annotation in {image_path}")
            box = annotation.get("box_xyxy")
            if not isinstance(box, list) or len(box) != 4:
                raise ValueError(f"Annotation boxes must be [left, top, right, bottom] in {image_path}")
            try:
                x1, y1, x2, y2 = map(float, box)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Non-numeric box in {image_path}") from exc
            height, width = frame.shape[:2]
            if (not all(math.isfinite(value) for value in (x1, y1, x2, y2))
                    or x1 < 0 or y1 < 0 or x2 > width or y2 > height
                    or x2 <= x1 or y2 <= y1):
                raise ValueError(f"Out-of-frame or invalid box in {image_path}: {box}")
            ground_truth.append({"class": annotation["class"], "box_xyxy": [x1, y1, x2, y2]})
        records.append({"image": str(image_path), "frame": frame,
                        "ground_truth": ground_truth})
    return records


def run(args):
    model_path = Path(args.model_path).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    records = _read_manifest(args.manifest)
    floors = _class_floors(args.class_threshold)
    detector_type = NanoDetOnnxDetector if args.model == "nanodet" else YoloXOnnxDetector
    load_started = time.perf_counter()
    detector = detector_type(
        model_path, confidence=min(0.05, args.confidence),
        nms_threshold=args.nms, intra_op_threads=args.threads,
    )
    model_load_ms = (time.perf_counter() - load_started) * 1000.0

    for record in records[:min(args.warmup, len(records))]:
        detector.infer(record["frame"])

    process = psutil.Process()
    cpu_before = process.cpu_times()
    run_started = time.perf_counter()
    latencies = []
    evaluation_records = []
    for record in records:
        result = detector.infer(record["frame"])
        latencies.append(float(result["inference_ms"]))
        evaluation_records.append({
            "image": record["image"],
            "ground_truth": record["ground_truth"],
            "predictions": result["detections"],
        })
    elapsed = time.perf_counter() - run_started
    cpu_after = process.cpu_times()
    cpu_seconds = ((cpu_after.user + cpu_after.system)
                   - (cpu_before.user + cpu_before.system))
    ordered = sorted(latencies)
    p95 = ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]
    report = evaluate_labeled_records(
        evaluation_records, confidence_threshold=args.confidence,
        class_thresholds=floors, iou_threshold=args.iou,
    )
    report["benchmark"] = {
        "model": args.model,
        "model_path": str(model_path),
        "model_size_bytes": model_path.stat().st_size,
        "runtime": "ONNX Runtime CPUExecutionProvider",
        "threads": args.threads,
        "model_load_ms": model_load_ms,
        "warmup_images": min(args.warmup, len(records)),
        "latency_median_ms": statistics.median(latencies),
        "latency_p95_ms": p95,
        "measured_inference_fps": len(latencies) / elapsed if elapsed else 0.0,
        "process_cpu_percent_one_core": 100.0 * cpu_seconds / elapsed if elapsed else 0.0,
        "process_rss_mb_after_run": process.memory_info().rss / (1024 ** 2),
        "elapsed_seconds": elapsed,
        "quality_metrics_are_ground_truth_based": True,
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("nanodet", "yolox"), required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--manifest", required=True,
                        help="JSON containing every evaluation image and its boxes")
    parser.add_argument("--confidence", type=float, default=DETECTOR_CONFIDENCE)
    parser.add_argument("--class-threshold", action="append", default=[], metavar="CLASS=VALUE")
    parser.add_argument("--nms", type=float, default=DETECTOR_NMS_THRESHOLD)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--output", help="Optional JSON report destination")
    args = parser.parse_args()
    if not 0.0 <= args.confidence <= 1.0 or not 0.1 <= args.nms <= 0.9:
        parser.error("confidence must be 0..1 and NMS must be 0.1..0.9")
    if args.threads < 1 or args.warmup < 0:
        parser.error("threads must be positive and warmup cannot be negative")
    try:
        report = run(args)
        rendered = json.dumps(report, indent=2, ensure_ascii=False)
        if args.output:
            Path(args.output).write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
    except (OSError, ValueError, KeyError, TypeError, argparse.ArgumentTypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
