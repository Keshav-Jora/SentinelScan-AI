import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))

from vision_evaluation import box_iou_xyxy, evaluate_labeled_records


class VisionEvaluationTests(unittest.TestCase):
    def test_metrics_include_false_positives_empty_scenes_and_missed_labels(self):
        report = evaluate_labeled_records([
            {
                "image": "person.jpg",
                "ground_truth": [{"class": "person", "box_xyxy": [0, 0, 10, 10]}],
                "predictions": [
                    {"class": "person", "confidence": 0.9, "box_xywh": [0, 0, 10, 10]},
                    {"class": "chair", "confidence": 0.8, "box_xywh": [20, 20, 10, 10]},
                ],
            },
            {
                "image": "empty.jpg", "ground_truth": [],
                "predictions": [
                    {"class": "person", "confidence": 0.7, "box_xywh": [4, 4, 8, 8]},
                ],
            },
            {
                "image": "missed-chair.jpg",
                "ground_truth": [{"class": "chair", "box_xyxy": [1, 1, 9, 9]}],
                "predictions": [],
            },
        ])
        self.assertEqual(report["image_count"], 3)
        self.assertEqual(report["overall"], {
            "tp": 1, "fp": 2, "fn": 1,
            "precision": 1 / 3, "recall": 0.5, "f1": 0.4,
        })
        self.assertEqual([item["type"] for item in report["errors"]], [
            "false_positive", "false_positive", "false_negative",
        ])

    def test_confidence_floors_and_duplicate_predictions_are_counted(self):
        report = evaluate_labeled_records([{
            "image": "duplicates.jpg",
            "ground_truth": [{"class": "person", "box_xyxy": [0, 0, 10, 10]}],
            "predictions": [
                {"class": "person", "confidence": 0.9, "box_xywh": [0, 0, 10, 10]},
                {"class": "person", "confidence": 0.8, "box_xywh": [0, 0, 10, 10]},
                {"class": "chair", "confidence": 0.55, "box_xywh": [0, 0, 10, 10]},
            ],
        }], confidence_threshold=0.4, class_thresholds={"chair": 0.6})
        self.assertEqual(report["overall"]["tp"], 1)
        self.assertEqual(report["overall"]["fp"], 1)
        self.assertEqual(report["overall"]["fn"], 0)
        self.assertEqual(report["per_class"]["person"]["mean_tp_confidence"], 0.9)
        self.assertEqual(report["per_class"]["person"]["mean_fp_confidence"], 0.8)
        self.assertEqual(report["per_class"]["person"]["tp_confidence_histogram"]["0.8-1.0"], 1)
        self.assertEqual(report["per_class"]["person"]["fp_confidence_histogram"]["0.8-1.0"], 1)

    def test_iou_rejects_bad_boxes(self):
        self.assertEqual(box_iou_xyxy((0, 0, 0, 2), (0, 0, 2, 2)), 0.0)
        self.assertEqual(box_iou_xyxy((0, 0, float("nan"), 2), (0, 0, 2, 2)), 0.0)

    def test_rejects_invalid_evaluation_thresholds(self):
        with self.assertRaises(ValueError):
            evaluate_labeled_records([], confidence_threshold=1.1)
        with self.assertRaises(ValueError):
            evaluate_labeled_records([], class_thresholds={"person": -0.1})


if __name__ == "__main__":
    unittest.main()
