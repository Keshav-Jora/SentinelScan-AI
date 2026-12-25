# Local labelled image evaluation

`tools/evaluate_detector.py` runs an installed SentinelScan ONNX detector against every image in a hand-labelled JSON manifest. It reports model size, loading time, median/p95 inference latency, measured inference throughput, process CPU/RSS, per-class precision/recall/F1, TP/FP/FN counts, and the image paths and boxes responsible for false positives and false negatives.

The manifest is JSON with image paths relative to the manifest. Include every sample selected for the evaluation. An empty `annotations` list represents a deliberately labelled empty scene; it must not be used as a substitute for missing labels. Label difficult scenes before running comparisons, and use the same manifest, IoU threshold, NMS setting, confidence settings, and CPU thread count for every model. Do not remove difficult images after seeing predictions.

Example:

```json
{
  "images": [
    {
      "file": "people/room_001.jpg",
      "annotations": [
        {"class": "person", "box_xyxy": [108, 42, 276, 511]},
        {"class": "chair", "box_xyxy": [320, 280, 501, 530]}
      ]
    },
    {
      "file": "empty/room_002.jpg",
      "annotations": []
    }
  ]
}
```

Run from the project root:

```powershell
.\.venv\Scripts\python.exe .\tools\evaluate_detector.py `
  --model nanodet `
  --model-path .\data\models\object_detection_nanodet_2022nov.onnx `
  --manifest .\data\evaluation\manifest.json `
  --confidence 0.40 --class-threshold person=0.55 --iou 0.50 --threads 1 `
  --output .\data\evaluation\nanodet-report.json
```

Use `--model yolox` and the YOLOX-S file to compare the retained alternate. The evaluator reports a single operating point (not COCO mAP or a confidence sweep). Tracking metrics require labeled video sequences and are not inferred from image metrics. There is currently no labeled representative SentinelScan dataset, so no precision, recall, or accuracy result is claimed for the bundled models.
