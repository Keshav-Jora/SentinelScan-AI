# Object detection models

The dashboard currently selects **NanoDet-Plus 416** through `Python/config.py`.
Only the selected detector is loaded by the inference worker.

| Model | File | Size | Input | Role |
|---|---|---:|---:|---|
| NanoDet-Plus | `object_detection_nanodet_2022nov.onnx` | 3,800,954 bytes | 416x416 | Active CPU detector |
| YOLOX-S | `object_detection_yolox_2022nov.onnx` | 35,858,002 bytes | 640x640 | Retained benchmark/regression model |

Both files are from OpenCV Zoo and the model cards state that all files in
their respective model directories are under Apache License 2.0. NanoDet-Plus
is attributed to Google Summer of Code 2022 contributor Sri Siddarth
Chakaravarthy and OpenCV. The NanoDet decoder follows the model's documented
416-pixel input, BGR normalization, top-left padding, distribution-focal
regression decode, and class-wise NMS conventions.

The project uses the local ONNX files through ONNX Runtime's CPU execution
provider. No model service or cloud endpoint is used. Model licensing permits
the intended local use; include the upstream Apache license text and required
notices if redistributing a packaged bundle. This folder links to upstream
license sources but does not include a local copy of the full license text.

## Upstream sources

- [NanoDet model card and metrics](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet)
- [YOLOX-S model card and metrics](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox)
- [OpenCV Zoo Apache-2.0 license](https://github.com/opencv/opencv_zoo/blob/main/LICENSE)

## Local CPU comparison (2026-11-22)

Both bundled models were tested sequentially in separate ONNX Runtime CPU
sessions with one intra-op thread, using the same 1280x720
`data/images/visual_reference.jpg`. Each model had five warm-up inferences and
30 measured inferences. Inference latency excludes camera capture and dashboard
rendering.

| Model | Load time | Median / p95 | Throughput | Process RSS after run | Output on reference |
|---|---:|---:|---:|---:|---|
| NanoDet-Plus 416 | 603.5 ms | 56.7 / 67.3 ms | 17.32 measured inferences/s | 94.1 MB | `person` (stable across 30 runs) |
| YOLOX-S 640 | 214.3 ms | 449.9 / 479.0 ms | 2.19 measured inferences/s | 167.6 MB | `person` (stable across 30 runs) |

Measured process CPU during inference was 94.7% and 98.8% of one logical core,
respectively. These values describe a single local image and short run; they do
not measure accuracy, end-to-end dashboard latency, or sustained camera load.
There is no labeled representative project dataset, so no accuracy advantage is
claimed. Keep NanoDet-Plus as primary; YOLOX-S is the tested alternate, with a
substantially higher measured CPU latency on this input.

YOLO26n, YOLO11n, YOLOv8n, and YOLOX-Nano model assets were not present, and
this environment has neither Ultralytics/PyTorch nor OpenVINO installed. These
candidates and the OpenVINO execution provider were not benchmarked. The official Ultralytics ONNX
workflow exports `.onnx` from its model tooling; that toolchain was not added to
the project environment. Ultralytics models have AGPL-3.0 / Enterprise license
terms; resolve distribution and use rights before adopting them. The current
bundled model licenses remain the OpenCV Zoo Apache-2.0 terms described above.

The tracker keeps a matched ID through at most two missed inferences, but resets
the consecutive-confirmation count after any miss. After the missed-frame limit
or timeout, a returning detection receives a new track ID.

### Existing image corpus pass (2026-11-22)

The project contained 281 readable saved images (277 unique exact-file hashes)
at 640x480 or 1280x720. Both models ran over the same full corpus at confidence
0.40, NMS 0.50, and one intra-op thread. The corpus is historic evidence, has no
ground-truth labels, and includes repeated images. These results describe model
outputs only; class counts are not precision or false-positive counts.

| Model | Load | Median / p95 inference | Corpus loop throughput | CPU / one core | RSS after run (growth) | Images with no detections |
|---|---:|---:|---:|---:|---:|---:|
| NanoDet-Plus 416 | 164.7 ms | 49.0 / 54.4 ms | 18.16 images/s | 98.4% | 95.1 MB (+24.4 MB) | 11 / 281 |
| YOLOX-S 640 | 138.8 ms | 445.4 / 657.4 ms | 1.89 images/s | 87.8% | 170.9 MB (+59.5 MB) | 11 / 281 |

NanoDet emitted 326 `person` boxes and YOLOX-S emitted 285 across these files;
both also emitted other COCO classes. Because the corpus is unlabeled and
contains repeated snapshots, this difference does not identify which outputs
are false. Process RSS growth is measured from immediately before the loop to
after it; it is not a leak measurement. No live camera or dashboard rendering
was included.
