# SentinelScan AI

**An educational Arduino and computer vision monitoring prototype for supervised bench experiments.** SentinelScan reads ultrasonic distance and servo-angle telemetry into a Windows desktop dashboard, while a separate webcam pipeline can display image changes and generic ONNX object-detection predictions.

> **Status: educational prototype, under development.** SentinelScan does not identify people, confirm intrusions, or provide calibrated spatial mapping. It is not a production or certified security system.

The GitHub repository root contains this guide. Application code and its detailed setup notes remain in [`SentinelScan_Pro/`](SentinelScan_Pro/).

## Contents

- [Overview and objectives](#overview-and-objectives)
- [Implemented and experimental features](#implemented-and-experimental-features)
- [Hardware and software](#hardware-and-software)
- [Architecture and workflow](#architecture-and-workflow)
- [Repository structure](#repository-structure)
- [Windows setup](#windows-setup)
- [Arduino and serial setup](#arduino-and-serial-setup)
- [Camera and detection](#camera-and-detection)
- [Run the application](#run-the-application)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Limitations, privacy, and safety](#limitations-privacy-and-safety)
- [Models and third-party licenses](#models-and-third-party-licenses)
- [Contributing and roadmap](#contributing-and-roadmap)
- [Acknowledgements](#acknowledgements)

## Overview and objectives

### Problem statement

Small embedded projects often combine sensors, serial I/O, cameras, and desktop displays without making clear which component observed what. SentinelScan provides a learning platform for exploring those parts together while keeping their measurements and predictions distinct.

### Objectives

- Read and validate HC-SR04 distance and SG90 servo angle telemetry from an Arduino Uno.
- Present ultrasonic measurements in a radar-style dashboard and record application events locally.
- Capture webcam frames on a worker and show a raw preview or timestamped vision results.
- Exercise local NanoDet-Plus inference through ONNX Runtime without a cloud service.
- Demonstrate worker lifecycle, bounded queues, configuration validation, and hardware-independent tests.

The ultrasonic sensor measures range along the direction reported by the servo. The camera independently predicts classes and boxes in image coordinates. Neither stream calibrates the other, and the system does not claim that a camera detection caused a particular ultrasonic return.

## Implemented and experimental features

### Implemented in the repository

- CustomTkinter dashboard with overview, live vision, radar, sensor intelligence, diagnostics, history, analytics, and settings views.
- Arduino firmware that sweeps from 20 to 160 degrees, emits `ANGLE:` and valid `DISTANCE:` lines at 9600 baud, and signals detection/reset transitions.
- Background serial and camera workers with bounded queues, timestamped status, and lifecycle handling.
- Image-change analysis and a configured NanoDet-Plus 416 ONNX detector running locally on the CPU.
- Raw and annotated camera preview, confidence filtering, NMS, and short-lived same-class IoU tracking.
- Local CSV event history and JSONL metadata. An Arduino-confirmed event can request a short camera burst; any resulting image prediction remains unconfirmed as to the sensor target.
- A simulated ultrasonic demo, clearly distinct from physical sensor readings.

### Experimental or optional during use

Camera capture is user-controlled and can remain stopped while the serial, demo, and dashboard features are used. Object detection is an experimental camera feature: NanoDet-Plus is the configured detector and is loaded from the bundled model when the vision worker starts. ONNX Runtime is part of `requirements.txt`; it is not a separate optional install. If the model is missing or incompatible, diagnostics report detector unavailability.

YOLOX-S is bundled for regression tests and local comparison; it is not the model selected for the live dashboard. No project-specific accuracy claim is made because there is no representative labeled SentinelScan dataset.

## Hardware and software

### Hardware components

| Component | Role | Firmware connection |
| --- | --- | --- |
| Arduino Uno | Sensor controller and serial link | USB data cable to Windows PC |
| HC-SR04 | Ultrasonic range measurement | TRIG D9, ECHO D10, VCC 5V, GND GND |
| SG90 servo | Sweeps the sensor direction | Signal D6 |
| Red and green LEDs | Alert state indication | D3 and D4, each with a current-limiting resistor |
| Optional buzzer | Audible alert | D5 |
| Windows webcam | Local image capture | Camera index defaults to 0 |

Power the servo from a suitable regulated supply if needed and connect its ground to Arduino ground. Do not connect an external supply's positive output to the Uno 5V pin while the Uno is USB-powered. Check the specific servo's current needs, polarity, and wiring before powering the rig.

### Software stack

- Python 3.10 or newer, targeting Windows 10/11.
- CustomTkinter and Tkinter for the desktop UI.
- OpenCV and Pillow for camera frames and image handling.
- ONNX Runtime CPU for the bundled detector.
- pySerial for Arduino communication.
- Matplotlib for the radar-style plot and psutil for host diagnostics.
- Arduino IDE and the built-in Servo library for firmware upload.

## Architecture and workflow

### System architecture

```mermaid
flowchart LR
    subgraph Hardware
        UNO[Arduino Uno]
        US[HC-SR04 range sensor]
        SERVO[SG90 sweep servo]
        LEDS[LEDs and optional buzzer]
        US --- UNO
        SERVO --- UNO
        LEDS --- UNO
    end
    UNO -->|9600 baud: angle, distance, event lines| SERIAL[SerialManager reader]
    SERIAL --> APP[Python dashboard]
    APP --> RADAR[RadarDisplay<br/>ultrasonic angle and range]
    APP --> EVENTS[EventManager<br/>CSV and JSONL]
    CAM[Windows webcam] --> CAPTURE[CameraManager worker]
    CAPTURE -->|timestamped latest frames| VISION[VisionWorker]
    VISION --> CHANGE[Image-change analysis]
    VISION -. configured experimental detector .-> MODEL[NanoDet-Plus ONNX<br/>ONNX Runtime CPU]
    CHANGE --> APP
    MODEL --> VISION
    VISION --> APP
    APP -. Arduino event requests a short burst .-> CAPTURE
```

### Application workflow

```mermaid
flowchart TD
    INIT[Launch dashboard] --> LOAD[Load validated local settings and start workers]
    LOAD --> READY[Show independent hardware and camera states]
    READY -->|Connect Arduino| SERIAL[Read and validate serial telemetry]
    READY -->|Start camera| CAMERA[Capture timestamped webcam frames]
    READY -->|Start demo| DEMO[Generate labeled simulated sensor values]
    SERIAL --> RADAR[Update measured angle and range visualization]
    SERIAL -->|Arduino EVENT:DETECTED| BURST[Request bounded fresh-frame burst]
    CAMERA --> ANALYZE[Image-change analysis and preview]
    ANALYZE --> DETECT[Run configured ONNX detector when available]
    DETECT --> PREVIEW[Display timestamped predictions and diagnostics]
    BURST --> EVIDENCE[Analyze usable frames; save original and annotated pair when available]
    RADAR --> RECORD[Record application and sensor events locally]
    EVIDENCE --> RECORD
    PREVIEW --> RECORD
    DEMO --> RECORD
```

The event path stores ultrasonic values and camera predictions as separate observations. A time-window coincidence does not establish object identity, spatial alignment, or a confirmed intrusion.

### Repository structure

```mermaid
flowchart TD
    ROOT["SentinelScan-AI/"] --> IGN[".gitignore"]
    ROOT --> README["README.md - primary guide"]
    ROOT --> APP["SentinelScan_Pro/"]
    APP --> FW["Arduino/SentinelScan_Final/"]
    APP --> PY["Python/ dashboard and worker modules"]
    APP --> DATA["data/"]
    DATA --> MODELS["models/ weights and license notices"]
    DATA --> EVAL["evaluation/ manifest guidance"]
    APP --> TESTS["tests/ unittest suite"]
    APP --> TOOL["tools/evaluate_detector.py"]
    APP --> DOCS["CONTRIBUTING, ENGINEERING_AUDIT, IMPLEMENTATION_TRACEABILITY"]
    APP --> REQ["requirements.txt"]
```

## Windows setup

Open PowerShell at the cloned repository root and create the environment inside the application folder:

```powershell
Set-Location .\SentinelScan_Pro
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If activation is blocked by the current PowerShell policy, use the environment's interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The app creates local settings, logs, event history, baseline data, and image evidence under `SentinelScan_Pro/data/`. These files are ignored by Git; review your local data before sharing it.

## Arduino and serial setup

1. With power disconnected, wire the components using the table above.
2. Open [`SentinelScan_Final.ino`](SentinelScan_Pro/Arduino/SentinelScan_Final/SentinelScan_Final.ino) in Arduino IDE.
3. Select **Arduino Uno**, choose its serial port, and upload the sketch.
4. Close Arduino Serial Monitor so it releases the port.
5. Launch SentinelScan, open **Settings**, and select the port. `AUTO` selects a device only when exactly one serial device is detected.
6. Use **CONNECT ARDUINO**. The firmware and default application baud rate are 9600.

Firmware details: three distance samples are taken per reading batch and at least two must be valid; three close readings trigger the alert; the reset threshold is 35 cm. The firmware drives the servo, LEDs, and buzzer. These behaviors still require physical validation on the actual rig.

## Camera and detection

The default camera index is 0 and the default resolution is 640x480. The camera starts only after the user selects **START**. The initial preview mode is Raw; the UI can switch to Annotated. Camera index or resolution changes require an application restart.

The bundled NanoDet-Plus model is `SentinelScan_Pro/data/models/object_detection_nanodet_2022nov.onnx`. No manual download is required. ONNX Runtime uses its CPU provider. AI Diagnostics reports model loading or compatibility errors. A camera prediction is a generic COCO class estimate, not a confirmed identity or intrusion.

The model files, upstream sources, timing notes, and separate model license files are documented in [`data/models/README.md`](SentinelScan_Pro/data/models/README.md). The YOLOX-S model is retained for tests and comparison, not selected for continuous dashboard detection.

For a custom labeled-image evaluation, first prepare a complete JSON manifest as described in [`data/evaluation/README.md`](SentinelScan_Pro/data/evaluation/README.md), then run from `SentinelScan_Pro/`:

```powershell
python .\tools\evaluate_detector.py `
  --model nanodet `
  --model-path .\data\models\object_detection_nanodet_2022nov.onnx `
  --manifest .\data\evaluation\manifest.json `
  --confidence 0.40 --class-threshold person=0.55 --iou 0.50 --threads 1 `
  --output .\data\evaluation\nanodet-report.json
```

The evaluator reports one confidence/IoU operating point; it does not report COCO mAP or tracking metrics. There is currently no labeled project dataset, so no SentinelScan precision, recall, or accuracy is reported.

## Run the application

Run these commands from the application directory:

```powershell
python .\Python\dashboard.py
```

Or use the virtual environment interpreter directly:

```powershell
.\.venv\Scripts\python.exe .\Python\dashboard.py
```

The serial connection, camera, and demo are independent controls. You can run the dashboard without connecting hardware; demo values are simulated and marked separately from physical readings.

## Testing

From `SentinelScan_Pro/`, run:

```powershell
python -m unittest discover -s tests -v
python -m compileall -q Python tests tools
python -m pip check
```

The latest recorded run in this repository passed 145 tests with 2 skipped because optional local sample images were unavailable. Re-run the commands above to check your environment. Automated tests cover software behavior and model smoke paths, not physical wiring, servo motion, sensor accuracy, or webcam quality.

## Troubleshooting

| Symptom | Checks |
| --- | --- |
| No serial device appears | Reconnect using a data-capable USB cable, close Serial Monitor, refresh ports, and select the Arduino if more than one device exists. |
| Port opens but telemetry is stale | Confirm the sketch is uploaded, baud is 9600 at both ends, and sensor wiring and ground are correct. |
| Camera does not start | Check Windows camera privacy access, close other camera apps, and try a different camera index in Settings; restart after changing index/resolution. |
| Detector unavailable | Check AI Diagnostics and confirm the NanoDet file and ONNX Runtime installation are present. |
| Sensor event has no image | A fresh usable camera frame is needed. The event remains logged when the camera is stopped or frames are stale, dark, or blurred. |
| Visual-change status fluctuates | Lighting, shadows, camera movement, compression, and scene motion can affect image-difference results. |

## Limitations, privacy, and safety

- Ultrasonic distance plus servo angle is not calibrated spatial mapping. Readings vary with target material, shape, angle, and environment.
- Camera detections are independent image predictions. Their accuracy on SentinelScan use cases is not established.
- The system does not identify people, confirm intrusions, or reliably associate camera detections with ultrasonic returns.
- Temporal event correlation is not validated sensor fusion and does not imply that two observations refer to the same object.
- The prototype has not been validated as an unattended, safety-critical, or security-critical product.
- Physical Arduino and webcam checks were not part of the automated validation reported here.
- Webcam frames and event evidence are stored locally. Use the camera only when intended, obtain appropriate consent, and inspect images before sharing. Do not commit private camera captures, logs, or event history.

## Models and third-party licenses

The NanoDet-Plus and YOLOX-S ONNX files are from OpenCV Zoo. Their model-specific upstream license texts are included as `LICENSE-NANODET.txt` and `LICENSE-YOLOX.txt` in `SentinelScan_Pro/data/models/`; the notices must stay with the corresponding weights. See the [model documentation](SentinelScan_Pro/data/models/README.md), [NanoDet upstream directory](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet), and [YOLOX upstream directory](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox).

No project-level license is provided because ownership and authorization to license the project source have not been established. The model licenses do not license SentinelScan's source code. Other dependencies retain their own licenses and notices.

## Contributing and roadmap

See [`SentinelScan_Pro/CONTRIBUTING.md`](SentinelScan_Pro/CONTRIBUTING.md) for change and validation guidance. The [engineering audit](SentinelScan_Pro/ENGINEERING_AUDIT.md) and [implementation traceability map](SentinelScan_Pro/IMPLEMENTATION_TRACEABILITY.md) record findings and feature-to-source/test links.

Possible future work:

- Add supervised hardware checks and a repeatable camera quality checklist.
- Build a consented, labeled dataset before making detector-quality claims.
- Add explicit hardware-in-the-loop tests for Arduino telemetry and event transitions.
- Improve configuration and release packaging while keeping local evidence out of version control.
- Establish project ownership and licensing before selecting a source license.

## Acknowledgements

SentinelScan uses Arduino's Servo library, OpenCV, OpenCV Zoo model assets, ONNX Runtime, CustomTkinter, Matplotlib, Pillow, pySerial, and psutil. See `requirements.txt` and the model-specific notices for relevant third-party license information.
