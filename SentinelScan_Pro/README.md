# SentinelScan AI

SentinelScan is an educational monitoring prototype that combines an Arduino Uno ultrasonic sweep with a Windows desktop dashboard and local webcam analysis. The project is intended for supervised experimentation with embedded telemetry, computer vision, event handling, and visualization.

It does **not** identify people, confirm intrusions, produce calibrated spatial maps, or qualify as a production or certified security system. Camera detections are generic COCO model predictions. They are not linked to a particular ultrasonic return.

## What it does

- Reads `ANGLE:` and valid `DISTANCE:` telemetry from Arduino over serial and displays recent measurements in a radar-style plot.
- Runs a CustomTkinter desktop dashboard with sensor status, camera preview, event history, analytics, settings, and diagnostics.
- Captures webcam frames on a worker thread and performs image-change checks and NanoDet-Plus ONNX inference on a separate worker.
- Labels detections with model class and confidence, with short-lived same-class IoU tracking. A track is a temporal association, not a verified identity.
- Can request a short camera burst after an Arduino-confirmed detection and store original and annotated evidence. Camera evidence stays explicitly unconfirmed as to the sensor target.
- Supports a simulated ultrasonic demo. Demo values are marked as simulated and do not represent hardware measurements.

Ultrasonic ranging provides a distance reading at the reported servo angle. The radar is a visualization of these readings, not a calibrated map. Camera inference independently predicts objects in an image; it neither measures their range nor establishes that an object caused an ultrasonic return.

## Architecture and workflow

```mermaid
flowchart LR
    UNO[Arduino Uno<br/>HC-SR04 and SG90] -->|9600 baud serial| SM[SerialManager reader]
    SM --> APP[SentinelScanApp<br/>CustomTkinter dashboard]
    APP --> RAD[RadarDisplay<br/>angle and range only]
    APP --> EV[EventManager<br/>CSV and JSONL metadata]
    APP -->|on confirmed sensor event| EW[Sensor event worker]
    CAM[Webcam] --> CM[CameraManager capture worker]
    CM -->|bounded latest frames| APP
    CM --> VW[VisionWorker]
    VW --> DET[NanoDet-Plus<br/>ONNX Runtime CPU]
    DET --> VW
    VW --> APP
    EW --> VW
    EW --> IMG[Local event evidence images]
```

```mermaid
sequenceDiagram
    participant U as Arduino
    participant S as SerialManager
    participant D as Dashboard
    participant C as CameraManager
    participant V as VisionWorker
    U->>S: ANGLE / DISTANCE and event lines
    S->>D: queued serial messages
    D->>D: validate telemetry, update status and radar
    D->>C: start/stop webcam on user action
    C->>V: latest timestamped frame
    V->>V: image-change analysis and ONNX inference
    V-->>D: timestamped detections and diagnostics
    U->>S: EVENT:DETECTED
    S->>D: Arduino-confirmed transition
    D->>C: request bounded fresh-frame burst
    C-->>V: candidate frames
    V-->>D: event analysis result
    D->>D: log sensor and vision values separately
```

The desktop entry point is `Python/dashboard.py`. `Python/config.py` defines the application data paths and defaults. `Python/serial_manager.py`, `camera_manager.py`, and `vision_worker.py` own background I/O and inference work; the dashboard coordinates their lifecycle and renders results.

## Requirements

- Windows 10 or 11 (the documented desktop workflow targets Windows).
- Python 3.10 or newer.
- Python packages from `requirements.txt`.
- A webcam for camera preview and image analysis.
- For hardware mode: Arduino Uno, HC-SR04, SG90 servo, LEDs with current-limiting resistors, optional buzzer, USB data cable, and Arduino IDE.
- The NanoDet-Plus ONNX file at `data/models/object_detection_nanodet_2022nov.onnx` for the configured detector. The repository also contains a larger YOLOX-S model used by tests and evaluation code; it is not the dashboard's selected model.

## Install on Windows

From the repository checkout, enter the project directory:

```powershell
Set-Location .\SentinelScan_Pro
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Launch the dashboard from `SentinelScan_Pro` so its project-relative paths resolve:

```powershell
python .\Python\dashboard.py
```

If PowerShell blocks virtual environment activation, run the interpreter directly:

```powershell
.\.venv\Scripts\python.exe .\Python\dashboard.py
```

The application uses local files under `data/`. It creates runtime settings, event history, logs, baseline data, and captured images as needed. These files may contain personal camera evidence and are excluded by the repository `.gitignore`.

## Arduino setup

With power disconnected, wire the components as follows:

| Component | Arduino connection |
| --- | --- |
| HC-SR04 VCC / GND | 5V / GND |
| HC-SR04 TRIG / ECHO | D9 / D10 |
| SG90 signal | D6 |
| Red LED (through resistor) | D3 / GND |
| Green LED (through resistor) | D4 / GND |
| Optional buzzer | D5 / GND |

The sketch is `Arduino/SentinelScan_Final/SentinelScan_Final.ino`. In Arduino IDE, select Arduino Uno and its port, then upload the sketch. The firmware uses 9600 baud and sends newline-terminated angle, distance, ready, detection, and reset messages. It requires at least two valid readings from each three-sample distance batch and activates detection after three close measurements; reset uses the 35 cm hysteresis threshold.

Power the SG90 from a suitable regulated 5V supply when needed, and connect the supply ground to Arduino ground. Do not connect the external supply positive to the Uno 5V pin while the Uno is powered over USB. Verify supply current, polarity, and wiring for the actual servo before use.

## Connect the hardware and camera

1. Start the app and open **Settings** to choose the serial port. `AUTO` connects only when one serial device is detected; if multiple devices are present, choose the Arduino explicitly.
2. The firmware and default application baud rate are 9600. Keep them matched.
3. Use **CONNECT ARDUINO** to start serial communication. A port being open is not proof that valid sensor telemetry is arriving; the app tracks telemetry freshness separately.
4. Use the camera **START** control to open the configured camera index. The default index is 0. Change index or resolution in Settings, then restart the app for those camera changes to take effect.
5. Annotated preview and raw preview are separate display modes. Detection boxes are time-stamped and may be labeled stale; the app does not continuously record video.

## Configuration and runtime data

Settings are validated and persisted to `data/settings.json`. The default serial port is `AUTO`, camera index is 0, resolution is 640x480, confidence threshold is 0.40, NMS threshold is 0.50, and the default person confidence floor is 0.55. Other settings include allowed classes, minimum box area, performance mode, radar range, and event-page size. The dashboard's Settings page is the supported way to change them.

The optional ultrasonic baseline is stored in `data/ultrasonic_baseline.json`. It is based on samples grouped by servo angle and needs at least three samples per angle to be saved. Baseline comparison is not spatial calibration.

Runtime output locations include:

- `data/events.csv`: event history with `timestamp,event,details` columns.
- `data/events_metadata.jsonl`: sidecar event IDs and source metadata.
- `data/images/`: manually captured reference images and sensor-event evidence.
- `data/logs/`: rotating application logs.
- `data/evaluation/`: local manifests and generated evaluation reports.

These are local runtime artifacts, not a shareable sample dataset. Do not commit webcam images, event history, or logs without reviewing consent and privacy implications.

## Object detection model

The dashboard is configured to load `data/models/object_detection_nanodet_2022nov.onnx`, an OpenCV Zoo NanoDet-Plus model, through ONNX Runtime's CPU provider. It uses 416x416 input. Model startup and compatibility are reported in AI Diagnostics. If the model is missing or invalid, detection is unavailable while other dashboard components may still be usable.

`data/models/object_detection_yolox_2022nov.onnx` is a retained, larger YOLOX-S model for tests and local comparison; it is not selected for continuous dashboard inference. Model provenance, upstream licensing notes, and previously recorded local timing context are in `data/models/README.md`. Review applicable upstream notices before redistributing model files.

No representative, manually labeled SentinelScan dataset is included. The generic detector can miss objects and produce false positives. Do not interpret model output as person identification, object-to-sensor association, or proof of an intrusion.

To run the labelled-image evaluator, prepare a complete manifest using the format in `data/evaluation/README.md`, with image paths relative to that manifest and honest annotations. From `SentinelScan_Pro`, run:

```powershell
python .\tools\evaluate_detector.py `
  --model nanodet `
  --model-path .\data\models\object_detection_nanodet_2022nov.onnx `
  --manifest .\data\evaluation\manifest.json `
  --confidence 0.40 --class-threshold person=0.55 --iou 0.50 --threads 1 `
  --output .\data\evaluation\nanodet-report.json
```

The evaluator reports one confidence/IoU operating point and does not compute COCO mAP or tracking metrics. No project-specific accuracy result is claimed.

## Tests

The automated tests use Python's built-in `unittest` runner and cover sensor parsing/rules, settings validation, serial and camera worker behavior, event handling, detection processing, and dashboard evidence helpers. Run them from `SentinelScan_Pro`:

```powershell
python -m unittest discover -s tests -v
python -m compileall -q Python tests tools
python -m pip check
```

Some tests use the bundled ONNX models and local sample images. Automated tests do not validate physical sensor readings, servo mechanics, camera image quality, lighting behavior, or camera-to-sensor alignment. Those require supervised checks on the intended hardware.

## Troubleshooting

- **No serial device:** reconnect the Arduino with a data-capable USB cable, close Arduino Serial Monitor, refresh ports in Settings, and select the correct port if more than one device is listed.
- **Connected but telemetry is stale:** confirm the sketch is uploaded, the baud rate is 9600 at both ends, and TRIG/ECHO and grounds are wired correctly.
- **Camera unavailable:** close other applications using the webcam, check Windows camera privacy permissions, and try another camera index in Settings followed by an app restart.
- **Model missing/incompatible:** verify the NanoDet file exists at the path above and inspect AI Diagnostics. Reinstall dependencies from `requirements.txt` if ONNX Runtime is unavailable.
- **No sensor-event image:** event evidence requires a recent usable camera frame. Dark, stale, blurred, or unavailable frames can leave a sensor event logged without an image or confirmed visual result.
- **Unexpected visual changes:** illumination changes, shadows, camera movement, compression, and scene changes affect frame-difference results.

## Privacy, safety, and limitations

Webcam frames and event evidence are stored locally. Start the camera only when intended, get appropriate consent before recording or sharing any image, and review local files before publishing. The `.gitignore` excludes runtime images, event logs, settings, and history, but it cannot remove files already tracked in Git or prevent an explicit force-add. Review the staged file list before publication.

Ultrasonic readings depend on target shape, angle, material, environment, and sensor limitations. A servo angle plus one range reading is not a calibrated location. Camera detections are independent predictions with no established project-specific precision or recall. The prototype is not suitable for unattended, safety-critical, or security-critical operation.

## Repository layout

```text
SentinelScan_Pro/
├── Arduino/SentinelScan_Final/     Arduino Uno firmware
├── Python/                         Dashboard, hardware, vision, event modules
├── data/
│   ├── evaluation/                 Evaluation instructions and local outputs
│   └── models/                     ONNX models and provenance notes
├── tests/                          unittest suite
├── tools/evaluate_detector.py      Labeled-image evaluation utility
├── ENGINEERING_AUDIT.md            Repository findings and validation notes
├── IMPLEMENTATION_TRACEABILITY.md  Feature-to-source/test map
└── requirements.txt                Runtime dependency ranges
```

The Git checkout currently has the project in this `SentinelScan_Pro` subdirectory; run application and test commands from there. No folder relocation is required for the documented workflows.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for change and review guidance. Keep runtime evidence out of commits, preserve the prototype's stated limitations, and update tests and traceability when behavior changes.

## License and acknowledgements

No project-level license is provided because repository ownership and licensing authorization have not been established. Without a project license, other people should not assume they have permission to copy, modify, or redistribute project code. The bundled model files have separate upstream terms described in `data/models/README.md` and should not be treated as licensed by this project.

The project uses Arduino's Servo library, OpenCV, ONNX Runtime, CustomTkinter, Matplotlib, Pillow, pySerial, and psutil. Their respective licenses and notices remain applicable.
