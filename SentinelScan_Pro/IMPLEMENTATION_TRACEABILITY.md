# Implementation traceability

This map links the repository's major advertised behavior to its implementation and automated coverage. File names are relative to `SentinelScan_Pro/`.

| Feature or claim | Implementation | Tests / evidence | Boundary |
| --- | --- | --- | --- |
| Desktop application startup, settings, dashboard pages, lifecycle | `Python/dashboard.py` | `tests/test_dashboard_evidence.py`, runtime startup smoke (when run) | GUI behavior still depends on local Windows display and devices. |
| Validated local settings and defaults | `Python/settings_manager.py`, `Python/config.py` | `tests/test_runtime_configuration.py` | `data/settings.json` is runtime state and is ignored. |
| Serial port discovery, connection lifecycle, reader queue | `Python/serial_manager.py` | `tests/test_hardware_managers.py`, `tests/test_dashboard_evidence.py` | Physical Arduino and USB serial behavior require hardware. |
| Angle and distance parsing, close/reset rules, baseline, temporal fusion | `Python/sensor_logic.py`, `Python/telemetry_status.py` | `tests/test_sensor_logic.py`, `tests/test_dashboard_evidence.py` | Temporal coincidence is not spatial or object identity. |
| Arduino sweep, ultrasonic filtering, alert outputs, serial protocol | `Arduino/SentinelScan_Final/SentinelScan_Final.ino` | Source inspection; firmware is not exercised by Python unit tests | Verify wiring and mechanics on the actual board. |
| Webcam capture worker, latest-frame snapshots, lifecycle/recovery | `Python/camera_manager.py` | `tests/test_hardware_managers.py`, `tests/test_sensor_event_worker.py` | Unit tests use controlled/fake capture paths; camera quality needs a real device. |
| NanoDet-Plus and YOLOX-S ONNX adapters, decoding, class filtering, NMS | `Python/object_detector.py` | `tests/test_vision_worker.py` | Predictions use generic COCO classes; no project-specific accuracy result. |
| Background inference, cadence, source timestamps, tracking, preview annotation | `Python/vision_worker.py`, `Python/detection_tracker.py` | `tests/test_vision_worker.py` | CPU timings and stale-result behavior vary by host and camera. |
| Arduino-event camera burst and separate evidence analysis | `Python/sensor_event_worker.py`, `Python/dashboard.py` | `tests/test_sensor_event_worker.py`, `tests/test_dashboard_evidence.py` | A camera detection is not associated with the ultrasonic obstacle. |
| Radar-style angle/range visualization | `Python/radar.py`, `Python/dashboard.py` | `tests/test_sensor_logic.py`, `tests/test_dashboard_evidence.py` | The plot is not calibrated spatial mapping. |
| CSV event history and JSONL metadata | `Python/event_manager.py` | `tests/test_event_manager.py`, `tests/test_dashboard_evidence.py` | History and metadata may contain sensitive local activity. |
| Labelled image evaluation utility | `Python/vision_evaluation.py`, `tools/evaluate_detector.py` | `tests/test_vision_evaluation.py` | Requires an honest labeled manifest; no bundled labeled evaluation set. |
| Resource sampling and diagnostic display | `Python/resource_monitor.py`, `Python/dashboard.py` | `tests/test_resource_monitor.py`, `tests/test_dashboard_evidence.py` | Host metrics are not performance guarantees. |

## Validation commands

Run these commands from `SentinelScan_Pro/` after installing `requirements.txt`:

```powershell
python -m unittest discover -s tests -v
python -m compileall -q Python tests tools
python -m pip check
```

Some vision tests are conditional on model or sample-image availability. Passing tests verify software behavior covered by those tests; they do not replace hardware validation.
