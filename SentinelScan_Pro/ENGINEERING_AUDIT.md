# SentinelScan engineering audit

## Scope and repository state

This review inspected the source, firmware, tests, configuration, supplied documentation, and local data in the workspace on 2026-12-25. At the start of the review, the outer Git worktree was rooted at `SentinelScan_Pro_v2`, on an unborn `main` branch with no commits or configured remote. The project was untracked, and no existing tracked project history or user-authored tracked diff was present to preserve.

The application source is already separated into dashboard, camera, vision, serial, sensor logic, radar, event storage, and runtime configuration modules. The executable entry point is `Python/dashboard.py`; the Arduino sketch is `Arduino/SentinelScan_Final/SentinelScan_Final.ino`. Paths in `Python/config.py` resolve relative to the project directory. Keeping the existing project subdirectory avoids a broad path-sensitive move.

## Implemented behavior found in source

- The Arduino sketch sweeps the servo from 20 to 160 degrees, samples HC-SR04 distances, sends angle and valid distance lines at 9600 baud, and emits detection/reset transitions after consecutive readings and hysteresis.
- `SerialManager` owns a connection-scoped reader thread and bounded message queue. The dashboard validates messages, distinguishes stale telemetry from an open port, and handles reconnect state.
- `CameraManager` captures webcam frames on a background worker and tracks lifecycle, timestamps, and recovery state. The dashboard can show raw or annotated frames.
- `VisionWorker` processes bounded latest-frame input, runs frame-change logic and ONNX detection, applies filtering/NMS/tracking, and returns timestamped results. The dashboard's configured model is NanoDet-Plus using ONNX Runtime CPU.
- `SensorEventVisionWorker` requests a bounded fresh-frame burst for Arduino-confirmed events and submits it to the vision worker. Stored camera predictions and ultrasonic angle/range remain separate; source code does not implement geometric calibration or object identity association.
- `RadarDisplay` renders measured angle and range history. It does not derive coordinates from the camera.
- `EventManager` appends a CSV record and a JSONL metadata sidecar. Event evidence is written asynchronously to files under `data/images/`.
- Settings are merged with defaults, validated, and atomically persisted by `SettingsStore`.

## Repository hygiene and privacy

The workspace contains root and project-local `.venv` directories, Python bytecode caches, a populated `data/images/` folder (including original and annotated sensor-event images), historical `data/events.csv` and `events_metadata.jsonl`, and rotated logs. These are local environment or runtime artifacts. They were not deleted. The root `.gitignore` now excludes environments, caches, runtime settings, event history, images, logs, and generated evaluation outputs.

Two ONNX files are present: NanoDet-Plus (about 3.8 MB) and YOLOX-S (about 35.9 MB). The existing model notes identify OpenCV Zoo provenance and Apache-2.0 upstream terms. Those files are model assets, not project-owned code. Review upstream license and notice requirements before redistribution.

No project-level `LICENSE` was present. A project license was not added because copyright ownership and authorization to license the source have not been established. No credentials were found in the inspected settings; current settings contain defaults such as `AUTO`, camera index 0, and numeric detector thresholds. This review did not perform a comprehensive historical secret scan of every binary or ignored environment file.

## Git publication follow-up

The empty nested `SentinelScan_Pro/.git` directory was verified to contain no commits, refs, tags, or remote configuration, then moved intact to an external local backup. The outer repository tracks the project files on `feature/sentinel-scan-initial-release`. Because GitHub had no `main` ref, a new `main` ref was created at the shared initial `.gitignore` commit; no feature changes were merged into it. Pull request [#1](https://github.com/Keshav-Jora/SentinelScan-AI/pull/1) is open from the feature branch to `main`.

Repository metadata review found that the description already matched the recommended project description. The suggested Python, Arduino, computer-vision, OpenCV, embedded-systems, ultrasonic-sensor, object-detection, and serial-communication topics were added. The default branch remains `feature/sentinel-scan-initial-release` until the owner decides how to handle the open pull request.

## README presentation audit follow-up

- The GitHub repository root had no `README.md`, while the full application guide was nested under `SentinelScan_Pro/`. The root therefore lacked a primary landing-page guide.
- The previous guide described setup from the application folder but did not explain the outer repository layout at the GitHub landing page.
- The prior guide did not include a repository-tree diagram, an explicit project status/roadmap, or a concise distinction between configured-by-default ONNX inference and user-controlled camera use.
- Existing event-evidence images are runtime camera captures, not suitable public product screenshots. No safe genuine screenshot was found for the landing page.
- The new root guide is the primary documentation. The application-folder README is reduced to a pointer to avoid maintaining two full copies.
- The root guide now has Mermaid system, workflow, and repository-structure diagrams, Windows commands from the actual checkout layout, a hardware boundary, model setup, test instructions, privacy notes, and a roadmap.
- Claims were checked against `Python/config.py`, `settings_manager.py`, the dashboard entry point, worker modules, firmware, tests, and model notices. In particular, the preview starts in Raw mode; NanoDet is configured in the application and loads from a bundled file; the camera can remain stopped; and the radar displays ultrasonic angle/range without camera-derived coordinates.

## Findings and limitations

| Area | Finding | Action / remaining limit |
| --- | --- | --- |
| Project layout | Code modules are separated by responsibility, but the project is nested under the Git root. | Documented the actual checkout path and commands. No source relocation was justified. |
| Runtime data | Local camera evidence, event history, and logs are present and should not be published by default. | Preserved files and added root-relative ignore rules. Review staged paths before any push. |
| Config | Defaults and validation exist; runtime settings are local JSON. | Ignore generated `settings.json` and baseline output. Dependency ranges remain ranges, not a lockfile. |
| Serial | Reader lifecycle, queue bounds, protocol parsing, and stale telemetry handling are implemented. | Automated coverage exists; no physical Arduino was connected during this review. |
| Camera | Capture lifecycle and worker separation are implemented. | Device initialization, image quality, and actual shutdown behavior require a webcam check. |
| Detection | NanoDet-Plus is configured for local CPU inference; YOLOX-S is retained for comparisons/tests. | No labeled representative dataset exists; no project-specific accuracy claim can be made. |
| Radar and fusion | Radar is driven by ultrasonic readings; temporal observations can be presented without claiming spatial association. | No camera-to-servo calibration exists. |
| Documentation | Prior README contained useful implementation detail, but the repo needed clear setup, architecture, privacy, structure, and contribution guidance in one entry point. | Reworked README and added contribution guidance; implementation map is in `IMPLEMENTATION_TRACEABILITY.md`. |
| Licensing | Model assets have separate upstream Apache-2.0 terms; project ownership is unknown. | Included each model-specific license text. No project license added without ownership authorization. |
| Git publishing | The initial workspace had no commits or remote. | User confirmed the destination; the feature branch was committed and pushed without force. |

## Validation

- `\.venv\Scripts\python.exe -m unittest discover -s tests -v`: passed, 145 tests; 2 tests skipped because an optional local sample image was unavailable. Model-backed NanoDet smoke coverage passed.
- `\.venv\Scripts\python.exe -m compileall -q Python tests tools`: passed.
- `\.venv\Scripts\python.exe -m pip check`: passed, no broken requirements.
- Ignore-rule checks confirmed that both project-local virtual environment and bytecode, settings, event history, logs, and images are ignored.
- A high-signal text credential-pattern scan reported no matches. This is not a comprehensive secret scan of binary files or ignored virtual environments.

No physical Arduino or webcam was available for validation. Automated software checks cannot verify wiring, sensor quality, servo motion, camera image quality, real-time behavior on the target machine, or calibrated spatial alignment.
