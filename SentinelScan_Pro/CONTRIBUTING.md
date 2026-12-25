# Contributing

Thanks for helping improve SentinelScan. Changes should preserve the project's educational scope and accurately describe what was exercised.

## Before opening a change

- Keep webcam captures, event CSV/JSONL files, local settings, logs, virtual environments, and generated evaluation output out of Git.
- Do not add credentials, personal camera imagery, or recordings without explicit review and permission from everyone represented.
- Keep ultrasonic measurements, camera predictions, and event correlation clearly distinguished. Do not describe the prototype as identifying people, confirming intrusions, or providing calibrated mapping.
- Avoid new runtime dependencies unless the change needs them and their purpose is documented.
- Update the README and `IMPLEMENTATION_TRACEABILITY.md` when an advertised behavior or source mapping changes.

## Validation

From `SentinelScan_Pro/`, install dependencies and run:

```powershell
python -m unittest discover -s tests -v
python -m compileall -q Python tests tools
python -m pip check
```

Describe any skipped or failed checks. If a change affects hardware behavior, list the Arduino, sensor, servo, camera, and wiring checks performed separately from automated tests.

## Pull requests

Use a focused change with a clear summary, implementation notes, and validation results. Inspect the staged file list and diff before committing, especially when working with `data/`. No project-level license has been established; contributors should not assume that this repository is licensed for redistribution.
