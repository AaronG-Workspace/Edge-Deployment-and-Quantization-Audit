import os
import sys

# Runs before any src module imports ultralytics or albumentations: no telemetry, DNS checks, update checks, or
# pip installs (no downloads allowed). Both read these once at import time, so an earlier import would ignore them.
for module in ("ultralytics", "albumentations"):
    assert module not in sys.modules, f"import src before {module} so the offline flags take effect"
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"  # albumentations 2.0.8 otherwise fetches pypi.org/pypi/albumentations/json on import
