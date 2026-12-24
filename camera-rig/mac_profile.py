"""Shared calibration and region settings for the laptop camera tools."""

import json
import re
from camera_rig import validate_roi


def settings(root, name):
    if not re.fullmatch(r"arm_webcam_[a-zA-Z0-9_-]+", name):
        raise ValueError("Invalid camera name")
    roi = root / "regions" / (name + ".json")
    region = json.loads(roi.read_text()) if roi.exists() else None
    validate_roi(region)
    return region


def profile(root, name):
    region = settings(root, name)
    file = name + ".json"
    lens = json.loads((root / "intrinsics" / file).read_text())
    data = json.loads((root / "mac-profiles" / file).read_text())
    if (
        not data.get("serial")
        or data.get("name") != name
        or data.get("kind") != "registration"
        or not all(k in data for k in ("body_to_optical_mm", "arrival_lag_ms"))
        or not all(
            data.get(k) == lens.get(k)
            for k in ("serial", "camera_matrix", "distortion", "captured_ns")
        )
    ):
        raise ValueError(f"{name} needs CW500 registration for the current lens")
    return dict(data, roi=region)
