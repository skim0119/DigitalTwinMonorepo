"""Persistent Pi calibration, separate from temporary recordings."""

import json
from pathlib import Path
import subprocess
import re
import numpy as np
from camera_rig import check, validate_roi

STORE = Path(__file__).resolve().parents[1] / "data/camera-rig/profiles"


def optics(device, lock=False):
    def ctl(*args):
        return subprocess.check_output(
            ["v4l2-ctl", "-d", device, *args],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        )

    try:
        names = re.findall(r"^\s*((?:focus|zoom)_\w+)\s+0x", ctl("--list-ctrls"), re.M)
        values = {}
        for name in names:
            try:
                values[name] = int(
                    ctl("--get-ctrl=" + name).split(":")[1].strip().split()[0]
                )
            except (ValueError, IndexError, subprocess.CalledProcessError):
                continue
        if lock:
            for key in ("focus_automatic_continuous", "focus_auto"):
                if values.get(key):
                    ctl("--set-ctrl=" + key + "=0")
                    return optics(device)
        return values
    except (OSError, subprocess.SubprocessError):
        return {}


def lens_path(cam):
    check([cam], calibrated=False)
    return STORE.parent / "intrinsics" / (cam["name"] + ".json")


def load_lens(cam, upload=None):
    """A checkerboard fit alone cannot authorize a tracked recording."""
    path = lens_path(cam)
    if upload is None and not path.exists():
        raise ValueError("Import a lens file first")
    data = upload if upload is not None else json.loads(path.read_text())
    if (
        data.get("kind") != "intrinsics"
        or data.get("name") != cam["name"]
        or data.get("image_size") != [1280, 720]
    ):
        raise ValueError("Choose a 1280 × 720 lens file for this tracked camera")
    K = np.asarray(data["camera_matrix"], float)
    dist = np.asarray(data["distortion"], float)
    if (
        K.shape != (3, 3)
        or not np.isfinite(K).all()
        or min(K[0, 0], K[1, 1]) <= 0
        or not np.allclose(K[2], [0, 0, 1])
        or dist.shape != (5,)
        or not np.isfinite(dist).all()
        or not 0 <= data["rms_px"] < 0.8
    ):
        raise ValueError("Invalid checkerboard calibration")
    lens = dict(
        camera_matrix=K.tolist(),
        distortion=dist.tolist(),
        image_size=[1280, 720],
        rms_px=data["rms_px"],
        imported_lens=data,
    )
    if upload is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
        tmp.replace(path)
    return lens


def publish(cam, cal):
    check([dict(cam, calibration=cal)])
    STORE.mkdir(parents=True, exist_ok=True)
    path = STORE / (cam["name"] + ".json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cal, indent=2, allow_nan=False))
    tmp.replace(path)


def resolve(cameras):
    check(cameras, False)
    for c in cameras:
        path = STORE / (c["name"] + ".json")
        if not path.is_file():
            raise ValueError(f"Calibrate {c['name']} on spirob first")
        c["calibration"] = json.loads(path.read_text())
        if c["calibration"].get("fps") != c["fps"]:
            raise ValueError(f"Use the calibrated frame rate for {c['name']}")
    check(cameras)
    for c in cameras:
        old = c["calibration"].get("optics", {})
        if old:
            new = optics(c["device"], lock=c["calibration"].get("lock_focus", False))
            c["observed_optics"] = new
            for k in (
                "zoom_absolute",
                "focus_auto",
                "focus_automatic_continuous",
                "focus_absolute",
            ):
                if k == "focus_absolute" and not any(
                    old.get(t) == 0
                    for t in ("focus_auto", "focus_automatic_continuous")
                ):
                    continue
                if k in old and k in new and old[k] != new[k]:
                    raise ValueError(f"{c['name']} {k} changed since calibration")


def region_path(cam):
    check([cam], False)
    return STORE.parent / "regions" / (cam["name"] + ".json")


def saved_region(cam):
    path = region_path(cam)
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    if data["device"] != cam["device"] or data["image_size"] != [1280, 720]:
        return None
    validate_roi(data["roi_px"])
    return data["roi_px"]


def save_region(cam, rect):
    validate_roi(rect)
    path = region_path(cam)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            dict(
                name=cam["name"],
                device=cam["device"],
                image_size=[1280, 720],
                roi_px=rect,
            ),
            indent=2,
        )
    )
    tmp.replace(path)


def recording_regions(cameras):
    for c in cameras:
        if "roi_px" not in c:
            c["roi_px"] = saved_region(c)
        validate_roi(c["roi_px"])
        c["image_size"] = [1280, 720]
