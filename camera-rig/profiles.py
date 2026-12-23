"""Persistent Pi calibration, separate from temporary recordings."""

import json
from pathlib import Path
import subprocess
import re
from camera_rig import check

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
