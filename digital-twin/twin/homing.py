"""Run the Pi homing algorithm against the twin's controller and mocap."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from types import SimpleNamespace

from homing import (
    BACKOFF_MARGIN_KGF, CAP, MAX_RUN_S, SOFT_LIMIT_KGF, TILT_TOL_DEG, XY_TOL_MM,
    home, relative_pose,
)


class HomingStopped(Exception):
    pass


class Controller:
    def __init__(self, actuator, cancel):
        self.actuator, self.cancel = actuator, cancel

    def check(self):
        if self.cancel.is_set():
            raise HomingStopped()

    def ready(self):
        self.check()
        return self.actuator.home_ready("debug-board")

    def pid_status(self):
        self.check()
        return self.actuator.home_pid_status("debug-board")

    def command(self, targets, *, command_timeout_s):
        self.check()
        self.actuator.command("debug-board", targets, timeout_s=command_timeout_s)


def pose_message(poses):
    bodies = []
    for name in ("arm_base", "arm_tip"):
        values = poses[name]
        position = SimpleNamespace(x=values[0], y=values[1], z=values[2])
        orientation = SimpleNamespace(x=values[3], y=values[4], z=values[5], w=values[6])
        bodies.append(SimpleNamespace(name=name, pose=SimpleNamespace(position=position, orientation=orientation)))
    return SimpleNamespace(poses=bodies)


def posture(mocap):
    received, poses = mocap.snapshot()
    if time.monotonic() - received > 2:
        poses = {}
    return {"unavailable": False, "poses": poses}


def run_homing(actuator, mocap, cancel, runs):
    folder = Path(runs) / "debug"
    folder.mkdir(parents=True, exist_ok=True)
    name = datetime.now(timezone.utc).strftime("homing_%Y%m%dT%H%M%S.%fZ")
    csv_path = folder / (name + ".csv")
    result = "failed"
    failure = None

    def poll_pose(timeout):
        if cancel.wait(timeout):
            raise HomingStopped()
        received, poses = mocap.snapshot()
        if not {"arm_base", "arm_tip"} <= poses.keys():
            return None
        xyz = relative_pose(pose_message(poses), "z")
        return (received, xyz) if xyz is not None else None

    try:
        with csv_path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("elapsed_s", "phase", "x_mm", "y_mm", "z_mm",
                             "lateral_mm", "tip_tilt_deg",
                             *(f"target_{i}_kgf" for i in range(1, 7)),
                             *(f"tendon_{i}_kgf" for i in range(1, 7))))
            soft_limit = min(SOFT_LIMIT_KGF, actuator.calibration.max_force_kgf)
            if soft_limit - BACKOFF_MARGIN_KGF <= CAP:
                raise RuntimeError("Configured force limit is too low for homing")
            result, _, _ = home(Controller(actuator, cancel), poll_pose, writer.writerow,
                                XY_TOL_MM, time.monotonic() + MAX_RUN_S,
                                TILT_TOL_DEG, soft_limit)
    except HomingStopped:
        result = "stopped"
    except Exception as error:
        failure = str(error)
    finally:
        actuator.release("debug-board")
        (folder / (name + ".json")).write_text(json.dumps(
            {"result": result, "error": failure, "simulated": True,
             "csv": csv_path.name}, allow_nan=False, indent=2) + "\n")
    return result, failure
