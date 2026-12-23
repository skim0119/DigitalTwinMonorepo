"""Shared workstation / Pi experiment contract. No native hardware imports."""

import configparser
import json
import math
from pathlib import Path
import re
from uuid import UUID

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RATE = 60
PRELOAD = 0.1
CYLINDER = re.compile(r"arm_cyl_(\d+(?:\.\d+)?)mm$")
CAMERA = re.compile(r"arm_webcam_[A-Za-z0-9_-]+$")
# Model-to-marker registration from plasticity-estimation/experiment/pack_range.py
BASE_YAW = 99.1986309311401


def pins():
    return json.loads((ROOT / "pins.json").read_text())


def motor_order():
    cfg = configparser.ConfigParser()
    cfg.read(ROOT / "experiment-runner/experiment_runner/config.ini")
    order = [int(i) for i in cfg["actuation"]["motors"].split(",")]
    if sorted(order) != list(range(6)):
        raise ValueError("Invalid tendon to motor map")
    return order


def profile():
    return dict(
        cylinder=None,
        length_mm=None,
        center_in_body_mm=None,
        axis_in_body=None,
        model_to_base_yaw_deg=BASE_YAW,
        model_origin_in_base_mm=[0, 0, 0],
        marker_links={"arm_tip": 18},
        marker_offsets_mm={},
        target_limit_kgf=None,
        trip_kgf=None,
        slew_kgf_s=None,
        cameras=[],
        require_aux=True,
        goals=[[-1, 42, 51], [1, 28, 58]],
        rounds=2,
        speed=1.0,
    )


def radius(name):
    m = CYLINDER.fullmatch(name)
    if not m or not math.isfinite(float(m[1])) or float(m[1]) <= 0:
        raise ValueError("Cylinder must be named arm_cyl_<radius>mm")
    return float(m[1])


def vector(x, n):
    a = np.asarray(x, float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f"Expected {n} finite coordinates")
    return a


def pose(row):
    a = vector(row, 7)
    q = a[3:]
    if abs(np.linalg.norm(q) - 1) > 0.02:
        raise ValueError("Bad mocap quaternion")
    x, y, z, w = q / np.linalg.norm(q)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return 1000 * a[:3], np.eye(3) + 2 * w * skew + 2 * skew @ skew


def geometry(bodies, cfg):
    """All transforms use XYZW, positions in meters at the mocap boundary."""
    origin, base = pose(bodies["arm_base"])
    yaw = math.radians(cfg["model_to_base_yaw_deg"])
    c, s = math.cos(yaw), math.sin(yaw)
    inv = (base @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])).T
    origin += base @ vector(cfg["model_origin_in_base_mm"], 3)
    center, obj = pose(bodies[cfg["cylinder"]])
    center = inv @ (center + obj @ vector(cfg["center_in_body_mm"], 3) - origin)
    direction = inv @ obj @ vector(cfg["axis_in_body"], 3)
    if abs(np.linalg.norm(direction) - 1) > 1e-3:
        raise ValueError("Supply cylinder axis as a unit vector in its tracked frame")
    markers = {}
    for k in cfg["marker_links"]:
        point, mount = pose(bodies[k])
        offset = vector(cfg["marker_offsets_mm"].get(k, [0, 0, 0]), 3)
        pos = inv @ (point + mount @ offset - origin)
        if np.linalg.norm(pos) > 300 or np.linalg.norm(pos) < 5:
            raise ValueError(f"Implausible base-relative position for {k}")
        markers[k] = pos.tolist()
    return dict(
        center_mm=center.tolist(),
        axis=(direction / np.linalg.norm(direction)).tolist(),
        markers_mm=markers,
    )


def required(cfg):
    return {
        "arm_base",
        cfg["cylinder"],
        *cfg["marker_links"],
        *(c["name"] for c in cfg["cameras"]),
    }


def check_config(cfg):
    missing = [
        k
        for k in (
            "cylinder",
            "length_mm",
            "axis_in_body",
            "center_in_body_mm",
            "target_limit_kgf",
            "trip_kgf",
            "slew_kgf_s",
        )
        if cfg.get(k) is None
    ]
    if missing:
        raise ValueError("Complete the measured setup fields " + ", ".join(missing))
    radius(cfg["cylinder"])
    peak, trip, slew, length, speed, yaw = vector(
        [
            cfg[k]
            for k in (
                "target_limit_kgf",
                "trip_kgf",
                "slew_kgf_s",
                "length_mm",
                "speed",
                "model_to_base_yaw_deg",
            )
        ],
        6,
    )
    if not PRELOAD < peak < trip <= pins()["max_force_kgf"] or slew <= 0:
        raise ValueError(
            "Require preload < target limit < trip <= rig limit and positive slew"
        )
    if (
        not 0 < speed <= 1
        or length <= 0
        or type(cfg["rounds"]) is not int
        or cfg["rounds"] < 1
        or not cfg["goals"]
    ):
        raise ValueError("Specify positive length, rounds and goals, speed in (0,1]")
    if not isinstance(cfg["goals"], list):
        raise ValueError("Goals must be a list of [winding, axial mm, angle deg]")
    for goal in cfg["goals"]:
        d, z, angle = vector(goal, 3)
        if d not in (-1, 1) or abs(z) >= length / 2 or not 0 <= angle <= 90:
            raise ValueError("Invalid goal or position beyond cylinder ends")
    links = cfg["marker_links"]
    if "arm_tip" not in links or len(set(links.values())) != len(links):
        raise ValueError("Specify arm_tip and distinct tracked link indices")
    if any(
        not re.fullmatch("arm_(tip|L[0-9]+)", k)
        or type(i) is not int
        or not 1 <= i <= 19
        for k, i in links.items()
    ):
        raise ValueError("Use zero-based link indices for tracked arm markers")
    if type(cfg["require_aux"]) is not bool:
        raise ValueError("require_aux must be boolean")
    for cam in cfg["cameras"]:
        if not CAMERA.fullmatch(cam["name"]):
            raise ValueError("Use arm_webcam_* camera body names")


def consistent(actual, reference, *, opening=False):
    if math.dist(actual["center_mm"], reference["center_mm"]) > 3 or np.dot(
        actual["axis"], reference["axis"]
    ) < math.cos(math.radians(3)):
        raise ValueError("Cylinder moved relative to base. Refresh and replan.")
    if opening:
        for k, pt in reference["markers_mm"].items():
            if math.dist(actual["markers_mm"][k], pt) > 6:
                raise ValueError(
                    f"{k} shifted from the planned rest. Refresh and replan."
                )


def identity(value):
    if str(UUID(value)) != value:
        raise ValueError("Invalid experiment UUID")
    return value


def validate(job):
    """Revalidate the complete transport payload on both sides before any motion."""
    if (
        job.get("schema") != "grab-cylinder/1"
        or job.get("units") != "kgf_motor_order"
        or job.get("rate") != RATE
    ):
        raise ValueError("Expected versioned motor-order kgf table at 60 Hz")
    cfg = job["config"]
    check_config(cfg)
    if job["mapping"] != motor_order() or job["mapping"] != [0, 2, 3, 5, 4, 1]:
        raise ValueError("Rig map differs from the VFP fit")
    identity(job["session"])
    identity(job["setup"])
    reference = geometry(job["snapshot"]["bodies"], cfg)
    geom = job["geometry"]
    for key in ("center_mm", "axis"):
        if not np.allclose(vector(geom[key], 3), reference[key], rtol=0, atol=1e-6):
            raise ValueError("Target differs from the registered snapshot")
    if set(reference["markers_mm"]) != set(geom["markers_mm"]) or any(
        not np.allclose(vector(geom["markers_mm"][k], 3), p, rtol=0, atol=1e-6)
        for k, p in reference["markers_mm"].items()
    ):
        raise ValueError("Initial pose differs from the registered snapshot")
    a = np.asarray(job["targets"], float)
    if a.ndim != 2 or a.shape[1] != 6 or len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("Expected finite N by 6 kgf targets")
    if a.min() < PRELOAD - 1e-8 or a.max() > cfg["target_limit_kgf"] + 1e-8:
        raise ValueError("Target outside verified tension range")
    if abs(np.diff(a, axis=0)).max() * RATE > cfg["slew_kgf_s"] + 1e-6:
        raise ValueError("Target exceeds verified slew")
    cursor = 0
    trials = job["trials"]
    if [r["goal"] for r in trials] != cfg["goals"] * cfg["rounds"] or len(
        set(identity(t["uuid"]) for t in trials)
    ) != len(trials):
        raise ValueError("Goal schedule or UUID mismatch")
    for t in trials:
        identity(t["goal_id"])
        if type(t["repetition"]) is not int or t["repetition"] < 1:
            raise ValueError("Invalid repetition number")
        if not t["prediction"]["admissible"] or not t["prediction"]["rest"]["ready"]:
            raise ValueError("Predicted clearance or return failed")
        start, hold, release, stop = (
            t[k] for k in ("start", "hold", "release", "stop")
        )
        if (
            not all(type(k) is int for k in (start, hold, release, stop))
            or not cursor == start < hold < release < stop <= len(a)
            or stop - release < RATE
        ):
            raise ValueError("Invalid trial boundaries")
        if not np.allclose(a[start], PRELOAD) or not np.allclose(
            a[stop - RATE : stop], PRELOAD
        ):
            raise ValueError("Each trial must start and finish at preload")
        cursor = stop
    if cursor != len(a):
        raise ValueError("Unscheduled tail")
    return a
