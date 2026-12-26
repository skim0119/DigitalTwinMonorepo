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
# Provisional R20 center distances. Tip tracking dropped near 28 mm in the
# first top sweep. Reserve extra space in the twin for path tracking error.
POINT_STOP_MM = 40.0
POINT_PLAN_MM = 55.0
TIP_EXTENSION_MM = 11.8
CLIP_TOLERANCE = 2.0  # degrees, also included in the clip clearance envelope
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
        goals=[[-1, 42, 72], [1, 28, 75]],
        rounds=2,
        speed=1.0,
    )


def radius(name):
    if name == "arm_cyl_r20":
        return 20.0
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


def point_spacing(tip_mm, cylinder_markers_mm):
    """Minimum center distance to any of the three measured R20 balls, in mm."""
    tip = np.asarray(tip_mm, dtype=float)
    balls = np.asarray(cylinder_markers_mm, dtype=float)
    if (
        balls.shape != (3, 3)
        or tip.ndim not in (1, 2)
        or tip.shape[-1] != 3
        or not np.isfinite(balls).all()
        or not np.isfinite(tip).all()
    ):
        raise ValueError("Invalid tip or cylinder marker coordinates.")
    return np.linalg.norm(tip[..., None, :] - balls, axis=-1).min(axis=-1)


def spacing_penalty(closest):
    """Smooth cost below the preferred spacing, zero above it."""
    return max(0.0, POINT_PLAN_MM - closest) ** 2 / (POINT_PLAN_MM - POINT_STOP_MM)


def check_point_path(tip_mm, geom):
    closest = float(np.min(point_spacing(tip_mm, geom["r20_balls_mm"])))
    if closest < POINT_STOP_MM:
        raise ValueError(
            f"Tip passes {closest:.1f} mm from a cylinder marker. "
            f"Tracking stops below {POINT_STOP_MM:g} mm spacing."
        )
    return closest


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
    if cfg["cylinder"] == "arm_cyl_r20" and direction[2] <= -math.cos(math.radians(10)):
        raise ValueError(
            "Vertical R20 has its single marker down. Check the setup and refresh."
        )
    markers = {}
    axes = {}
    for k in cfg["marker_links"]:
        if k == "arm_tip" and cfg.get("point_tip"):
            # A ball has no measured orientation. Keep the actual ball center
            # for registration, stationarity tests and offline comparisons.
            pos = inv @ (1000 * vector(bodies[k], 3) - origin)
            if not 5 <= np.linalg.norm(pos) <= 300:
                raise ValueError("Implausible point tip position")
            markers[k] = pos.tolist()
            continue
        point, mount = pose(bodies[k])
        if cfg.get("marker_clip") is not None:
            local = cfg.get("clip_axes_in_body")
            basis = np.asarray(local[k]) if local is not None else np.eye(3)[[0, 2]]
            axes[k] = (basis @ (inv @ mount).T).tolist()
        offset = vector(cfg["marker_offsets_mm"].get(k, [0, 0, 0]), 3)
        pos = inv @ (point + mount @ offset - origin)
        if np.linalg.norm(pos) > 300 or np.linalg.norm(pos) < 5:
            raise ValueError(f"Implausible base-relative position for {k}")
        markers[k] = pos.tolist()
    extra = {}
    if cfg.get("point_tip") and cfg["cylinder"] == "arm_cyl_r20":
        local = np.asarray(cfg["r20_markers_mm"]) - cfg["center_in_body_mm"]
        extra["r20_balls_mm"] = (center + local @ (inv @ obj).T).tolist()
    return dict(
        center_mm=center.tolist(),
        axis=(direction / np.linalg.norm(direction)).tolist(),
        markers_mm=markers,
        **extra,
        **({"clip_axes": axes} if axes else {}),
    )


def check_goal(cfg, goal):
    d, z, angle = vector(goal, 3)
    if d not in (-1, 1) or abs(z) >= cfg["length_mm"] / 2:
        raise ValueError("Invalid winding or position beyond cylinder ends.")
    if not 0 <= angle <= 180:
        raise ValueError("Choose a grab angle from 0° to 180°.")
    if cfg["cylinder"] == "arm_cyl_r20" or "r20_side_z_mm" in cfg:
        if not cfg["r20_side_z_mm"] + 20 < z < cfg["length_mm"] / 2 - 10:
            raise ValueError("Move the goal outside the marker exclusion zones.")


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
    if cfg["cylinder"] == "arm_cyl_r20":
        from cylinder_r20 import registration

        if "r20_markers_mm" not in cfg or "r20_tip_offset_mm" not in cfg:
            raise ValueError("Register arm_cyl_r20 with cylinder_r20.py first")
        expected = registration(cfg["r20_markers_mm"], cfg["r20_tip_offset_mm"])
        for key in ("axis_in_body", "center_in_body_mm", "length_mm", "r20_side_z_mm"):
            if key not in cfg or not np.allclose(cfg[key], expected[key]):
                raise ValueError(f"Inconsistent R20 registration: {key}")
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
        check_goal(cfg, goal)
    links = cfg["marker_links"]
    if cfg.get("point_tip") and (
        cfg["point_tip"] is not True
        or links != {"arm_tip": 19}
        or cfg.get("marker_clip")
        or cfg.get("marker_offsets_mm")
    ):
        raise ValueError(
            "Point mode requires one centered tip ball and no pose offsets"
        )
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
    if type(cfg.get("trim_preload", False)) is not bool:
        raise ValueError("trim_preload must be boolean")
    if cfg.get("marker_clip") is not None:
        from marker_mount import DESIGNS, tip_style

        if set(links.values()) != set(DESIGNS) or links["arm_tip"] != 18:
            raise ValueError("R2 clips require links 3, 7, 11 and 19 (arm_tip)")
        kit = cfg["marker_clip"]
        if not isinstance(kit, dict):
            raise ValueError("Expected marker_clip dimensions")
        tip_style(kit)
        diameter, offset, gap = vector(
            [
                kit.get(key)
                for key in ("ball_diameter_mm", "peg_offset_mm", "clearance_mm")
            ],
            3,
        )
        if not (2 <= diameter <= 3 and 0 <= offset <= 1.5 and gap >= 0.5):
            raise ValueError(
                "R2 clips expect 2–3 mm balls, 0–1.5 mm offset and ≥0.5 mm clearance"
            )
        if set(cfg["marker_offsets_mm"]) != set(links):
            raise ValueError("Supply a calibrated endpoint offset for each clip")
        if "clip_axes_in_body" in cfg:
            axes = cfg["clip_axes_in_body"]
            if not isinstance(axes, dict) or set(axes) != set(links):
                raise ValueError("Need calibrated axes for all four clips")
            for key, rows in axes.items():
                basis = np.asarray(rows, float)
                if basis.shape != (2, 3) or not np.allclose(
                    basis @ basis.T, np.eye(2), atol=1e-6
                ):
                    raise ValueError(f"Invalid clip registration for {key}")
    for cam in cfg["cameras"]:
        if not CAMERA.fullmatch(cam["name"]):
            raise ValueError("Use arm_webcam_* camera body names")


def clip_turn(axes, row):
    front, up = map(np.asarray, axes)
    goal, normal = vector(row["front"], 3), vector(row["up"], 3)
    if not np.allclose(
        [goal @ goal, normal @ normal, goal @ normal], [1, 1, 0], atol=1e-6
    ):
        raise ValueError("Invalid clip target frame")
    tilt = math.degrees(math.acos(np.clip(up @ normal, -1, 1)))
    rotation = math.degrees(math.atan2(normal @ np.cross(front, goal), front @ goal))
    return rotation, tilt


def consistent(actual, reference, *, opening=False):
    if math.dist(actual["center_mm"], reference["center_mm"]) > 3 or np.dot(
        actual["axis"], reference["axis"]
    ) < math.cos(math.radians(3)):
        raise ValueError("Mocap reports the cylinder moved. Check markers, refresh and replan.")
    if "r20_balls_mm" in actual:
        tip = actual["markers_mm"]["arm_tip"]
        spacing = point_spacing(tip, actual["r20_balls_mm"])
        if "r20_balls_mm" in reference:
            spacing = min(spacing, point_spacing(tip, reference["r20_balls_mm"]))
        if spacing < POINT_STOP_MM:
            raise ValueError(
                f"Tip too close to a cylinder marker ({spacing:.1f} mm). "
                f"Tracking stop below {POINT_STOP_MM:g} mm."
            )
    if opening:
        for name, row in reference.get("clip_targets", {}).items():
            turn, tilt = clip_turn(actual["clip_axes"][name], row)
            if max(abs(turn), tilt) > CLIP_TOLERANCE:
                raise ValueError(
                    f"{name} clip off target. Check marker angles before starting."
                )
        for k, pt in reference["markers_mm"].items():
            if math.dist(actual["markers_mm"][k], pt) > 6:
                raise ValueError(
                    f"{k} shifted from the planned rest. Refresh and replan."
                )


def identity(value):
    if str(UUID(value)) != value:
        raise ValueError("Invalid experiment UUID")
    return value


POINT_PID = "grab-cylinder/point-pid-1"


def validate(job):
    """Revalidate the complete transport payload on both sides before any motion."""
    if (
        job.get("schema") not in ("grab-cylinder/1", POINT_PID)
        or job.get("units") != "kgf_motor_order"
        or job.get("rate") != RATE
    ):
        raise ValueError("Expected versioned motor-order kgf table at 60 Hz")
    cfg = job["config"]
    check_config(cfg)
    if job["schema"] == POINT_PID and not cfg.get("point_tip"):
        raise ValueError("Point PID requires a single point trial")
    if job["mapping"] != motor_order() or job["mapping"] != [0, 2, 3, 5, 4, 1]:
        raise ValueError("Rig map differs from the VFP fit")
    identity(job["session"])
    identity(job["setup"])
    reference = geometry(job["snapshot"]["bodies"], cfg)
    geom = job["geometry"]
    if cfg.get("marker_clip") is not None:
        mounts = geom.get("clip_targets", {})
        if set(mounts) != set(cfg["marker_links"]):
            raise ValueError("Missing marker clearance plan")
        if not 15 <= float(job.get("min_ball_spacing_mm", 0)) < math.inf:
            raise ValueError("Expected at least 15 mm between markers")
        for name, row in mounts.items():
            if row["link"] != cfg["marker_links"][name] + 1:
                raise ValueError("Wrong marker station")
            clip_turn(reference["clip_axes"][name], row)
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
    if cfg.get("point_tip"):
        total = float(cfg.get("total_target_kgf", 0))
        if not 0 < total <= 3 or a.sum(axis=1).max() > total + 1e-8:
            raise ValueError("Point trial exceeds total tension limit")
        if (
            cfg["trip_kgf"] > 3
            or cfg["slew_kgf_s"] > 0.5
            or cfg["target_limit_kgf"] > 2.5
        ):
            raise ValueError("Outside point trial force or slew limits")
    if abs(np.diff(a, axis=0)).max() * RATE > cfg["slew_kgf_s"] + 1e-6:
        raise ValueError("Target exceeds verified slew")
    cursor = 0
    trials = job["trials"]
    if job["schema"] == POINT_PID:
        tip = np.asarray(job.get("tip_reference_mm"), dtype=float)
        if (len(trials) != 1 or tip.shape != (len(a), 3) or not np.isfinite(tip).all()
                or abs(np.diff(a, axis=0)).max() * RATE
                > cfg["slew_kgf_s"] * cfg["speed"] + 1e-6):
            raise ValueError("Invalid predicted tip path or feedforward slew")
        check_point_path(tip, reference)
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
