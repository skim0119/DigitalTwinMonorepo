"""Center the hanging tip with mocap feedback, then verify at relaxed preload."""

import argparse
import csv
import fcntl
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACKING = ROOT / "research" / "circle-control"
sys.path.insert(0, str(TRACKING))
import numpy as np
from mpc_path import CAP, PRELOAD, RATE

MAX_RUN_S = 100.0
POSE_MAX_AGE_S = 0.25
FORCE_TOL_KGF = 0.02
SETTLE_S = 1.5
XY_TOL_MM = 20.0
TILT_TOL_DEG = 15.0
# Median peak-minus-baseline response per measured kgf, from six cycles at
# each of 0.75 and 1.5 kgf (motor-scale-cycles-20261206T040328Z).
# Native motor order; world XY in mm and upward-facing tip tilt XY in degrees.
POSTURE_GAIN = np.array([
    [1.58, 7.71, -10.76, -17.92, 12.61, -0.54],
    [11.78, 5.54, 7.56, -9.99, -6.82, -20.55],
    [-2.88, -2.19, 3.54, 4.31, -4.75, -0.34],
    [-5.42, -3.53, -4.01, 5.77, 1.72, 8.90],
])
SOFT_LIMIT_KGF = 2.5
BACKOFF_MARGIN_KGF = 0.25


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return number


def relative_pose(msg, tip_axis=None):
    poses = {body.name: body.pose for body in msg.poses}
    if not {"arm_base", "arm_tip"} <= poses.keys():
        return None
    base, tip = poses["arm_base"].position, poses["arm_tip"].position
    xyz = tuple(1000 * (getattr(tip, axis) - getattr(base, axis)) for axis in "xyz")
    if not all(math.isfinite(value) for value in xyz):
        return None
    if tip_axis is None:
        return xyz
    q = poses["arm_tip"].orientation
    norm = math.hypot(q.x, q.y, q.z, q.w)
    if not math.isfinite(norm) or norm < 1e-6:
        return None
    x, y, z, w = (component / norm for component in (q.x, q.y, q.z, q.w))
    # Each column is one local tip axis expressed in the mocap frame.
    dx, dy, dz = {
        "x": (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)),
        "y": (2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)),
        "z": (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)),
    }[tip_axis]
    lateral = math.hypot(dx, dy)
    tilt = math.degrees(math.atan2(lateral, abs(dz)))
    # Project onto the +Z hemisphere so either vertical axis gives zero tilt.
    scale = math.copysign(tilt / lateral, dz) if lateral else 0.0
    return (*xyz, dx * scale, dy * scale)


def home(controller, poll_pose, write_row, xy_tol_mm, deadline, tilt_tol_deg, soft_limit=SOFT_LIMIT_KGF):
    weights = np.array([1., 1., XY_TOL_MM / TILT_TOL_DEG, XY_TOL_MM / TILT_TOL_DEG])
    if tilt_tol_deg is None:
        weights = weights[:2]
    gain = weights[:, None] * POSTURE_GAIN[:len(weights)]
    # Damping limits force demand for weakly controllable combinations of bend and tilt.
    allocation = np.linalg.solve(gain.T @ gain + 8**2 * np.eye(6), gain.T)
    cmd = np.full(6, PRELOAD)
    integral = np.zeros(len(weights))
    velocity = np.zeros(len(weights))
    previous = previous_stamp = settled = first = last = None
    release_until = 0.0
    correction_started = None
    start = deadline - MAX_RUN_S
    while time.monotonic() < deadline:
        pose = poll_pose(0.05)
        now = time.monotonic()
        if now >= deadline:
            break
        if pose is None or now - pose[0] > 1.0:
            if last is not None:
                return "lost mocap feedback", first, last
            continue
        if not controller.ready():
            if last is not None:
                if now - last[0] > 0.35:
                    return "lost force feedback", first, last
                controller.command([None] * 6, True, min(0.15, deadline - now))
                previous = previous_stamp = settled = None
                velocity.fill(0)
            continue
        stamp, xyz = pose
        if stamp == previous_stamp or now - stamp > POSE_MAX_AGE_S:
            controller.command([None] * 6, True, min(0.15, deadline - now))
            previous = settled = None
            velocity.fill(0)
            continue
        dt = 0.02 if previous_stamp is None else stamp - previous_stamp
        if not 0 < dt <= 1.0:
            return "feedback gap", first, last
        if dt >= 0.10:
            previous = settled = None
            velocity.fill(0)
            dt = 0.02
        loads = np.asarray([channel[0] for channel in controller.pid_status()])
        if loads.shape != (6,) or not np.isfinite(loads).all():
            return "invalid tendon load", first, last

        x, y, z = xyz[:3]
        lateral = math.hypot(x, y)
        tilt = math.hypot(*xyz[3:]) if tilt_tol_deg is not None else None
        if z >= 0:
            return "tip is above the base", first, last
        if first is None:
            first = xyz
        last = (now, lateral, z, loads, tilt)
        error = -weights * np.array([x, y, *xyz[3:]][:len(weights)])
        # Spend control authority on whichever constraint is furthest from
        # acceptance. Keep a margin inside the target during release.
        error[:2] *= max(0., 1 - 0.6 * xy_tol_mm / max(lateral, 1e-9))
        if tilt is not None:
            error[2:] *= max(0., 1 - 0.6 * tilt_tol_deg / max(tilt, 1e-9))
        centered = lateral <= xy_tol_mm and (tilt is None or tilt <= tilt_tol_deg)
        if previous is not None:
            velocity += (1 - math.exp(-dt / 0.20)) * ((error - previous) / dt - velocity)
        previous, previous_stamp = error, stamp
        # Judge retained bend after unloading, even if the loaded tip never
        # reaches the target. Continuous pulling masks viscoelastic recovery.
        if correction_started is not None and (centered or stamp - correction_started >= 4):
            release_until = stamp + 6
            correction_started = None
        if np.max(np.abs(loads)) >= soft_limit - BACKOFF_MARGIN_KGF:
            phase = "tension_backoff"
            integral.fill(0)
            desired = np.full(6, PRELOAD)
        elif centered or stamp < release_until:
            phase = "relax"
            integral.fill(0)
            desired = np.full(6, PRELOAD)
        else:
            phase = "center"
            if correction_started is None:
                correction_started = stamp
            integral = np.clip(integral + dt * error, -20, 20)
            correction = allocation @ (0.9 * error + 0.15 * integral + 0.12 * velocity)
            desired = np.clip(cmd + dt * correction, PRELOAD, CAP)
        cmd += np.clip(desired - cmd, -RATE * dt, RATE * dt)
        controller.command(cmd.tolist(), True, min(0.15, deadline - now))
        write_row((now - start, phase, x, y, z, lateral, tilt, *cmd, *loads))
        if centered and np.all(cmd == PRELOAD) and max(abs(loads - PRELOAD)) <= FORCE_TOL_KGF:
            if settled is None:
                settled = stamp
            if stamp - settled >= SETTLE_S:
                return "homed", first, last
        else:
            settled = None
    return "timeout", first, last


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "pins.json")
    parser.add_argument("--xy-tol-mm", type=positive_float, default=XY_TOL_MM)
    parser.add_argument("--max-tension-kg", type=positive_float, default=SOFT_LIMIT_KGF,
                        help="Soft measured-load ceiling in kgf (default 2.5).")
    orientation = parser.add_mutually_exclusive_group()
    orientation.add_argument("--tip-axis", choices=("x", "y", "z"),
                             help="Calibrated local arm_tip axis for tilt correction (default: z).")
    orientation.add_argument("--position-only", dest="tip_axis", action="store_const", const=None,
                             help="Home tip position only.")
    parser.set_defaults(tip_axis="z")
    parser.add_argument("--tilt-tol-deg", type=positive_float, default=TILT_TOL_DEG)
    args = parser.parse_args()
    tilt_tol_deg = args.tilt_tol_deg if args.tip_axis else None

    import rclpy
    from control_core import open_controller, safety_limits
    from motion_capture_tracking_interfaces.msg import NamedPoseArray
    from rclpy.qos import qos_profile_sensor_data

    settings = json.loads(args.config.read_text())
    force_limit, rate_limit = safety_limits(settings)
    soft_limit = min(args.max_tension_kg, SOFT_LIMIT_KGF, force_limit)
    # Keep a separate native fault limit for excursions beyond software backoff.
    force_limit = min(force_limit, soft_limit + BACKOFF_MARGIN_KGF)
    step_limit = settings.get("max_tightening_steps", 3000)
    required_force = CAP
    if soft_limit - BACKOFF_MARGIN_KGF <= required_force or type(step_limit) is not int or step_limit <= 0:
        parser.error(f"Force limit must exceed {required_force:g} kgf and tightening limit must be positive.")

    pose = None
    source_stamp = None

    def receive(msg):
        nonlocal pose, source_stamp
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        xyz = relative_pose(msg, args.tip_axis)
        if xyz is not None and (source_stamp is None or stamp > source_stamp):
            source_stamp = stamp
            pose = (time.monotonic(), xyz)

    def poll_pose(timeout):
        rclpy.spin_once(node, timeout_sec=timeout)
        return pose

    with (Path.home() / ".spirob-experiment-hardware.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another collector owns the hardware.") from None
        output = ROOT / "output" / "debug"
        output.mkdir(parents=True, exist_ok=True)
        path = output / datetime.now(timezone.utc).strftime("homing_%Y%m%dT%H%M%S.%fZ.csv")
        rclpy.init()
        node = rclpy.create_node("spirob_homing")
        try:
            node.create_subscription(NamedPoseArray, "/poses", receive, qos_profile_sensor_data)
            with path.open("w", newline="") as stream:
                print(f"Performance CSV: {path}", flush=True)
                writer = csv.writer(stream)
                writer.writerow(("elapsed_s", "phase", "x_mm", "y_mm", "z_mm",
                                 "lateral_mm", "tip_tilt_deg",
                                 *(f"target_{i}_kgf" for i in range(1, 7)),
                                 *(f"tendon_{i}_kgf" for i in range(1, 7))))
                deadline = time.monotonic() + MAX_RUN_S
                controller = open_controller(
                    settings, [(-step_limit, step_limit)] * 6,
                    port=int(os.getenv("SPIROB_MONITOR_PORT", "5050")),
                    max_force=force_limit, max_rate=rate_limit,
                    max_tightening_steps=step_limit,
                )
                try:
                    result, first, last = home(
                        controller, poll_pose, writer.writerow, args.xy_tol_mm, deadline, tilt_tol_deg, soft_limit,
                    )
                finally:
                    controller.stop()
        finally:
            node.destroy_node()
            rclpy.try_shutdown()

    elapsed = time.monotonic() - (deadline - MAX_RUN_S)
    print(f"{result} after {elapsed:.2f} s")
    if first is not None:
        print(f"Initial tip: lateral={math.hypot(*first[:2]):.2f} mm, z={first[2]:.2f} mm")
    if last is not None:
        stamp, lateral, z, forces, tilt = last
        print(f"Last tip: lateral={lateral:.2f} mm, z={z:.2f} mm")
        if tilt is not None:
            print(f"Last tip tilt: {tilt:.2f} deg")
        print("Last tensions (kgf): " + ", ".join(f"{force:.3f}" for force in forces))
        print(f"Last sample at {stamp - (deadline - MAX_RUN_S):.2f} s")
    else:
        print("No complete mocap and load-cell measurements.")
        print("Homing requires arm_base and a valid arm_tip pose in one frame.")
    return 0 if result == "homed" else 1


if __name__ == "__main__":
    sys.exit(main())
