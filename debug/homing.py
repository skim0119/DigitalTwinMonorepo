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
# Relaxed-minus-initial response per kgf of pulse target, in native motor
# order. Measured on SpiRob with individual 0.10 -> 0.75 -> 0.10 kgf
# probes (homing_20261207T022920.004089Z). Rows: world XY mm, tilt XY deg.
POSTURE_GAIN = np.array([
    [9.38, 10.54, -10.63, -9.32, 13.41, -3.06],
    [18.85, 5.19, 7.65, -9.59, -6.32, -5.43],
    [-4.41, -3.86, 4.30, 3.78, -5.01, 0.59],
    [-9.06, -2.70, -5.33, 4.50, 4.63, 3.50],
]) / 0.65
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
    # Penalize unmet tilt more strongly once the tip is inside the XY disk.
    # Commands are unilateral, so fit feasible pulls directly.
    step = 1 / (np.linalg.norm(gain, 2)**2 + 1)
    pulse = np.zeros(6)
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
                controller.command([None] * 6, command_timeout_s=min(0.15, deadline - now))
                previous = None
                velocity.fill(0)
            continue
        stamp, xyz = pose
        if stamp == previous_stamp or now - stamp > POSE_MAX_AGE_S:
            controller.command([None] * 6, command_timeout_s=min(0.15, deadline - now))
            previous = None
            velocity.fill(0)
            continue
        dt = 0.02 if previous_stamp is None else stamp - previous_stamp
        if not 0 < dt <= 1.0:
            return "feedback gap", first, last
        if dt > POSE_MAX_AGE_S:
            settled = None
        if dt >= 0.10:
            previous = None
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
        centered = lateral <= xy_tol_mm and (tilt is None or tilt <= tilt_tol_deg)
        if previous is not None:
            velocity += (1 - math.exp(-dt / 0.20)) * ((error - previous) / dt - velocity)
        previous, previous_stamp = error, stamp
        # Judge retained bend after unloading, even if the loaded tip never
        # reaches the target. Continuous pulling masks viscoelastic recovery.
        inside_margin = lateral <= 0.75 * xy_tol_mm and (tilt is None or tilt <= 0.6 * tilt_tol_deg)
        if correction_started is not None and (inside_margin or stamp - correction_started >= 7):
            release_until = stamp + 10
            correction_started = None
        if np.max(np.abs(loads)) >= soft_limit - BACKOFF_MARGIN_KGF:
            phase = "tension_backoff"
            integral.fill(0)
            desired = np.full(6, PRELOAD)
        elif (centered and correction_started is None) or stamp < release_until:
            phase = "relax"
            integral.fill(0)
            desired = np.full(6, PRELOAD)
        else:
            phase = "center"
            integral = np.clip(integral + dt * error, -20, 20)
            if correction_started is None:
                correction_started = stamp
                pulse.fill(0)
                request = error + 0.12 * integral + 0.08 * velocity
                for _ in range(80):
                    residual = gain @ pulse - request
                    residual[:2] *= max(0., 1 - 0.85 * xy_tol_mm / max(np.linalg.norm(residual[:2]), 1e-9))
                    if tilt is not None:
                        residual[2:] *= max(0., 1 - 0.35 * weights[2] * tilt_tol_deg / max(np.linalg.norm(residual[2:]), 1e-9))
                    pulse = np.clip(pulse - step * (gain.T @ residual + pulse), 0, CAP - PRELOAD)
            desired = PRELOAD + pulse
        cmd += np.clip(desired - cmd, -RATE * dt, RATE * dt)
        controller.command(cmd.tolist(), command_timeout_s=min(0.15, deadline - now))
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
    parser.add_argument("--hardware-lock-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    tilt_tol_deg = args.tilt_tol_deg if args.tip_axis else None

    import rclpy
    from control_core import _open_trial_controller as open_controller
    from motion_capture_tracking_interfaces.msg import NamedPoseArray
    from rclpy.qos import qos_profile_sensor_data

    settings = json.loads(Path("pins.json").read_text())
    force_limit, rate_limit = (float(settings["max_force_kgf"]), float(settings["max_step_rate"]))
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

    lock_path = Path.home() / ".spirob-experiment-hardware.lock"
    with (lock_path.open("a") if args.hardware_lock_fd is None
          else os.fdopen(args.hardware_lock_fd, "a")) as lock:
        if not os.path.samestat(os.fstat(lock.fileno()), lock_path.stat()):
            raise SystemExit("Invalid hardware lock descriptor.")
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
                    step_bounds=[(-step_limit, step_limit)] * 6,
                    port_stream_gpio=int(os.getenv("SPIROB_MONITOR_PORT", "5050")),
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
