"""Track a two-lap horizontal circle using the lowest of 14 NatNet markers and tendon force PID."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiment-runner"))
from experiment_runner.mocap import cloud_points

PRELOAD, CAP, SLEW = 0.10, 1.25, 0.55  # kgf, kgf, kgf/s
ACQUIRE, PERIOD, RADIUS = 15., 40., 35.  # seconds, seconds, mm


def marker(msg):
    # A missing tip would make an arm marker the lowest visible point.
    if msg.height * msg.width != 14:
        return None
    points = list(cloud_points(msg))
    if any(None in point for point in points):
        return None
    points.sort(key=lambda point: point[2])
    if points[0][2] == points[1][2]:
        return None
    return np.asarray(points[0]) * 1000


def reference(t):
    angle = 2 * np.pi * max(t - ACQUIRE, 0.) / PERIOD
    return RADIUS * min(t / ACQUIRE, 1.) * np.array([np.cos(angle), np.sin(angle)])


def trial(rig, allocation):
    start = time.monotonic()
    while rig.pose is None or not rig.controller.ready():
        rig.spin(.025)
        if time.monotonic() - start > 4:
            raise RuntimeError("Missing 14-marker cloud with a unique lowest tip or load feedback")
    center = rig.pose[:2].copy()
    start = last = last_update = time.monotonic()
    previous = center.copy()
    integral = np.zeros(2)
    desired = rig.targets.copy()
    stamp = None
    while True:
        rig.spin(.025)
        now = time.monotonic()
        dt, t = now - last, now - start
        last = now
        if dt >= .20 or rig.pose is None or now - rig.received > .35:
            raise RuntimeError("Controller refresh gap or missing or ambiguous tip marker")
        if not rig.controller.ready():
            raise RuntimeError("Lost load feedback")
        loads = np.array([row[0] for row in rig.controller.pid_status()])
        if not np.isfinite(loads).all() or np.max(np.abs(loads)) >= min(2., rig.limit):
            raise RuntimeError("Invalid or excessive tendon load")
        target = center + reference(t)
        if t >= ACQUIRE + 2 * PERIOD:
            desired = np.full(6, PRELOAD)
        elif stamp != rig.stamp and now - last_update >= .10:
            elapsed = now - last_update
            error = target - rig.pose[:2]
            velocity = (rig.pose[:2] - previous) / elapsed
            integral = np.clip(integral + .12 * elapsed * error, -RADIUS, RADIUS)
            correction = .7 * error + integral - .15 * velocity
            desired = np.clip(PRELOAD + allocation @ (target - center + correction), PRELOAD, CAP)
            previous = rig.pose[:2].copy()
            last_update, stamp = now, rig.stamp
            rig.log(dict(t=t, stamp=stamp, xyz_mm=rig.pose.tolist(), target_xy_mm=target.tolist(),
                         desired_kgf=desired.tolist(), load_kgf=loads.tolist()))
        rig.targets += np.clip(desired - rig.targets, -SLEW * dt, SLEW * dt)
        rig.refresh_command()
        if t >= ACQUIRE + 2 * PERIOD + 4:
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--topic", default="/spirob_natnet/pointCloud")
    args = parser.parse_args()
    import rclpy
    from control_core import open_controller, safety_limits
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import PointCloud2
    sys.path.insert(0, str(ROOT / "research/viscoelastic-balancing"))
    from homing import Rig, background_writer

    calibration = json.loads((ROOT / "research/circle-control/calibration.json").read_text())
    gain = np.array(calibration["gain_mm_per_kgf"])[:2]
    if gain.shape != (2, 6) or not np.isfinite(gain).all() or np.linalg.matrix_rank(gain) != 2:
        raise ValueError("Invalid world XY calibration")
    allocation = np.linalg.pinv(gain)
    settings = json.loads((ROOT / "pins.json").read_text())
    limit, rate = safety_limits(settings)
    limit = min(limit, 2.05)
    steps = settings.get("max_tightening_steps", 3000)
    if CAP >= limit or type(steps) is not int or steps <= 0:
        raise ValueError("Invalid hardware bounds for circle trial")
    args.data.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((Path.home() / ".spirob-experiment-hardware.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rclpy.init()
        stack.callback(rclpy.try_shutdown)
        node = rclpy.create_node("spirob_single_marker_circle")
        stack.callback(node.destroy_node)
        date = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        stream = stack.enter_context((args.data / f"marker-circle-{date}.jsonl").open("x"))
        log = stack.enter_context(background_writer(lambda r: stream.write(json.dumps(r) + "\n")))
        controller = open_controller(settings, [(-steps, steps)] * 6, max_force=limit, max_rate=rate,
                                     max_tightening_steps=steps, port=int(os.getenv("SPIROB_MONITOR_PORT", "5050")))
        stack.callback(controller.stop)
        rig = Rig(controller, lambda dt: rclpy.spin_once(node, timeout_sec=dt), log, limit)

        def receive(msg):
            stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            age = (node.get_clock().now().nanoseconds - stamp) / 1e9
            if not 0 <= age <= .35:
                rig.pose = None
            elif rig.stamp is None or stamp > rig.stamp:
                rig.pose, rig.stamp = marker(msg), stamp
                rig.received = time.monotonic() - age

        node.create_subscription(PointCloud2, args.topic, receive,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        trial(rig, allocation)
        log(dict(kind="complete"))


if __name__ == "__main__":
    main()
