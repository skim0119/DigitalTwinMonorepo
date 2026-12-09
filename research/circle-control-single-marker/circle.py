"""Track a two-lap horizontal circle using the lowest visible NatNet marker and tendon force PID."""
import argparse
import csv
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiment-runner"))
from experiment_runner.mocap import cloud_points

PRELOAD, CAP, SLEW = 0.10, 1.25, 0.55  # kgf, kgf, kgf/s
ACQUIRE, PERIOD, RADIUS = 15., 40., 35.  # seconds, seconds, mm


def initial_tip(unique):
    # The NatNet bridge can repeat the same XYZ in a single cloud.
    if len(unique) != 14:
        return None
    points = sorted(unique, key=lambda point: point[2])
    if points[0][2] == points[1][2]:
        return None
    return np.asarray(points[0]) * 1000


class TipTracker:
    """Independent constant-velocity Kalman filters sharing one XYZ noise model."""

    def __init__(self):
        self.state = None  # rows are XYZ position (mm) and velocity (mm/s)
        self.cov = np.diag([1., 50.**2])
        self.stamp = self.measured_stamp = None

    def update(self, msg, stamp):
        unique = {tuple(point) for point in cloud_points(msg) if None not in point}
        if self.state is None:
            tip = initial_tip(unique)
            if tip is None:
                return None
            self.state = np.stack([tip, np.zeros(3)])
            self.stamp = self.measured_stamp = stamp
            return tip

        if stamp <= self.stamp or stamp - self.measured_stamp > 350_000_000:
            return None
        dt = (stamp - self.stamp) * 1e-9
        self.stamp = stamp
        transition = np.array([[1., dt], [0., 1.]])
        acceleration = np.array([dt**2 / 2, dt])
        self.state = transition @ self.state
        self.cov = transition @ self.cov @ transition.T + 200.**2 * np.outer(acceleration, acceleration)
        if unique:
            residuals = 1000 * np.asarray(sorted(unique)) - self.state[0]
            distances = np.linalg.norm(residuals, axis=1)
            nearest = np.argmin(distances)
            variance = self.cov[0, 0] + 1.  # 1 mm measurement standard deviation
            if distances[nearest] <= min(25., 4 * np.sqrt(variance)):
                gain = self.cov[:, 0] / variance
                self.state += np.outer(gain, residuals[nearest])
                self.cov -= np.outer(gain, self.cov[0])
                self.measured_stamp = stamp
        return self.state[0].copy()


def reference(t, radius=RADIUS, period=PERIOD):
    angle = 2 * np.pi * max(t - ACQUIRE, 0.) / period
    return radius * min(t / ACQUIRE, 1.) * np.array([np.cos(angle), np.sin(angle)])


class CircleProgress:
    """Advance the reference only while a measured tip follows the circle."""

    def __init__(self, radius, period):
        self.radius = radius
        self.omega = 2 * np.pi / period
        self.phase = 0.
        self.winding = 0.
        self.last_angle = None
        self.laps = 0

    def update(self, xy, dt):
        angle = np.arctan2(xy[1], xy[0])
        start = np.array([self.radius, 0.])
        tolerance = min(2., .05 * self.radius)
        if self.last_angle is None:
            if np.linalg.norm(xy - start) <= tolerance:
                self.last_angle = self.winding = angle
            return start
        if np.linalg.norm(xy) < self.radius / 2:
            raise RuntimeError("Tip moved inside half the requested radius during a lap")
        delta = angle - self.last_angle
        self.winding += np.arctan2(np.sin(delta), np.cos(delta))
        self.last_angle = angle
        boundary = (self.laps + 1) * 2 * np.pi
        current = self.radius * np.array([np.cos(self.phase), np.sin(self.phase)])
        gap = np.linalg.norm(current - xy)
        speed_scale = np.clip(1 - gap / (.4 * self.radius), 0., 1.)
        self.phase += max(0., min(self.omega * dt * speed_scale,
                                  self.winding + np.pi / 12 - self.phase, boundary - self.phase))
        if (self.phase >= boundary - 1e-9 and self.winding >= boundary - tolerance/self.radius
                and np.linalg.norm(xy - start) <= tolerance):
            self.laps += 1
        return self.radius * np.array([np.cos(self.phase), np.sin(self.phase)])


def check_loads(loads, limit, t, log):
    faults = [f"motor {motor}: {load!s} kgf" for motor, load in enumerate(loads)
              if not np.isfinite(load) or abs(load) >= limit]
    if faults:
        reason = f"Tendon load stop at {t:.3f} s (absolute limit {limit:g} kgf): " + ", ".join(faults)
        log(dict(kind="load_stop", t=t, limit_kgf=limit, reason=reason,
                 load_kgf=[float(x) if np.isfinite(x) else None for x in loads]))
        raise RuntimeError(reason)


VECTOR_COLUMNS = {
    "center_xy_mm": ["center_x_mm", "center_y_mm"],
    "target_xy_mm": ["target_x_mm", "target_y_mm"],
    "xyz_mm": [f"tip_{axis}_mm" for axis in "xyz"],
    "load_kgf": [f"motor_{i}_tendon_load_kgf" for i in range(6)],
    "desired_kgf": [f"motor_{i}_desired_kgf" for i in range(6)],
    "command_kgf": [f"motor_{i}_command_kgf" for i in range(6)],
    "motor_steps": [f"motor_{i}_steps" for i in range(6)],
}
POSE_COLUMNS = ["body", "frame_id", "pose_x_m", "pose_y_m", "pose_z_m",
                "qx", "qy", "qz", "qw"]
CSV_COLUMNS = ["kind", "unix_ns", "monotonic_ns", "elapsed_s", "t", "stamp", "radius_mm",
               "period_s", "measured_radius_mm", "phase_rad", "laps", "gap_s", "limit_kgf", "reason", "post_stop_snapshot",
               *POSE_COLUMNS, *(name for names in VECTOR_COLUMNS.values() for name in names)]


def csv_row(record):
    row = record.copy()
    for key, columns in VECTOR_COLUMNS.items():
        if key in row:
            row.update(zip(columns, row.pop(key), strict=True))
    return row


def record_arm_poses(msg, log):
    stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
    for body in msg.poses:
        if body.name.startswith("arm_"):
            p, q = body.pose.position, body.pose.orientation
            log(dict(kind="arm_pose", stamp=stamp, frame_id=msg.header.frame_id, body=body.name,
                     pose_x_m=p.x, pose_y_m=p.y, pose_z_m=p.z, qx=q.x, qy=q.y, qz=q.z, qw=q.w))


def load_monitor_snapshot():
    """Read raw HX711 values after a stop; the channel may already have recovered."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as monitor:
            monitor.settimeout(.1)
            monitor.connect(("127.0.0.1", int(os.getenv("SPIROB_MONITOR_PORT", "5050"))))
            monitor.send(b"hx711-fast")
            rows = monitor.recv(512).splitlines()
        if len(rows) != 6:
            raise ValueError("expected six HX711 rows")
        now = time.monotonic_ns()
        readings = []
        for motor, row in enumerate(rows):
            stamp, load = row.split()
            age = (now - int(stamp)) / 1e6
            status = f"{float(load):.4f} kgf, age {age:.1f} ms" if int(stamp) else "missing"
            readings.append(f"motor {motor}: {status}")
        return "; ".join(readings)
    except (OSError, ValueError) as error:
        return f"monitor unavailable ({error})"


def trial(rig, allocation, radius, period):
    start = time.monotonic()
    while rig.pose is None or not rig.controller.ready():
        rig.spin(.025)
        if time.monotonic() - start > 4:
            raise RuntimeError(f"Startup timeout: tip available={rig.pose is not None}, load feedback ready={rig.controller.ready()}")
    center = rig.pose[:2].copy()
    rig.log(dict(kind="protocol", center_xy_mm=center.tolist(), radius_mm=radius, period_s=period))
    start = last = last_update = time.monotonic()
    progress = CircleProgress(radius, period)
    target = center.copy()
    finished_at = None
    previous = center.copy()
    integral = np.zeros(2)
    desired = rig.targets.copy()
    stamp = None
    paused_at = None
    while True:
        rig.spin(.025)
        now = time.monotonic()
        dt, t = now - last, now - start
        last = now
        if dt >= .20 or rig.pose is None or now - rig.received > .35:
            raise RuntimeError(f"Tracking stop at {t:.3f} s: loop interval {dt:.3f} s, "
                               f"last tip measurement {now-rig.received:.3f} s ago, pose={rig.pose}")
        ready = rig.controller.ready()
        if not ready:
            if paused_at is None:
                paused_at = now
                rig.log(dict(kind="feedback_pause", t=t))
            if rig.last_command is not None:
                # Clear every target. Native workers retain their step counters and watchdog.
                rig.controller.command([None] * 6, True, .20)
                rig.last_command = now
        if not ready and now - paused_at >= .35:
            rig.controller.stop()
            snapshot = load_monitor_snapshot()
            rig.log(dict(kind="feedback_stop", t=t, post_stop_snapshot=snapshot))
            raise RuntimeError(f"Lost HX711 feedback at {t:.3f} s. Post-stop snapshot: {snapshot}")
        if not ready:
            status = rig.controller.status()
            rig.log(dict(kind="disabled", t=t, stamp=rig.stamp, xyz_mm=rig.pose.tolist(),
                         motor_steps=[r[1] for r in status], load_kgf=[r[0] for r in status]))
            continue
        if paused_at is not None:
            rig.log(dict(kind="feedback_resumed", t=t, gap_s=now-paused_at))
            start += now - paused_at
            t = now - start
            last_update, previous = now, rig.pose[:2].copy()
            paused_at = None
        status = rig.controller.status()
        loads = np.array([row[0] for row in status])
        check_loads(loads, min(2., rig.limit), t, rig.log)
        if t > max(600., ACQUIRE + 6 * period) and finished_at is None:
            raise RuntimeError(f"Circle tracking timed out after {progress.laps} measured laps")
        if finished_at is not None:
            desired = np.full(6, PRELOAD)
        elif stamp != rig.stamp and now - last_update >= .10:
            elapsed = now - last_update
            if t < ACQUIRE:
                target = center + reference(t, radius, period)
            elif rig.measured_stamp == rig.stamp:
                target = center + progress.update(rig.pose[:2] - center, elapsed)
            error = target - rig.pose[:2]
            velocity = (rig.pose[:2] - previous) / elapsed
            integral = np.clip(integral + .12 * elapsed * error, -radius, radius)
            correction = .7 * error + integral - .15 * velocity
            desired = np.clip(PRELOAD + allocation @ (target - center + correction), PRELOAD, CAP)
            previous = rig.pose[:2].copy()
            last_update, stamp = now, rig.stamp
            if progress.laps == 2:
                finished_at = t
                desired = np.full(6, PRELOAD)
        rig.targets += np.clip(desired - rig.targets, -SLEW * dt, SLEW * dt)
        rig.refresh_command()
        rig.log(dict(kind="sample", t=t, stamp=rig.stamp, laps=progress.laps, phase_rad=progress.phase,
                     measured_radius_mm=float(np.linalg.norm(rig.pose[:2]-center)), motor_steps=[row[1] for row in status],
                     xyz_mm=rig.pose.tolist(), target_xy_mm=target.tolist(), desired_kgf=desired.tolist(),
                     load_kgf=loads.tolist(), command_kgf=rig.targets.tolist()))
        if finished_at is not None and t >= finished_at + 4:
            return


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--check-marker", action="store_true", help="Check live tracking without opening motors")
    parser.add_argument("--topic", default="/spirob_natnet/pointCloud")
    parser.add_argument("--radius-mm", type=float, default=RADIUS)
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--period-s", type=float, default=PERIOD, help="Seconds per lap (default: 40)")
    timing.add_argument("--speed-mm-s", type=float, help="Tangential reference speed in mm/s")
    args = parser.parse_args(argv)
    if args.speed_mm_s is not None:
        if not np.isfinite(args.speed_mm_s) or args.speed_mm_s <= 0:
            parser.error("speed must be finite and positive")
        args.period_s = 2 * np.pi * args.radius_mm / args.speed_mm_s
    if not all(np.isfinite(v) and v > 0 for v in (args.radius_mm, args.period_s)):
        parser.error("radius and period must be finite and positive")
    if not args.check_marker and args.data is None:
        parser.error("--data is required for a circle trial")
    return args


def main():
    args = parse_args()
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
    with ExitStack() as stack:
        rclpy.init()
        stack.callback(rclpy.try_shutdown)
        node = rclpy.create_node("spirob_single_marker_circle")
        stack.callback(node.destroy_node)
        rig = Rig(None, lambda dt: rclpy.spin_once(node, timeout_sec=dt), None, limit)
        rig.measured_stamp = None
        observation = "no cloud received"

        tracker = TipTracker()

        def receive(msg):
            nonlocal observation
            stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            age = (node.get_clock().now().nanoseconds - stamp) / 1e9
            observation = f"{msg.height * msg.width} points, frame age {age:.3f} s"
            if 0 <= age <= .35 and (rig.stamp is None or stamp > rig.stamp):
                rig.pose, rig.stamp = tracker.update(msg, stamp), stamp
                rig.measured_stamp = tracker.measured_stamp
                if tracker.measured_stamp == stamp:
                    rig.received = time.monotonic() - age

        node.create_subscription(PointCloud2, args.topic, receive,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        # Give discovery time to find a receiver already serving this topic.
        discovery = time.monotonic() + 1.5
        while not node.count_publishers(args.topic) and time.monotonic() < discovery:
            rig.spin(.1)
        process = None
        if args.topic == "/spirob_natnet/pointCloud" and not node.count_publishers(args.topic):
            from ament_index_python.packages import get_package_prefix

            prefix = Path(get_package_prefix("motion_capture_tracking"))
            binary = prefix / "lib/motion_capture_tracking/spirob_natnet_receiver"
            config = prefix / "share/motion_capture_tracking/config/natnet.yaml"
            process = stack.enter_context(subprocess.Popen([
                str(binary), "--ros-args", "--params-file", str(config),
                "-r", "__node:=spirob_natnet", "-r", f"/pointCloud:={args.topic}",
                "-r", "/poses:=/spirob_natnet/poses", "-r", "/tf:=/spirob_natnet/tf",
                "-r", "/tf_static:=/spirob_natnet/tf_static",
            ]))
            stack.callback(process.kill)
        deadline = time.monotonic() + 8
        while rig.pose is None:
            rig.spin(.1)
            if process is not None and process.poll() is not None:
                raise RuntimeError(f"NatNet receiver exited with status {process.returncode}")
            if time.monotonic() > deadline:
                raise RuntimeError(f"No valid tip on {args.topic}: {observation}. "
                                   "Expected 14 distinct finite XYZ positions with a unique lowest Z.")
        print(f"NatNet tip XYZ (mm): {rig.pose.tolist()} ({observation})", flush=True)
        if args.check_marker:
            return
        lock = stack.enter_context((Path.home() / ".spirob-experiment-hardware.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args.data.mkdir(parents=True, exist_ok=True)
        date = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        path = args.data / f"marker-circle-{date}.csv"
        stream = stack.enter_context(path.open("x", newline=""))
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        enqueue = stack.enter_context(background_writer(lambda record: writer.writerow(csv_row(record))))
        origin = time.monotonic_ns()

        def log(record):
            now = time.monotonic_ns()
            enqueue(dict(record, unix_ns=time.time_ns(), monotonic_ns=now, elapsed_s=(now-origin)*1e-9))

        from motion_capture_tracking_interfaces.msg import NamedPoseArray
        node.create_subscription(NamedPoseArray, "/poses", lambda msg: record_arm_poses(msg, log),
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        print(f"Recording {path}", flush=True)
        controller = open_controller(settings, [(-steps, steps)] * 6, max_force=limit, max_rate=rate,
                                     max_tightening_steps=steps, port=int(os.getenv("SPIROB_MONITOR_PORT", "5050")))
        stack.callback(controller.stop)
        rig.controller, rig.log = controller, log
        try:
            trial(rig, allocation, args.radius_mm, args.period_s)
        except (Exception, KeyboardInterrupt) as error:
            log(dict(kind="abort", reason=str(error) or type(error).__name__))
            raise
        log(dict(kind="complete"))


if __name__ == "__main__":
    main()
